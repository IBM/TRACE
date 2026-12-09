# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""PyTorch FX graph to TRACE GHL conversion.

This module handles the conversion of PyTorch FX graphs into TRACE's Graph Hook
Library (GHL) representation, enabling hardware-aware compilation and execution.
It manages pattern matching, shape propagation, graph construction, and the
integration of execution with scheduling.

The main components are:
    - TorchFxToGHL: Converts FX graphs to GHL LayerJobGraphs
    - CallableLayerJobGraph: Executable wrapper for compiled graphs
    - construct_layer_job_graph: Builds GHL graph from FX graph

Example:
    Converting an FX graph to GHL::

        from tracesim.torch_compile_backend.compile_options import CompileOptions

        options = CompileOptions(system_path="yaml/system.yaml")
        compiler = TorchFxToGHL(gm, fake_inputs, input_names, system, options, dynamic_dims)
        callable_graph = compiler.create_callable_graph()
        output = callable_graph(input_tensor)

See Also:
    - :class:`CompileOptions`: Configuration options
    - :mod:`tracesim.torch_compile_backend.register_backend`: Backend registration
    - :mod:`tracesim.trace_bindings`: C++ bindings for GHL
"""

import torch
from torch.fx.passes.infra.pass_manager import PassManager
import tracesim.trace_bindings as traceb
import tracesim.ghl_bindings as ghlb
import tracesim.logging.logging as logging
import inspect
import os.path
import torch.fx.graph_module
import torch.fx.node
import torch.fx.immutable_collections
from collections.abc import Iterable
from .trace_ops_map import trace_ops_map, builtin_map, sym_targets, det_generic_kwargs
from .compile_options import Level
from .dshape_prop import dshape_prop, arg_to_sym, is_input
from .dynamic_dims import get_dynamic_symbols
from .utils import plot_fx_graph, remove_floating_nodes, query_scheduler
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx.experimental.symbolic_shapes import is_concrete_int
from .compile_options import CompileOptions
from .trace_transformation_pipeline import apply_trace_transformations
from .constraint_scheduler import ConstraintScheduler
from .verifier import verify_job_graph
from types import BuiltinFunctionType


class CallableLayerJobGraph:
    """Executable wrapper for compiled TRACE job graphs.

    This class wraps a LayerJobGraph or FX GraphModule to provide a callable
    interface that handles execution, scheduling, and performance logging.
    It manages the complete runtime flow from execution through scheduling
    to performance metric generation.

    Attributes:
        graph: The compiled graph (LayerJobGraph or FX GraphModule).
        options: CompileOptions controlling execution behavior.
        system: Hardware system specification.
        input_names: List of input parameter names.

    Example:
        Standard execution::

            callable_graph = CallableLayerJobGraph(graph, input_names, system, options)
            output = callable_graph(input_tensor)

        Multi-tenant restricted execution::

            output = callable_graph.restricted_call([0, 2], input_names, *args)

    See Also:
        - :class:`TorchFxToGHL`: Creates CallableLayerJobGraph instances
        - :class:`CompileOptions`: Configuration options
    """

    def __init__(self, graph, input_names: list[str], system, options: CompileOptions):
        """Initialize the callable graph wrapper.

        Args:
            graph: Compiled graph (LayerJobGraph or FX GraphModule).
            input_names: List of input parameter names.
            system: Hardware system specification.
            options: CompileOptions instance controlling behavior.
        """
        self.graph = graph
        self.input_names = input_names
        self.system = system
        self.options = options

    def match_args(self, input_names, kwargs, *args):
        """Normalize positional arguments into keyword arguments.

        Converts positional arguments to keyword arguments based on input names,
        enabling uniform handling regardless of how inputs were passed.

        Args:
            input_names: Ordered list of expected input parameter names.
            kwargs: Dictionary of keyword arguments (modified in-place).
            *args: Positional arguments to convert.

        Note:
            This method modifies kwargs in-place. Arguments already present
            in kwargs are not overwritten.
        """
        current_arg = 0
        for input_name in input_names:
            if input_name not in kwargs:
                kwargs[input_name] = args[current_arg]
                current_arg += 1

    def restricted_call(self, models, input_names, *args, **kwargs):
        """Execute a subset of multi-tenant models.

        Executes only the specified models from a multi-tenant graph,
        enabling selective execution and scheduling of model subsets.

        Args:
            models: List of model indices to execute.
            input_names: Input parameter names for the models.
            *args: Positional arguments for the models.
            **kwargs: Keyword arguments for the models.

        Returns:
            Output from executing the specified model subset.

        Note:
            This method is part of the experimental multi-tenant feature.
            Scheduling is performed only if options.level == Level.JOB.

        See Also:
            - :class:`LazyCompiledModule`: Multi-tenant compilation wrapper
        """
        self.match_args(input_names, kwargs, *args)
        model_set = {str(model) if model else "" for model in models}
        ret = self.graph.execute_restricted(model_set, **kwargs)
        if self.options.level == Level.JOB:
            logging.info("Performing scheduling procedure ...")
            if self.options.scheduling_strategy is not None:
                selected_scheduler = self.options.scheduling_strategy
            else:
                selected_scheduler = query_scheduler(
                    "Select a scheduling algorithm: ",
                    default=1,
                    interactive=self.options.interactive,
                )
            if selected_scheduler == "ConstraintScheduler":
                scheduler = ConstraintScheduler
            elif hasattr(traceb, selected_scheduler):
                scheduler = getattr(traceb, selected_scheduler)
            else:
                raise NotImplementedError()

            scheduler(self.graph.get_base_graph_by_reference()).schedule_restricted(model_set)
            self.graph.write_graph(
                "debug/scheduled_restricted", render_pdf=self.options.render_pdfs
            )

            if self.options.verify_schedule:
                verify_job_graph(self.graph.get_base_graph_by_reference())
        return ret

    def __call__(self, *args, **kwargs):
        """Execute the compiled graph with scheduling and profiling.

        This is the main execution entry point. It handles:
        1. Argument normalization
        2. Graph execution (resolves dynamic dimensions)
        3. Optional post-execution transformations
        4. Scheduling (if level == JOB)
        5. Schedule verification (if enabled)
        6. Performance logging (if enabled)

        Args:
            *args: Positional input arguments.
            **kwargs: Keyword input arguments.

        Returns:
            Model output tensor(s).

        Note:
            For FX-level graphs, returns immediately after execution.
            For JOB-level graphs, performs full scheduling and profiling.

        Example:
            Basic execution::

                output = callable_graph(input_tensor)

            With multiple inputs::

                output = callable_graph(x=input1, y=input2)

        See Also:
            - :meth:`restricted_call`: Multi-tenant execution
            - :class:`CompileOptions`: Configuration options
        """
        self.match_args(self.input_names, kwargs, *args)

        if isinstance(self.graph, torch.fx.graph_module.GraphModule):
            return self.graph(**kwargs)
        else:
            # Execute first to resolve dynamic arguments
            logging.info("Performing execution procedure ...")
            ret = self.graph.execute(**kwargs)
            self.graph.write_graph("debug/executed", False)
        if self.options.level == Level.JOB:
            if self.options.post_exec_pipeline_path != "":
                apply_trace_transformations(
                    self.options.post_exec_pipeline_path,
                    layer_job_graph=self.graph,
                    options=self.options,
                    system=self.system,
                )
            logging.info("Performing scheduling procedure ...")
            if self.options.scheduling_strategy is not None:
                selected_scheduler = self.options.scheduling_strategy
            else:
                selected_scheduler = query_scheduler(
                    "Select a scheduling algorithm: ",
                    default=1,
                    interactive="scheduling" in self.options.interactive,
                )
            if selected_scheduler == "ConstraintScheduler":
                scheduler = ConstraintScheduler
            elif hasattr(traceb, selected_scheduler):
                scheduler = getattr(traceb, selected_scheduler)
            else:
                raise NotImplementedError()

            scheduler(self.graph.get_base_graph_by_reference()).schedule()
            self.graph.write_graph("debug/scheduled", render_pdf=self.options.render_pdfs)

            if self.options.verify_schedule:
                verify_job_graph(self.graph.get_base_graph_by_reference())

            if self.options.performance_logging:
                traceb.PerformanceLogger(self.graph).run(
                    self.options.performance_logging_path, False
                )
            scheduler(self.graph.get_base_graph_by_reference()).reset_scheduling_states()

        return ret


def get_tensor_size(tensor_size, dynamic_symbols: set[str] | None = None):
    """Convert tensor size to SymDim representation.

    Converts tensor dimensions (which may be concrete integers or symbolic)
    into TRACE's SymDim representation for handling dynamic shapes.

    Args:
        tensor_size: Tensor dimension(s) - int, torch.SymInt, or iterable of these.
        dynamic_symbols: Set of symbol name strings that are explicitly dynamic.
            A symbolic dimension stays symbolic if any of the symbols in its expression
            (e.g. ``s16`` in ``2*s16``) is in this set. All other symbolic dimensions
            with a valid hint are concretized immediately.

    Returns:
        List of SymDim objects representing the tensor dimensions.

    Note:
        Symbolic dimensions include both the symbolic expression and a hint
        value for concrete execution.
    """
    if dynamic_symbols is None:
        dynamic_symbols = set()

    def convert_dim(dim):
        if isinstance(dim, int):
            return traceb.SymDim(dim)
        hint = getattr(getattr(dim, "node", None), "hint", None)
        is_dynamic = any(str(sym) in dynamic_symbols for sym in dim.node.expr.free_symbols)
        if hint is not None and not is_dynamic:
            return traceb.SymDim(int(hint))
        return traceb.SymDim(str(dim), hint if hint is not None else -1)

    if iterable_not_tensor(tensor_size):
        return [convert_dim(dim) for dim in tensor_size]
    else:
        return [convert_dim(tensor_size)]


def replace_in_users(node, to_replace, edges=None):
    """Replace a node with a value in all its users.

    Updates all nodes that use the given node to instead use the replacement
    value, and optionally updates edge tracking.

    Args:
        node: FX Node to replace.
        to_replace: Value or node to replace with.
        edges: Optional edge tracking dictionary to update.

    Note:
        This function modifies the FX graph in-place by updating node inputs.
    """
    new_users = []
    for user in list(node.users):
        new_users.append(user)
        user.replace_input_with(node, to_replace)
    # If we've replaced the connection with another node, we need
    # to update the edges list to reflect this new connection
    if isinstance(to_replace, torch.fx.Node) and edges is not None and to_replace in edges:
        edges[to_replace].remove(node)
        edges[to_replace].append(*new_users)


def recursive_concrete(obj):
    """Check if an object and its contents are all concrete (not FX Nodes).

    Recursively checks whether an object contains only concrete values
    (no FX Node references), enabling compile-time evaluation.

    Args:
        obj: Object to check (may be iterable or single value).

    Returns:
        True if obj contains only concrete values, False otherwise.

    Note:
        Used to determine if a node can be evaluated at compile time.
    """
    is_concrete = True
    if iterable_not_tensor(obj):
        for o in obj:
            is_concrete = is_concrete and recursive_concrete(o)
    else:
        is_concrete = not isinstance(obj, torch.fx.Node)
    return is_concrete


def get_node_target(node):
    """Extract the target operation from an FX node.

    Determines the actual operation to execute for an FX node, handling
    special cases like compile-time evaluation and attribute access.

    Args:
        node: FX Node to extract target from.

    Returns:
        The target operation (OpOverload, builtin function, etc.), or None
        if the node could be evaluated at compile time.

    Note:
        If all inputs are concrete, evaluates the node immediately and
        replaces it with the result in downstream nodes.
    """
    if recursive_concrete(node.args):
        # If all inputs are concrete, evaluate the node directly and
        # put its result in the args of the next nodes. Will leave like
        # this till it breaks
        with unset_fake_temporarily():
            ret = node.target(*node.args, **node.kwargs)
        replace_in_users(node, ret)
        return None
    elif "getattr" in node.name:
        # Right now retrieves the shape from a tensor, known at compile time
        # Will leave like this till it breaks
        attr_val = getattr(node.args[0].meta["val"], node.args[1])
        for user in list(node.users):
            user.replace_input_with(node, attr_val)
        return None
    elif isinstance(node.target, BuiltinFunctionType):
        # If the node is an operator like "+, -", we have a hard time parsing
        # the arguments of these operators later. Replace it with an aten op.
        # This should be made more robust.
        node_stem = node.name.split("_")[0]
        node_target = builtin_map[node_stem]
    else:
        node_target = node.target
    return node_target


def get_arguments(node_target):
    """Extract argument schema from a node target operation.

    Retrieves the argument names and types from an operation's schema,
    creating TRACE argument objects for graph construction.

    Args:
        node_target: Target operation (OpOverload or callable).

    Returns:
        Dictionary mapping argument names to traceb.argument objects.

    Note:
        Handles both standard PyTorch operations (with _schema) and
        symbolic operations (using inspect.signature).
    """
    if node_target in sym_targets:
        # Symbolic operations are tricky, and don't follow the regular
        # schema structure. Next time someone has a problem here,
        # document this better.
        arguments = {
            arg: traceb.argument(
                type="unknown",
                optional=False,
            )
            for arg in list(inspect.signature(node_target)._parameters)
        }
    else:
        # Normally, node targets (the operation they are performing) have
        # a _scheme member that indicates the properties of each argument
        # positionally. Extract these and insert them into the arguments
        # list.
        arguments = {
            arg.name: traceb.argument(
                type=str(arg.type),
                optional=(arg.default_value is not None),
            )
            for arg in node_target._schema.arguments
        }
    return arguments


def iterable_not_tensor(obj):
    """Check if an object is iterable but not a tensor.

    Args:
        obj: Object to check.

    Returns:
        True if obj is iterable and not a torch.Tensor, False otherwise.
    """
    return isinstance(obj, Iterable) and not isinstance(obj, torch.Tensor)


def update_arg_type(arg_name, old_arg, new_arg_vals):
    """Update argument type based on actual value.

    Determines the correct type for an argument based on its actual value,
    handling conversions between concrete and symbolic dimensions. Done so
    that the C++ portion of TRACE can properly cast arguments during execution.

    Args:
        arg_name: Name of the argument being updated.
        old_arg: Previous argument object with type information.
        new_arg_vals: New value(s) for the argument.

    Returns:
        String representing the updated type name.

    Note:
        Logs a warning when the type changes from the schema definition.
    """
    return_type = old_arg.type()
    if old_arg.type() != type(new_arg_vals).__name__:
        if old_arg.type() == "int" and isinstance(new_arg_vals, traceb.SymDim):
            return_type = "SymDim"
        elif old_arg.type() == "List[int]":
            if all(isinstance(v, int) for v in new_arg_vals):
                return_type = old_arg.type()
            else:
                return_type = "List[SymDim]"
        else:
            return_type = type(new_arg_vals).__name__
    if return_type != old_arg.type():
        logging.warning(f"Updating arg {arg_name} from type {old_arg.type()} to {return_type}")
    return return_type


def update_arg_sizes(
    arg_name, arg, arguments, node_shapes, dynamic_symbols: set[str] | None = None
):
    """Update argument with concrete values and tensor shapes.

    Populates argument objects with actual values (for constants) or
    tensor shapes (for tensor arguments), handling symbolic dimensions.

    Args:
        arg_name: Name of the argument to update.
        arg: Argument value from the FX node.
        arguments: Dictionary of argument objects to update.
        node_shapes: Dictionary mapping node names to their shapes.
        dynamic_symbols: Set of symbol name strings that are explicitly dynamic.

    Note:
        Modifies the arguments dictionary in-place, updating the
        argument object with concrete values or tensor shapes.
    """
    if not isinstance(arg, (torch.fx.node.Node, str)) and not (
        iterable_not_tensor(arg) and all(isinstance(item, torch.fx.node.Node) for item in arg)
    ):
        # Here if: the arg is NOT a node or a string and,
        # if the node is NOT (iterable but not a tensor and ALL items in the arg are nodes)
        new_arg_vals = []
        if iterable_not_tensor(arg):
            new_arg_vals = arg_to_sym(arg, False)
        else:
            new_arg_vals = arg

        if iterable_not_tensor(new_arg_vals) and any(
            isinstance(item, torch.fx.node.Node) for item in new_arg_vals
        ):
            raise NotImplementedError(
                "Should not have got here, all arg values should have been replaced by concrete numbers"
            )
        new_type = update_arg_type(arg_name, arguments[arg_name], new_arg_vals)
        with unset_fake_temporarily():
            arguments[arg_name] = traceb.argument(
                type=new_type,
                optional=arguments[arg_name].optional(),
                constant_value=new_arg_vals,
            )
    elif arguments[arg_name].type() == "Tensor" or arguments[arg_name].type() == "Optional[Tensor]":
        # Here if the argument is a tensor or optional tensor
        tensor_size = get_tensor_size(node_shapes[arg.name], dynamic_symbols)
        arguments[arg_name].shape(tensor_size)


def construct_layer_job_graph(
    gm, options: CompileOptions, node_shapes: dict, dynamic_symbols: set[str], system=None
):
    """Construct a GHL LayerJobGraph from a PyTorch FX graph.

    Converts an FX graph into TRACE's Graph Hook Library representation,
    creating vertices for operations and edges for data dependencies.
    This is the core lowering step from PyTorch to TRACE.

    Args:
        gm: PyTorch FX GraphModule to convert.
        options: CompileOptions controlling the conversion.
        node_shapes: Dictionary mapping node names to their output shapes.
        dynamic_symbols: Names of the symbols that stay symbolic. All other symbolic
            dimensions are concretized to their hint (see :mod:`.dynamic_dims`).
        system: Hardware system specification. Defaults to None.

    Returns:
        LayerJobGraph representing the FX graph in GHL format.

    Note:
        The resulting graph contains VirtualNodes (not yet mapped to hardware)
        and GlobalIOLayers (input/output boundaries). Hardware mapping occurs
        in subsequent transformation steps.

    See Also:
        - :class:`TorchFxToGHL`: Uses this function for graph construction
        - :func:`apply_trace_transformations`: Applies hardware transformations
    """
    torch_fx_graph = gm.graph
    graph = traceb.LayerJobGraph(system)
    base_graph = graph.get_base_graph_by_reference()
    vertices = []
    vertex_map = {}
    edges = {}
    current_node_id = 0
    for node in torch_fx_graph.nodes:
        if node.op in ["placeholder", "output", "get_attr"]:
            input_node = is_input(node)
            # get_attr gets an attribute of the graph and inserts
            # it as an arg. Not sure if it does anything else, will know
            # when it breaks
            if input_node and node.op == "get_attr":
                attr = getattr(gm, node.name)
                replace_in_users(node, attr, False)
                continue
            dynamic_dims = []
            if input_node and isinstance(node.meta["val"], torch.SymInt):
                dynamic_dims = [
                    traceb.SymDim(node.meta["val"].__str__(), node.meta["val"].node.hint)
                ]
            if len(node.args) > 0 and iterable_not_tensor(node.args[0]):
                arg_type = "List[Tensor]"
            else:
                arg_type = "Tensor"

            tensor_sizes = []
            if isinstance(node_shapes[node.name], list):
                for node_shape in node_shapes[node.name]:
                    tensor_sizes.append(get_tensor_size(node_shape, dynamic_symbols))
            else:
                tensor_sizes.append(get_tensor_size(node_shapes[node.name], dynamic_symbols))

            vertices.append(
                ghlb.add_vertex(
                    traceb.GlobalIOLayer(
                        id=current_node_id,
                        name=node.name,
                        tensor_sizes=tensor_sizes,
                        dynamic_dims=dynamic_dims,
                        is_input=input_node,
                        list=(arg_type == "List[Tensor]"),
                    ),
                    base_graph,
                )
            )
        elif (
            isinstance(node.target, torch._ops.OpOverload)
            or isinstance(node.target, BuiltinFunctionType)
            or callable(node.target)
        ):
            node_target = get_node_target(node)
            if node_target is None:
                continue
            arguments = get_arguments(node_target)
            # Update arg sizes for positional args
            for arg_name, arg in zip(arguments, node.args, strict=False):
                update_arg_sizes(arg_name, arg, arguments, node_shapes, dynamic_symbols)
            # Update arg sizes for keyword args
            for arg_name, arg in node.kwargs.items():
                update_arg_sizes(arg_name, arg, arguments, node_shapes, dynamic_symbols)

            tensor_sizes = []
            if isinstance(node_shapes[node.name], list):
                for node_shape in node_shapes[node.name]:
                    tensor_sizes.append(get_tensor_size(node_shape, dynamic_symbols))
            else:
                tensor_sizes.append(get_tensor_size(node_shapes[node.name], dynamic_symbols))
            if (
                "original_aten" in node.meta
                and node.meta["original_aten"]._opname == "tagged_input"
            ):
                node.meta["hints"] = {"tagged_input": ""}
                node.meta["mapping"] = "dont_map"
            if "hints" in node.meta:
                for name, hint in node.meta["hints"].items():
                    arguments[name] = traceb.argument(type=hint, optional=True)
            dynamic_dims = []
            if "val" in node.meta and isinstance(node.meta["val"], torch.SymInt):
                dynamic_dims = [traceb.SymDim(node.meta["val"].__str__())]
                # Arithmetic on symbolic dimensions is shape math, not work for a hardware resource
                node.meta["mapping"] = "dont_map"
            if node_target in sym_targets:
                op_name = node_target.__name__
            else:
                op_name = node_target._name.split(".")[0]
            # Call generic kernel, allow torch to overload
            vertices.append(
                ghlb.add_vertex(
                    traceb.VirtualNode(
                        id=current_node_id,
                        op_name=op_name,
                        mapping=node.meta["mapping"] if "mapping" in node.meta else "",
                        input_arguments=arguments,
                        tensor_sizes=tensor_sizes,
                        dynamic_dims=dynamic_dims,
                    ),
                    base_graph,
                )
            )
        elif isinstance(node.target, torch._ops.OpOverloadPacket):
            raise NotImplementedError("In what situation do we get here?")
            kwargs = det_generic_kwargs(node, current_node_id)
            kwargs = trace_ops_map[node.target._qualified_op_name]["kwargs"](node, kwargs)
            vertices.append(
                ghlb.add_vertex(
                    trace_ops_map[node.target._qualified_op_name]["cls"](**kwargs),
                    base_graph,
                )
            )
        else:
            raise Exception("Unsupported node type.")

        assert node not in edges.keys()
        edges[node] = list(node.users.keys())
        vertex_map[node] = current_node_id
        current_node_id += 1

    for vertex, outgoing_vertices in edges.items():
        for outgoing_vertex in outgoing_vertices:
            if outgoing_vertex not in vertex_map:
                continue
            argument_tag = ""
            # If the vertex is in the target vertex's kwargs, get the
            # argument_tag directly from the kwarg dict
            if vertex in outgoing_vertex.kwargs.values():
                argument_tag = list(outgoing_vertex.kwargs.keys())[
                    list(outgoing_vertex.kwargs.values()).index(vertex)
                ]
            # Otherwise, have to extract it from the _schema, (can we make these
            # arguments just positional in GHL? It is nice to have the names in the
            # graph though)
            else:
                input_arguments = ghlb.get_vertex(
                    vertices[vertex_map[outgoing_vertex]], base_graph
                ).inputArguments()
                if len(input_arguments) > 0:
                    idx = 0
                    for arg in outgoing_vertex.args:
                        arg_valid = False
                        if isinstance(arg, Iterable):
                            arg_valid = True
                        elif isinstance(arg, torch.fx.node.Node):
                            arg_valid = True

                        if arg_valid:
                            if isinstance(arg, Iterable):
                                try:
                                    index_ = [
                                        (
                                            (a.name() if callable(a.name) else a.name)
                                            if a is not None
                                            else None
                                        )
                                        for a in arg
                                    ].index(vertex.name() if callable(vertex.name) else vertex.name)
                                except Exception:
                                    index_ = -1

                                if index_ != -1:
                                    if hasattr(outgoing_vertex.target, "_schema"):
                                        argument_tag = (
                                            outgoing_vertex.target._schema.arguments[idx].name
                                            + "[%d]" % index_
                                        )
                                        break
                                    elif isinstance(outgoing_vertex.target, str):
                                        argument_tag = "self[%d]" % index_
                                    else:
                                        raise NotImplementedError

                            elif hasattr(arg, "name") and arg.name == vertex.name:
                                if outgoing_vertex.target == "output":
                                    argument_tag = "self"
                                else:
                                    # Obviously completely dumb
                                    if not isinstance(outgoing_vertex.target, BuiltinFunctionType):
                                        argument_tag = outgoing_vertex.target._schema.arguments[
                                            idx
                                        ].name
                                    else:
                                        node_stem = outgoing_vertex.name.split("_")[0]
                                        node_target = builtin_map[node_stem]
                                        argument_tag = node_target._schema.arguments[idx].name

                        idx += 1

            ghlb.add_edge(
                vertices[vertex_map[vertex]],
                vertices[vertex_map[outgoing_vertex]],
                traceb.Dependency(
                    id=-1,
                    argument_tag=argument_tag,
                ),
                base_graph,
            )
    graph.topological_sort_longest_path()
    graph.write_graph("debug/constructed_graph", render_pdf=options.render_pdfs)
    return graph


def gen_random_inputs(shape, dtype, device):
    """Generate random input tensors for testing.

    Creates random tensors with the specified shape, dtype, and device,
    falling back to zeros if random generation fails.

    Args:
        shape: Tensor shape tuple.
        dtype: PyTorch dtype for the tensor.
        device: Device to create the tensor on.

    Returns:
        Random tensor with the specified properties, or zeros if
        random generation fails.
    """
    try:
        return torch.randn(shape, dtype=dtype, device=device)
    except Exception:
        return torch.zeros(shape, dtype=dtype, device=device)


def convert_fake_tensor_inputs(input_names, fake_tensor_inputs):
    """Convert fake tensors to real tensors for pattern matching verification.

    Converts PyTorch's fake tensors (used for shape inference) into real
    tensors with concrete values, enabling verification that pattern
    matching preserves graph semantics.

    Args:
        input_names: List of input parameter names.
        fake_tensor_inputs: List of fake tensor objects from torch.compile.

    Returns:
        Dictionary mapping input names to real tensor objects.

    Note:
        Symbolic dimensions are resolved to their hint values for
        concrete execution.
    """
    real_fake_tensor_inputs = {}
    for input_name, fake_tensor_input in zip(input_names, fake_tensor_inputs, strict=False):
        if isinstance(fake_tensor_input, torch.SymInt):
            real_fake_tensor_inputs[input_name] = fake_tensor_input.node.hint
        else:
            valid_shape = []
            for _dim_id, dim in enumerate(fake_tensor_input.shape):
                if is_concrete_int(dim):
                    valid_shape.append(dim)
                else:
                    valid_shape.append(dim.node.hint)

            real_fake_tensor_inputs[input_name] = gen_random_inputs(
                valid_shape, fake_tensor_input.dtype, fake_tensor_input.device
            )

    return real_fake_tensor_inputs


class TorchFxToGHL:
    """Converter from PyTorch FX graphs to TRACE GHL representation.

    This class manages the complete conversion process from PyTorch FX graphs
    to TRACE's Graph Hook Library format, including pattern matching, shape
    propagation, graph construction, and transformation application.

    Attributes:
        options: CompileOptions controlling conversion behavior.
        system: Hardware system specification.
        input_names: List of input parameter names.
        fake_tensor_inputs: Fake tensors for shape inference.
        gm: PyTorch FX GraphModule being converted.
        layer_job_graph: Resulting GHL graph (FX GraphModule or LayerJobGraph).

    Example:
        Converting an FX graph::

            compiler = TorchFxToGHL(gm, fake_inputs, input_names, system, options, dynamic_dims)
            callable_graph = compiler.create_callable_graph()
            output = callable_graph(input_tensor)

    Note:
        The conversion process includes:
        1. Optional pattern matching on the FX graph
        2. Shape propagation
        3. Lowering to GHL VirtualNodes
        4. Optional transformation pipeline application

    See Also:
        - :class:`CallableLayerJobGraph`: Executable wrapper for the result
        - :func:`construct_layer_job_graph`: Core graph construction
        - :class:`CompileOptions`: Configuration options
    """

    def __init__(
        self, gm, fake_tensor_inputs, input_names, system, options: CompileOptions, dynamic_dims
    ):
        """Initialize the FX to GHL converter.

        Args:
            gm: PyTorch FX GraphModule to convert.
            fake_tensor_inputs: Fake tensors for shape inference.
            input_names: List of input parameter names.
            system: Hardware system specification.
            options: CompileOptions controlling conversion behavior.
            dynamic_dims: Per-input indices of the dimensions Dynamo treats as dynamic
                (see :func:`~tracesim.torch_compile_backend.dynamic_dims.get_dynamic_dims`).

        Note:
            The conversion process begins immediately in __init__, with
            the result stored in self.layer_job_graph.
        """
        self.options = options
        self.system = system
        self.input_names = input_names
        self.args_idx = 0
        self.input_idx = 0
        self.fake_tensor_inputs = fake_tensor_inputs
        self.args_iter = iter(fake_tensor_inputs)
        self.gm = gm
        assert os.path.isfile(options.system_path)
        self.node_types = {}
        assert len(self.input_names) == len(fake_tensor_inputs)
        if options.render_pdfs:
            plot_fx_graph(gm, "debug/current_graph.svg")

        logging.info("Constructed torch.fx graph ...")
        # Perform pattern matching.
        if options.torch_pattern_matching:
            with unset_fake_temporarily():
                real_tensor_inputs = convert_fake_tensor_inputs(input_names, fake_tensor_inputs)
                reference_output = self.gm(**real_tensor_inputs)

            initialized_patterns = []
            for pattern in options.torch_patterns:
                initialized_patterns.append(pattern(input_names, fake_tensor_inputs))
            pm = PassManager(
                passes=list(initialized_patterns),
                run_checks_after_each_pass=True,
                suppress_check_failures=False,
            )
            gm.meta["real_tensor_inputs"] = real_tensor_inputs

            def verify_integrity(gm):
                with unset_fake_temporarily():
                    if not torch.isclose(
                        gm(**gm.meta["real_tensor_inputs"])[0],
                        reference_output[0],
                        rtol=1e-4,
                    ).all():
                        plot_fx_graph(gm, "debug/corrupted_graph.svg")
                        raise Exception("Transformation corrupted graph")

                return True

            def checks(gm):
                # if options.render_pdfs:
                #     plot_fx_graph(gm, "debug/transformed_graph.svg")
                verify_integrity(gm)

            pm.add_checks(checks)
            pm(self.gm)
            real_tensor_inputs.clear()

        remove_floating_nodes(gm.graph, fake_tensor_inputs)
        gm.graph.lint()
        if options.render_pdfs:
            plot_fx_graph(gm, "debug/post_torch_transforms.svg")

        node_shapes = dshape_prop(gm, fake_tensor_inputs)
        if options.render_pdfs:
            plot_fx_graph(gm, "debug/dshape_prop.pdf")
        if options.level == Level.FX:
            self.layer_job_graph = gm
            return
        # Lower the graph and propagate inputs through it.
        logging.info("Lowering torch.fx graph to the Graph Hook Library (GHL) ...")
        layer_job_graph = construct_layer_job_graph(
            self.gm,
            options,
            system=system,
            node_shapes=node_shapes,
            dynamic_symbols=get_dynamic_symbols(fake_tensor_inputs, dynamic_dims),
        )
        layer_job_graph.write_graph("debug/layers", render_pdf=options.render_pdfs)

        if options.level == Level.JOB:
            apply_trace_transformations(
                options.pipeline_path,
                layer_job_graph=layer_job_graph,
                options=options,
                system=system,
            )

        self.layer_job_graph = layer_job_graph

    def create_callable_graph(self) -> CallableLayerJobGraph:
        """Create an executable wrapper for the converted graph.

        Returns:
            CallableLayerJobGraph ready for execution.

        Example:
            Creating and executing a callable graph::

                compiler = TorchFxToGHL(gm, fake_inputs, input_names, system, options, dynamic_dims)
                callable_graph = compiler.create_callable_graph()
                output = callable_graph(input_tensor)
        """
        return CallableLayerJobGraph(
            graph=self.layer_job_graph,
            input_names=self.input_names,
            system=self.system,
            options=self.options,
        )
