# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""TRACE backend registration for PyTorch torch.compile.

This module provides the integration layer between PyTorch's torch.compile
infrastructure and TRACE's hardware-aware compilation pipeline. It handles
backend registration, multi-tenant compilation support, and the coordination
of the compilation process.

The main entry points are:
    - register_trace_backend(): Registers TRACE as a torch.compile backend
    - TRACECompile: Main compilation backend class
    - compiler_fn_aot: Compiler function using AOT Autograd

Example:
    Basic usage with torch.compile::

        from tracesim.torch_compile_backend import CompileOptions
        import torch

        options = CompileOptions(system_path="yaml/system.yaml")
        model = torch.compile(my_model, backend="trace", options=options)
        output = model(input_tensor)

Note:
    Multi-tenant compilation support (LazyCompiledModule) is experimental
    and not actively used in production. For standard usage, compile models
    individually.

See Also:
    - :class:`CompileOptions`: Configuration options for compilation
    - :class:`TorchFxToGHL`: FX graph to GHL conversion
    - :mod:`tracesim.torch_compile_backend`: Backend module overview
"""

import inspect

import torch
from torch._dynamo.backends.common import aot_autograd

from torch._dynamo import register_backend
from .torch_fx_to_layer_job_graph import TorchFxToGHL
from .dynamic_dims import get_dynamic_dims
from tracesim.yaml_parser.system import parse_system_yaml
import tracesim.trace_bindings as traceb


class TRACECompileWrapper:
    """Wrapper for multi-tenant TRACE compilation. (Can be ignored in most cases.)

    This class coordinates the compilation of multiple models in a multi-tenant
    scenario, managing input mappings and parameter passing across models.

    Attributes:
        compiler: The TRACECompile instance managing compilation.
        inputs: List of captured input tensors for each model.
        input_maps: List of dictionaries mapping input names to positions.

    Note:
        This class is part of the experimental multi-tenant compilation
        feature and is not actively used in production workflows.
    """

    def __init__(self, compiler):
        """Initialize the compilation wrapper.

        Args:
            compiler: TRACECompile instance to wrap.
        """
        self.compiler = compiler
        self.inputs = []
        self.input_maps = []
        self.dynamic_dims = None

    def save_user_input_mapping(self, flat_names):
        """Save mapping from user input names to tensor positions.

        Extracts input names from FX graph placeholder nodes and creates
        a mapping to their positions in the input list, filtering out
        parameter tensors.

        Args:
            flat_names: List of node names from the FX graph.

        Note:
            Only processes names starting with "l_" that don't contain
            "_parameters_", stripping the "l_" prefix and trailing underscore.
        """
        mapping = {}
        for i, name in enumerate(flat_names):
            if name.startswith("l_") and "_parameters_" not in name:
                mapping[name[2:-1]] = i
        self.input_maps.append(mapping)

    def get_params(self, model_idx, inputs):
        """Retrieve and update parameters for a specific model.

        Args:
            model_idx: Index of the model in the multi-tenant setup.
            inputs: Dictionary of input name to tensor mappings.

        Returns:
            List of input tensors for the specified model with updated values.
        """
        for name, input in inputs.items():
            self.inputs[model_idx][self.input_maps[model_idx][name]] = input
        return self.inputs[model_idx]

    def compiler_fn(self, gm, example_inputs):
        """Compiler function for multi-tenant model compilation.

        Captures input mappings and delegates to AOT Autograd for
        decomposition and forward compilation.

        Args:
            gm: PyTorch FX GraphModule to compile.
            example_inputs: Example input tensors for shape inference.

        Returns:
            Compiled graph module from AOT Autograd.

        Note:
            This method saves captured parameters and input mappings
            for later reconstruction during execution.
        """
        # capture relative input placements so we can reconstruct the relative input ordering later
        self.save_user_input_mapping(
            [node.name for node in gm.graph.nodes if node.op == "placeholder"]
        )
        # Mainly to save captured parameters
        self.inputs.append(example_inputs)
        self.dynamic_dims = get_dynamic_dims(gm)

        return aot_autograd(decompositions=None, fw_compiler=self, bw_compiler=None)(
            gm, example_inputs
        )

    def __call__(self, gm, fake_tensor_inputs):
        """Process a model graph with fake tensor inputs.

        Args:
            gm: PyTorch FX GraphModule to process.
            fake_tensor_inputs: Fake tensors for shape inference.

        Returns:
            Processed model graph from the compiler.
        """
        return self.compiler.process_model(gm, fake_tensor_inputs, self.dynamic_dims)


class LazyCompiledModule(torch.nn.Module):
    """Lazy compilation wrapper for multi-tenant model execution.

    This module enables lazy compilation of multiple models that share
    resources, compiling them on first execution and caching the result
    for subsequent calls.

    Attributes:
        models: List of PyTorch models to compile together.
        compiler_wrapper: TRACECompileWrapper instance managing compilation.
        _compiled_kernel: Cached compiled graph (None until first execution).

    Note:
        This is an experimental feature for multi-tenant scenarios and is
        not actively used in production. Standard single-model compilation
        is recommended for most use cases.

    Example:
        Multi-tenant compilation (experimental)::

            models = [model1, model2, model3]
            compiler = TRACECompile(options)
            lazy_module = LazyCompiledModule(models, TRACECompileWrapper(compiler))
            output = lazy_module(input1, input2, input3)
    """

    def __init__(self, models, compiler: TRACECompileWrapper):
        """Initialize the lazy compiled module.

        Args:
            models: List of PyTorch models or single model to compile.
            compiler: TRACECompileWrapper instance for compilation.
        """
        super().__init__()
        self.models = models
        self.compiler_wrapper = compiler
        self._compiled_kernel = None

    def get_model_args(self, idx, offset, *args, **kwargs):
        """Extract arguments for a specific model from combined inputs.

        Args:
            idx: Index of the model to extract arguments for.
            offset: Current position in the positional arguments list.
            *args: Positional arguments for all models.
            **kwargs: Keyword arguments for all models.

        Returns:
            Tuple of (model_args_dict, new_offset) where model_args_dict
            contains the arguments for the specified model and new_offset
            is the updated position in the args list.

        Note:
            Model inputs are prefixed with "idx#" in kwargs for multi-tenant
            scenarios, except for model 0 which uses unprefixed names.
        """
        sig = inspect.signature(self.models[idx].forward)
        input_names = list(sig.parameters.keys())
        curr_args = {}
        for input_name in input_names:
            lookup_name = input_name
            if idx:
                lookup_name = str(idx) + "#" + lookup_name
            if lookup_name not in kwargs:
                curr_args[input_name] = args[offset]
                offset += 1
            else:
                curr_args[input_name] = kwargs[lookup_name]
        return curr_args, offset

    def restricted_call(self, models: list[int], *args, **kwargs):
        """Execute a subset of multi-tenant models simultaneously.

        Executes only the specified models from the multi-tenant graph,
        enabling selective execution of model subsets.

        Args:
            models: List of model indices to execute.
            *args: Positional arguments for the models.
            **kwargs: Keyword arguments for the models.

        Returns:
            Output from executing the specified model subset, or None
            if the compiled kernel is not yet initialized.

        Note:
            This method requires the compiled kernel to be initialized
            via a prior call to forward().
        """
        if self._compiled_kernel is None:
            return None

        flatten_input_names = []
        inputs_flat = []
        offset = 0
        for model in models:
            curr_args, offset = self.get_model_args(model, offset, *args, **kwargs)
            inputs_flat.extend(self.compiler_wrapper.get_params(model, curr_args))
            # Here we need the lowered names
            flatten_input_names.extend(self.compiler_wrapper.compiler.input_names[model])

        return self._compiled_kernel.restricted_call(models, flatten_input_names, *inputs_flat)

    def forward(self, *args, **kwargs):
        """Execute forward pass on all models simultaneously.

        Compiles all models on first call (lazy compilation) and caches
        the result. Subsequent calls reuse the cached compiled graph.
        Scheduling accounts for resource contention across models.

        Args:
            *args: Positional arguments for all models.
            **kwargs: Keyword arguments for all models.

        Returns:
            Combined output from all models.

        Note:
            The scheduling strategy specified in CompileOptions determines
            how resource contention is handled across models.
        """
        if self._compiled_kernel is None:
            offset = 0
            for i, model in enumerate(self.models):
                torch._dynamo.reset()
                curr_graph = torch.compile(model, backend=self.compiler_wrapper.compiler_fn)
                curr_args, offset = self.get_model_args(i, offset, *args, **kwargs)
                curr_graph(**curr_args)
            self._compiled_kernel = self.compiler_wrapper.compiler.combined_graph

        # Replace inputs and get full inputs + params
        inputs_flat = []
        offset = 0
        for i in range(len(self.models)):
            curr_args, offset = self.get_model_args(i, offset, *args, **kwargs)
            inputs_flat.extend(self.compiler_wrapper.get_params(i, curr_args))

        return self._compiled_kernel(*inputs_flat)


class TRACECompile:
    """Main TRACE compilation backend for PyTorch models.

    This class manages the compilation process, including system loading,
    graph transformation, and multi-model merging for multi-tenant scenarios.

    Attributes:
        options: CompileOptions instance controlling compilation behavior.
        system: Parsed hardware system specification.
        num_graphs: Number of graphs compiled (for multi-tenant tracking).
        input_names: List of input name lists for each compiled model.
        combined_graph: Merged graph for multi-tenant execution (None for single model).

    Example:
        Standard single-model compilation::

            from tracesim.torch_compile_backend import CompileOptions

            options = CompileOptions(
                system_path="yaml/system.yaml",
                scheduling_strategy="ConflictAwareScheduler"
            )
            compiler = TRACECompile(options)
            # Used internally by torch.compile

    See Also:
        - :class:`CompileOptions`: Configuration options
        - :class:`TorchFxToGHL`: FX to GHL conversion
        - :func:`compiler_fn_aot`: Backend entry point
    """

    def __init__(self, options):
        """Initialize the TRACE compilation backend.

        Args:
            options: CompileOptions instance with compilation configuration.

        Note:
            Initializes the ResourceManager singleton with the loaded system.
            This is a known limitation that should be addressed in future versions.
        """
        self.options = options
        self.system = parse_system_yaml(options.system_path, compile_options=options)
        self.num_graphs = 1
        self.input_names = []
        self.combined_graph = None
        # Initialize ResourceManager
        # FIXME: Make this non-singleton
        traceb.ResourceManager.get_instance().init(self.system)

    def compile_graph(self, gm, fake_tensor_inputs, dynamic_dims):
        """Compile a single FX graph to a callable TRACE graph.

        Args:
            gm: PyTorch FX GraphModule to compile.
            fake_tensor_inputs: Fake tensors for shape inference.
            dynamic_dims: Per-input indices of the dimensions Dynamo treats as dynamic.

        Returns:
            CallableLayerJobGraph ready for execution.

        Note:
            This method extracts input names from placeholder nodes and
            delegates to TorchFxToGHL for the actual compilation.
        """
        input_names = [node.name for node in gm.graph.nodes if node.op == "placeholder"]

        compiler = TorchFxToGHL(
            gm, fake_tensor_inputs, input_names, self.system, self.options, dynamic_dims
        )
        return compiler.create_callable_graph()

    def process_model(self, gm, fake_tensor_inputs, dynamic_dims):
        """Process and optionally merge a model graph.

        Compiles the model graph and merges it with existing graphs if
        in multi-tenant mode. Generates debug visualizations of the
        combined graph.

        Args:
            gm: PyTorch FX GraphModule to process.
            fake_tensor_inputs: Fake tensors for shape inference.
            dynamic_dims: Per-input indices of the dimensions Dynamo treats as dynamic.

        Returns:
            Compiled CallableLayerJobGraph for the model.

        Note:
            For multi-tenant scenarios, input names are prefixed with
            the graph number (e.g., "1#input_name") to avoid conflicts.
        """
        graph = self.compile_graph(gm, fake_tensor_inputs, dynamic_dims)

        # merge if combined graph is not none
        if self.combined_graph:
            self.combined_graph.graph.merge(graph.graph, self.num_graphs)
            self.combined_graph.graph.write_graph("debug/combined", render_pdf=True)
            prefix_input_names = [str(self.num_graphs) + "#" + name for name in graph.input_names]
            self.input_names.append(prefix_input_names)
            self.combined_graph.input_names += prefix_input_names
            self.num_graphs += 1
        else:
            self.combined_graph = graph
            self.input_names.append(graph.input_names.copy())

        return graph

    def __call__(self, models):
        """Create a lazy compiled module for single or multiple models.

        Args:
            models: Single PyTorch model or list of models to compile together.

        Returns:
            LazyCompiledModule wrapping the model(s) for lazy compilation.

        Raises:
            AssertionError: If this TRACECompile instance has already been
                used to create a combined graph.

        Note:
            Each TRACECompile instance can only be used once for creating
            a combined graph. This is a known limitation.
        """
        assert (
            self.combined_graph is None
        ), "Currently each TRACECompile instance can only be used for one combined graph"
        return LazyCompiledModule(
            [models] if not isinstance(models, list) else models,
            TRACECompileWrapper(self),
        )


class TRACECompileWrapperAOT:
    """Wrapper for TRACE compilation with AOT Autograd integration.

    This class provides the forward compiler interface required by PyTorch's
    AOT (Ahead-of-Time) Autograd system. It wraps TRACECompile to enable
    operation decomposition and graph tracing before TRACE compilation.

    Attributes:
        compiler: TRACECompile instance to delegate to.

    Note:
        This wrapper is used by compiler_fn_aot to integrate with PyTorch's
        AOT Autograd tracer, which decomposes high-level operations into
        primitives before passing them to TRACE for hardware compilation.

    See Also:
        - :func:`compiler_fn_aot`: Uses this wrapper with aot_autograd
        - :class:`TRACECompile`: The underlying compilation backend
    """

    def __init__(self, compiler, dynamic_dims):
        """Initialize the AOT Autograd wrapper.

        Args:
            compiler: TRACECompile instance to wrap for AOT integration.
            dynamic_dims: Per-input indices of the dimensions Dynamo treats as dynamic,
                taken from the Dynamo graph before AOT Autograd.
        """
        self.compiler = compiler
        self.dynamic_dims = dynamic_dims

    def __call__(self, gm, fake_tensor_inputs):
        """Compile a decomposed graph from AOT Autograd.

        This method is called by AOT Autograd after operation decomposition,
        receiving a graph with primitive operations ready for TRACE compilation.

        Args:
            gm: PyTorch FX GraphModule with decomposed operations.
            fake_tensor_inputs: Fake tensors for shape inference.

        Returns:
            Compiled CallableLayerJobGraph ready for execution.

        Note:
            The input graph has already been processed by AOT Autograd's
            decomposition pass, converting high-level ops to primitives.
        """
        return self.compiler.compile_graph(gm, fake_tensor_inputs, self.dynamic_dims)


def compiler_fn_aot(gm, example_inputs, options=None):
    """Compiler function for TRACE backend using AOT Autograd.

    This function serves as the main entry point for the TRACE backend
    when registered with torch.compile. It integrates with PyTorch's
    AOT (Ahead-of-Time) Autograd system to decompose high-level operations
    into primitives before TRACE hardware compilation.

    The compilation flow is:
        1. torch.compile captures the model as an FX graph
        2. This function wraps TRACE compilation with aot_autograd
        3. AOT Autograd decomposes operations into primitives
        4. TRACECompileWrapperAOT receives the decomposed graph
        5. TRACE compiles to hardware-specific job graph

    Args:
        gm: PyTorch FX GraphModule captured by torch.compile.
        example_inputs: Example input tensors for shape inference.
        options: CompileOptions instance with compilation configuration.
            Defaults to None.

    Returns:
        Compiled graph module ready for execution.

    Note:
        This function disables backward pass compilation (bw_compiler=None)
        as TRACE does not support gradient computation. The AOT Autograd
        tracer decomposes complex operations (e.g., layer_norm, softmax)
        into primitive operations before TRACE compilation.

    Example:
        Used internally by torch.compile::

            import torch
            from tracesim.torch_compile_backend import CompileOptions

            options = CompileOptions(system_path="yaml/system.yaml")
            model = torch.compile(my_model, backend="trace", options=options)

    See Also:
        - :class:`TRACECompile`: Main compilation backend
        - :class:`TRACECompileWrapperAOT`: AOT Autograd integration wrapper
        - :func:`register_trace_backend`: Backend registration
    """
    return aot_autograd(
        decompositions=None,
        fw_compiler=TRACECompileWrapperAOT(TRACECompile(options), get_dynamic_dims(gm)),
        bw_compiler=None,
    )(gm, example_inputs)


def register_trace_backend():
    """Register TRACE as a torch.compile backend.

    This function registers the TRACE backend with PyTorch's compilation
    infrastructure, making it available for use with torch.compile.

    Example:
        Register and use the TRACE backend::

            from tracesim.torch_compile_backend.register_backend import register_trace_backend
            from tracesim.torch_compile_backend import CompileOptions
            import torch

            register_trace_backend()  # Called in tracesim/__init__.py

            options = CompileOptions(system_path="yaml/system.yaml")
            model = torch.compile(my_model, backend="trace", options=options)
            output = model(input_tensor)

    Note:
        This function is typically called automatically when the
        tracesim.torch_compile_backend module is imported, so manual
        registration is usually not necessary.

    See Also:
        - :func:`compiler_fn_aot`: The registered compiler function
        - :class:`CompileOptions`: Configuration options
    """
    register_backend(
        name="trace",
        compiler_fn=compiler_fn_aot,
    )
