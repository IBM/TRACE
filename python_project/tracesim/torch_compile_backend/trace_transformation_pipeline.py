# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""YAML-driven transformation pipeline execution for TRACE.

This module provides the infrastructure for executing transformation pipelines
defined in YAML files. It handles function resolution, argument binding, and
namespace management to enable declarative specification of complex graph
transformation sequences.

The pipeline system supports:
    - Dynamic function resolution from modules or namespace objects
    - Dotted name resolution (e.g., "options.system_path")
    - Return value capture and namespace injection
    - Conditional execution with run_if clauses
    - Automatic graph visualization generation

Example:
    Basic pipeline execution::

        from tracesim.torch_compile_backend.trace_transformation_pipeline import apply_trace_transformations

        apply_trace_transformations(
            "yaml/transformation_pipeline.yaml",
            layer_job_graph=graph,
            options=options,
            system=system
        )

See Also:
    - :func:`apply_trace_transformations`: Main pipeline execution function
    - :class:`CompileOptions`: Configuration options
    - :mod:`tracesim.trace_bindings`: C++ transformation bindings
"""

import yaml
from typing import Any, Tuple, Dict
import importlib
import tracesim.logging.logging as logging


def _resolve_name(name: Any, namespace: Dict[str, Any]) -> Any:
    """Resolve a dotted name from the namespace.

    Resolves dotted attribute access (e.g., "options.system_path") by
    traversing the namespace and following attribute chains. If resolution
    fails at any point, returns the name as-is.

    Args:
        name: Name to resolve. May be a string with dots (e.g., "obj.attr.subattr")
            or any other type (returned unchanged).
        namespace: Dictionary mapping names to objects for resolution.

    Returns:
        Resolved object if name is a resolvable string, otherwise returns
        name unchanged.

    Example:
        Resolving dotted names::

            namespace = {"options": CompileOptions(system_path="yaml/system.yaml")}
            path = _resolve_name("options.system_path", namespace)
            # Returns: "yaml/system.yaml"

            literal = _resolve_name("literal_string", namespace)
            # Returns: "literal_string" (not in namespace)

    Note:
        Non-string inputs are returned unchanged without attempting resolution.
    """
    if not isinstance(name, str):
        return name
    parts = name.split(".")
    obj = namespace.get(parts[0])
    if obj is None:
        return name  # treat as literal string if base not provided
    try:
        for p in parts[1:]:
            obj = getattr(obj, p)
        return obj
    except AttributeError:
        return name  # treat as literal string


def _collect_args(args_list, namespace: Dict[str, Any]) -> Tuple[list, Dict[str, Any]]:
    """Convert YAML arguments list to positional and keyword arguments.

    Processes the arguments list from a YAML transformation specification,
    resolving dotted names and separating positional from keyword arguments.
    Dictionary items become keyword arguments, while other items become
    positional arguments.

    Args:
        args_list: List of argument specifications from YAML. May contain:
            - Strings or other values (become positional args)
            - Dictionaries (become keyword args)
        namespace: Dictionary for resolving dotted names.

    Returns:
        Tuple of (positional_args, keyword_args) where:
            - positional_args: List of resolved positional arguments
            - keyword_args: Dictionary of resolved keyword arguments

    Example:
        Processing mixed arguments::

            args_list = ["layer_job_graph", {"system": "system"}]
            namespace = {"layer_job_graph": graph, "system": sys_obj}
            pos_args, kw_args = _collect_args(args_list, namespace)
            # pos_args = [graph]
            # kw_args = {"system": sys_obj}
    """
    args = []
    kwargs: Dict[str, Any] = {}
    for item in args_list or []:
        if isinstance(item, dict):
            for k, v in item.items():
                kwargs[k] = _resolve_name(v, namespace)
        else:
            args.append(_resolve_name(item, namespace))
    return args, kwargs


def _build_namespace(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Build a unified namespace from mixed positional and keyword arguments.

    Merges multiple sources of namespace bindings into a single dictionary,
    with later entries overriding earlier ones. Supports dictionaries,
    (name, value) tuples, and keyword arguments.

    Args:
        *args: Positional arguments, which may be:
            - Dictionaries: Merged into namespace
            - 2-tuples (name, value): Added as name=value binding
        **kwargs: Keyword arguments merged into namespace.

    Raises:
        ValueError: If positional argument is not a dictionary or tuple

    Returns:
        Unified namespace dictionary with all bindings merged.

    Example:
        Building namespace from multiple sources::

            ns = _build_namespace(
                {"layer_job_graph": graph},
                ("options", opts),
                system=sys_obj
            )
            # Result: {"layer_job_graph": graph, "options": opts, "system": sys_obj}

    Note:
        Later entries override earlier ones. Keyword arguments have highest
        priority, followed by positional arguments in order.
    """
    ns: Dict[str, Any] = {}
    # positional
    for item in args:
        if isinstance(item, dict):
            ns.update(item)
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            ns[item[0]] = item[1]
        else:
            raise ValueError("Positional arg without a key not allowed in _build_namespace")
    # keyword
    ns.update(kwargs)
    return ns


def apply_trace_transformations(
    yaml_file: str, *namespace_args: Any, **namespace_kwargs: Any
) -> None:
    """Execute a YAML-defined transformation pipeline on a layer job graph.

    Reads a YAML file specifying a sequence of function calls and executes them
    in order, resolving arguments from the provided namespace. Supports dynamic
    function resolution, return value capture, conditional execution, and
    automatic graph visualization.

    The YAML file should contain a list of transformation specifications, each with:
        - Function name as the key
        - Configuration dict with:
            - `import`: Module path to import function from (e.g., "tracesim.trace_bindings")
            - `arguments`: List of positional args and dicts for keyword args
            - `return`: Optional variable name to capture return value
            - `logging`: Optional log message to display
            - `run_if`: Optional condition to evaluate for conditional execution
            - `generate_graphs`: Optional path to write graph visualization

    Args:
        yaml_file: Path to YAML file defining the transformation pipeline.
        *namespace_args: Positional arguments for building the namespace.
            Typically dictionaries or (name, value) tuples.
        **namespace_kwargs: Keyword arguments for building the namespace.
            Common keys: layer_job_graph, options, system.

    Raises:
        ValueError: If a parent object cannot be resolved from namespace.
        RuntimeError: If neither parent nor import is specified for a function,
            or if graph generation is requested without layer_job_graph.
        FileNotFoundError: If the YAML file does not exist.

    Example:
        Basic pipeline execution::

            from tracesim.torch_compile_backend.trace_transformation_pipeline import apply_trace_transformations

            apply_trace_transformations(
                "yaml/transformation_pipeline.yaml",
                layer_job_graph=graph,
                options=options,
                system=system
            )

        Example YAML structure::

            - map_jobs:
                import: .mapping_placement
                logging: "Mapping virtual nodes..."
                arguments:
                  - layer_job_graph
                  - options
                return: mapping_d

            - apply_transformation:
                import: tracesim.trace_bindings
                logging: "Lowering to jobs..."
                arguments:
                  - layer_job_graph
                  - "lower_layers_to_jobs"
                  - system: system
                  - mappings: mapping_d
                generate_graphs: "debug/jobs_lowered"

    Note:
        The function modifies the layer_job_graph in-place through the
        transformations. Return values from transformations can be captured
        and used in subsequent transformations via the `return` field.

    See Also:
        - :class:`CompileOptions`: Configuration options passed to transformations
        - :func:`tracesim.trace_bindings.apply_transformation`: C++ transformation application
        - :func:`tracesim.trace_bindings.apply_isomorphism`: C++ isomorphism application
    """
    namespace = _build_namespace(*namespace_args, **namespace_kwargs)

    with open(yaml_file, "r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)

    call_specs = spec if isinstance(spec, list) else [spec]
    for entry in call_specs:
        if not isinstance(entry, dict):
            continue
        for func_name, config in entry.items():
            if "run_if" in config and not eval(config.get("run_if")):
                logging.info(f"Skipping transformation {func_name}")
                continue

            if "logging" in config:
                logging.info(config.get("logging"))
            # Normalize list-format blocks into a single dict
            if isinstance(config, list):
                combined: Dict[str, Any] = {}
                for item in config:
                    if isinstance(item, dict):
                        combined.update(item)
                config = combined
            if "parent" in config:
                parent_name = config.get("parent")
                parent_obj = _resolve_name(parent_name, namespace)
                if parent_obj is None or isinstance(parent_obj, str):
                    raise ValueError(
                        f"Could not resolve parent '{parent_name}' from provided namespace."
                    )
            elif "import" in config:
                parent_obj = importlib.import_module(config.get("import"), package=__package__)
            else:
                raise RuntimeError(f"Neither parent nor import specified for function {func_name}")
            args_list = config.get("arguments", [])
            pos_args, kw_args = _collect_args(args_list, namespace)

            # Optional capture name for the return value
            return_name = config.get("return")

            # Fetch the callable and invoke
            fn = getattr(parent_obj, func_name)
            if isinstance(return_name, str) and return_name.strip():
                ret = fn(*pos_args, **kw_args)
                namespace[return_name] = ret
            else:
                # No return binding specified: call and discard the result
                fn(*pos_args, **kw_args)

            # Optional generate graphs after transformation application
            generate_graphs = config.get("generate_graphs")
            if generate_graphs:
                if "layer_job_graph" not in namespace:
                    raise RuntimeError(
                        "Generation of job graph requested, but no layer_job_graph passed"
                    )
                else:
                    namespace["layer_job_graph"].write_graph(
                        generate_graphs, render_pdf=namespace["options"].render_pdfs
                    )
