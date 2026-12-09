# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

# pyright: reportCallIssue=false
# pyright: reportAttributeAccessIssue=false
"""Utilities for registering TRACE custom ops and applying FX graph rewrites.

This module provides two groups of helpers used by the TRACE PyTorch
transformation layer:

- custom-op registration helpers built around :func:`torch.library.custom_op`
- reusable base classes for FX pattern replacement and pass-style rewrites

The registration helpers preserve callable signatures and annotations so that
custom ops and fake implementations expose the same parameter structure as the
Python implementation functions they wrap.

Rather than trying to understand the code here, its better to just refer to the
patterns defined in torch_fx_patterns.py
"""

import typing
import inspect

import tracesim.logging.logging as logging
import torch
from torch.fx import replace_pattern
from torch.fx.passes.infra.pass_base import PassBase, PassResult
from typing import Any


def mirror_signature(src_func):
    """Create a decorator that copies a source function signature onto a wrapper.

    The returned decorator builds a new wrapper function whose parameter list
    matches ``src_func`` exactly, then forwards all arguments to the decorated
    implementation. It also copies the source annotations onto the generated
    wrapper.

    Args:
        src_func: Function whose signature and annotations should be mirrored.

    Returns:
        A decorator that wraps another callable with the same signature as
        ``src_func``.
    """
    sig = inspect.signature(src_func)

    def decorator(impl):
        # Build a wrapper function text with the exact same parameter list.
        params_code = ", ".join(str(p) for p in sig.parameters.values())
        names = ", ".join(p.name for p in sig.parameters.values())

        # wrapper(arg1, arg2, ...) -> impl(arg1, arg2, ...)
        src = f"def _wrapped({params_code}):\n    return _impl({names})\n"

        ns = impl.__globals__.copy()  # inherit same global namespace as impl
        ns["_impl"] = impl  # keep reference to implementation
        exec(src, ns)
        wrapped = ns["_wrapped"]
        # (Optional) preserve metadata
        wrapped.__annotations__ = dict(getattr(src_func, "__annotations__", {}))
        wrapped.__name__ = impl.__name__
        wrapped.__qualname__ = impl.__qualname__ if hasattr(impl, "__qualname__") else impl.__name__
        return wrapped

    return decorator


def _is_tensor_type(ann) -> bool:
    """Return whether an annotation directly or indirectly contains ``Tensor``.

    Args:
        ann: Annotation object to inspect.

    Returns:
        ``True`` when the annotation is ``torch.Tensor`` or a composite typing
        annotation containing it, otherwise ``False``.
    """
    if ann is torch.Tensor:
        return True

    origin = typing.get_origin(ann)
    if origin is None:
        return False

    # Handle Optional[T], Union[T, ...], List[T], Tuple[T, ...], etc.
    args = typing.get_args(ann)
    return any(_is_tensor_type(a) for a in args)


def _has_tensor_annotation(fun) -> bool:
    """Return whether any parameter annotation on a callable contains ``Tensor``.

    This helper resolves type hints when possible and falls back to raw
    ``__annotations__`` if resolution fails.

    Args:
        fun: Callable whose parameter annotations should be inspected.

    Returns:
        ``True`` if at least one parameter annotation is or contains
        ``torch.Tensor``; otherwise ``False``.
    """
    try:
        # Resolves forward refs and string annotations
        hints = typing.get_type_hints(fun)
    except Exception:
        # Fallback if resolution fails
        hints = getattr(fun, "__annotations__", {})

    sig = inspect.signature(fun)

    for name, param in sig.parameters.items():
        ann = hints.get(name, param.annotation)

        if ann is inspect._empty:
            continue

        if _is_tensor_type(ann):
            return True

    return False


def register_trace_op(name):
    """Register a Python implementation as a TRACE custom operator.

    The decorator registers the wrapped function under the ``trace_ops::``
    namespace using :func:`torch.library.custom_op`. It mirrors the original
    function signature onto the registered callable and also registers the same
    callable as the fake implementation.

    If any parameter annotation contains ``torch.Tensor``, the custom op is
    registered for both CPU and CUDA device types. Ops without tensors cannot
    be registered with specific devices.

    Args:
        name: Unqualified operator name to register below the ``trace_ops::``
            namespace.

    Returns:
        A decorator that registers the provided function and returns the
        original function object.
    """
    qualname = f"trace_ops::{name}"

    def decorator(fun):
        wrapped = mirror_signature(fun)(fun)

        kwargs: dict[str, Any] = {"mutates_args": ()}
        if _has_tensor_annotation(fun):
            kwargs["device_types"] = ["cpu", "cuda"]
        op = torch.library.custom_op(qualname, **kwargs)(wrapped)
        op.register_fake(wrapped)
        return fun

    return decorator


class BasePattern:
    """Base callable wrapper for FX subgraph pattern replacement.

    Subclasses define :meth:`pattern_to_match` and either ``replacement`` or
    :meth:`replacement_impl`. When invoked, the instance applies
    :func:`torch.fx.replace_pattern` to the provided graph module and can repeat
    the replacement until no more matches remain when ``recursive`` is enabled.

    Attributes:
        recursive: Whether to repeatedly apply the pattern until no matches
            remain.
    """

    recursive = False

    def __init__(self, _, __, recursive=False):
        """Initialize the pattern wrapper.

        Args:
            _: Unused positional argument supplied by the surrounding pass
                infrastructure.
            __: Unused positional argument supplied by the surrounding pass
                infrastructure.
            recursive: Whether to keep applying the pattern while matches are
                still found.
        """
        self.recursive = recursive

    @staticmethod
    def pattern_to_match(*args: Any, **kwargs: Any):
        """Describe the FX subgraph pattern to match.

        Args:
            *args: Pattern inputs supplied by FX pattern matching.
            **kwargs: Additional pattern inputs supplied by FX pattern matching.

        Raises:
            NotImplementedError: Always raised by the base class.
        """
        raise NotImplementedError

    @staticmethod
    def replacement_impl(*args: Any, **kwargs: Any):
        """Describe the replacement subgraph for a matched pattern. This can
        be used in lieu of defining an explicit replacement, and will mirror
        the function signature of pattern_to_match, reducing programming overhead
        when defining complex match/replacement patterns.

        Args:
            *args: Replacement inputs supplied by FX pattern matching.
            **kwargs: Additional replacement inputs supplied by FX pattern
                matching.

        Raises:
            NotImplementedError: Always raised by the base class.
        """
        raise NotImplementedError

    def __call__(self, graph_module: torch.fx.GraphModule):
        """Apply the pattern replacement to a graph module.

        If the subclass does not define ``replacement`` directly, this method
        creates one by mirroring the signature of :meth:`pattern_to_match` onto
        :meth:`replacement_impl`.

        Args:
            graph_module: FX graph module to rewrite in place.

        Returns:
            A pass result containing the rewritten graph module.

        Raises:
            StopIteration: If recursive replacement reaches 100 iterations.
        """
        if not hasattr(self, "replacement"):
            # Create a `replacement` that has the SAME signature as pattern_to_match
            self.replacement = mirror_signature(self.pattern_to_match)(self.replacement_impl)

        logging.info(f"Applying transformation {type(self).__name__}")
        ret = replace_pattern(graph_module, self.pattern_to_match, self.replacement)
        iteration = 0
        while self.recursive and len(ret) != 0:
            ret = replace_pattern(graph_module, self.pattern_to_match, self.replacement)
            iteration += 1
            if iteration == 100:
                raise StopIteration(
                    f"Recursive transformation {type(self).__name__} ran 100 times."
                )
        return PassResult(graph_module, modified=True)


class PassReplace(PassBase):
    """Base class for pass-style FX graph rewrites.

    Subclasses implement :meth:`transform` and may use ``input_names`` and
    ``inputs`` to drive shape propagation or other graph analyses before
    rewriting nodes.
    """

    def __init__(self, input_names, inputs):
        """Store pass inputs used by concrete rewrite passes.

        Args:
            input_names: Ordered names for graph inputs.
            inputs: Mapping of input names to example values.
        """
        self.input_names = input_names
        self.inputs = inputs

    def transform(self, graph_module: torch.fx.GraphModule):
        """Rewrite a graph module in place.

        Args:
            graph_module: FX graph module to transform.

        Raises:
            NotImplementedError: Always raised by the base class.
        """
        raise NotImplementedError("Must override transform")

    def call(self, graph_module: torch.fx.GraphModule):
        """Execute the pass on a graph module.

        Args:
            graph_module: FX graph module to transform.

        Returns:
            A pass result containing the transformed graph module.
        """
        logging.info(f"Applying transformation {type(self).__name__}")
        self.transform(graph_module)
        return PassResult(graph_module, modified=True)
