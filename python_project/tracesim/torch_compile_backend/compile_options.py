# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Configuration options for TRACE compilation and profiling.

This module defines the CompileOptions dataclass and Level enumeration that
control all aspects of TRACE compilation behavior, including transformation
pipelines, scheduling strategies, hardware mapping preferences, and performance
logging.

CompileOptions serves as the central configuration interface for the TRACE
torch.compile backend, passed to torch.compile via the options parameter.

The main components are:
    - Level: Enumeration of compilation levels (FX, LAYER, JOB)
    - CompileOptions: Comprehensive configuration dataclass

Example:
    Basic compilation configuration::

        from tracesim.torch_compile_backend.compile_options import CompileOptions
        import torch

        options = CompileOptions(
            system_path="yaml/system.yaml",
            pipeline_path="yaml/transformation_pipeline.yaml",
            torch_pattern_matching=True,
            scheduling_strategy="ConflictAwareScheduler",
            performance_logging=True
        )

        compiled_model = torch.compile(model, backend="trace", options=options)
        output = compiled_model(input_tensor)

See Also:
    - :class:`TRACECompile`: Uses CompileOptions for backend configuration
    - :func:`register_backend.compiler_fn_aot`: Backend entry point
    - :mod:`tracesim.torch_compile_backend`: Backend module overview
"""

from dataclasses import dataclass, field, asdict
from typing import Optional
from enum import Enum
from ..ops.utils import BasePattern
import tracesim.trace_bindings as traceb
import tracesim.logging.logging as logging


class Level(Enum):
    FX = 0
    LAYER = 1
    JOB = 2


@dataclass
class CompileOptions:
    """Path to the hardware specification YAML file."""

    system_path: str
    """Path to save/load virtual op to hardware flavor mappings."""
    mapping_path: str = "yaml/mapping.yaml"
    """Whether to reuse existing mapping file. None prompts user if interactive."""
    reuse_mapping: Optional[bool] = None
    """Path to save/load job placement assignments."""
    placement_path: str = "yaml/placement.yaml"
    """Whether to reuse existing placement file. None prompts user if interactive."""
    reuse_placement: Optional[bool] = None
    """Path to GHL transformation pipeline YAML."""
    pipeline_path: str = "yaml/transformation_pipeline.yaml"
    """Path to post-execution transformation pipeline YAML."""
    post_exec_pipeline_path: str = ""
    """Path to save/load transfer job routing."""
    routing_path: str = "yaml/routing.yaml"
    """Whether to reuse existing routing file. None prompts user if interactive."""
    reuse_routing: Optional[bool] = None
    """Compilation level: FX (PyTorch only), LAYER (VirtualNodes), or JOB (full hardware)."""
    level: Level = Level.JOB
    """Enable PyTorch pattern matching transformations."""
    torch_pattern_matching: bool = True
    """List of pattern classes to apply during PyTorch transformation."""
    torch_patterns: list[BasePattern] = field(default_factory=lambda: [])
    """Name of scheduler to use (e.g., 'ConflictAwareScheduler'). None prompts user."""
    scheduling_strategy: Optional[str] = None
    """Whether to reuse existing layer job graph from cache."""
    reuse_layer_job_graph: bool = False
    """Enable performance data export after scheduling."""
    performance_logging: bool = False
    """Path to save performance logging output."""
    performance_logging_path: str = "performance.yaml"
    """Whether to render debug graphs as PDFs. Can greatly degrade performance. DOT files always generated"""
    render_pdfs: bool = True
    """List of stages to pause for interactive editing (e.g., ['mapping', 'placement'])."""
    interactive: list[str] = field(default_factory=lambda: [])
    """Hardware preference when multiple implementations match (ANALOG or DIGITAL)."""
    mapping_preference: traceb.MappingPreference = traceb.MappingPreference.ANALOG
    """Verify generated schedule to detect memory and resource contention/conflicts."""
    verify_schedule: bool = False
    """Dictionary of system parameter overrides to apply at runtime."""
    system_overrides: Optional[dict] = None
    """Level at which to log messages. Set by setting log_level"""
    _log_level: int = logging.INFO

    @property
    def log_level(self) -> int:
        return self._log_level

    @log_level.setter
    def log_level(self, level: int):
        self._log_level = level
        spdlog_level = CompileOptions.level_to_spdlog_level[level]
        traceb.set_log_level(spdlog_level)

    level_to_spdlog_level = {
        logging.TRACE: "trace",
        logging.DEBUG: "debug",
        logging.INFO: "info",
        logging.WARNING: "warn",
        logging.ERROR: "err",
        logging.CRITICAL: "err",
        logging.NOTSET: "off",
    }

    def __init__(self, **kwargs):
        self.mapping_path = "yaml/mapping.yaml"
        self.reuse_mapping = None
        self.placement_path = "yaml/placement.yaml"
        self.reuse_placement = None
        self.pipeline_path = "yaml/transformation_pipeline.yaml"
        self.post_exec_pipeline_path = ""
        self.routing_path = "yaml/routing.yaml"
        self.reuse_routing = None
        self.level = Level.JOB
        self.torch_pattern_matching = True
        self.torch_patterns = []
        self.scheduling_strategy = None
        self.reuse_layer_job_graph = False
        self.performance_logging = False
        self.performance_logging_path = "performance.yaml"
        self.render_pdfs = True
        self.interactive = []
        self.mapping_preference = traceb.MappingPreference.ANALOG
        self.verify_schedule = False
        self.system_overrides = None
        self._log_level = logging.INFO
        self.set_with_kwargs(**kwargs)

    def set_with_kwargs(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    # This is used to dump the config to yaml to inspect it,
    # and also as arguments to the placement task. The names
    # of fields here must match the ones in placement_bindings.cpp
    # for instance.
    def to_kwargs(self) -> dict:
        result = asdict(self)
        return result
