# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Unit test for PerformanceLogger pybind11 binding.

Compiles the MLP model to Level.JOB, schedules with ConflictAwareScheduler,
then calls PerformanceLogger.run() directly and asserts that the output YAML
is structurally valid (contains at least one component with active_cycles).

Marked @pytest.mark.slow because it involves a full scheduler + YAML I/O cycle.
"""

import os
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import tracesim.trace_bindings as traceb
from tracesim.torch_compile_backend import CompileOptions
from tracesim.ops.torch_fx_patterns import MMPattern, AddMMPatternSplit
from tracesim.utils.seed import seed_everything
from tests.utils.performance_comparator import extract_active_components, load_performance_yaml

MLP_YAML_DIR = Path(__file__).resolve().parents[2] / "examples" / "MLP" / "yaml"


class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(15, 10)
        self.fc2 = nn.Linear(10, 5, bias=False)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        return x


@pytest.mark.slow
def test_performance_logger_run(tmp_path):
    """
    Verify PerformanceLogger.run() writes a well-formed YAML:
    - file is created at the requested path
    - at least one component is present with an active_cycles entry
    """
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "debug").mkdir()
    shutil.copytree(MLP_YAML_DIR, work_dir / "yaml")
    perf_path = tmp_path / "perf_logger_test.yaml"

    orig_cwd = os.getcwd()
    try:
        os.chdir(work_dir)
        seed_everything(0)
        torch.set_grad_enabled(False)

        from tracesim.torch_compile_backend.register_backend import TRACECompile

        options = CompileOptions(
            system_path="yaml/system.yaml",
            torch_patterns=[MMPattern, AddMMPatternSplit],
            scheduling_strategy="ConflictAwareScheduler",
            # Disable the built-in performance logging — we call it manually below
            performance_logging=False,
            render_pdfs=False,
        )

        compiler = TRACECompile(options)
        model = SimpleMLP()
        input_t = torch.randn(1, 15)

        lazy_module = compiler(model)
        lazy_module(input_t)  # compiles, executes, schedules, resets

        callable_graph = compiler.combined_graph
        assert callable_graph is not None

        # Schedule again so state is populated when we call the logger
        base_graph = callable_graph.graph.get_base_graph_by_reference()
        traceb.ConflictAwareScheduler(base_graph).schedule()

        # Call PerformanceLogger directly
        logger = traceb.PerformanceLogger(callable_graph.graph)
        logger.run(str(perf_path), False)

    finally:
        os.chdir(orig_cwd)

    # Structural validation
    assert perf_path.is_file(), "PerformanceLogger.run() did not create the output file"
    perf_data = load_performance_yaml(perf_path)
    components = extract_active_components(perf_data, normalize_keys=False)
    assert len(components) > 0, "Performance YAML contains no active_cycles components"
    # Each component must have an active_cycles list
    for name, info in components.items():
        assert "active_cycles" in info, f"Component {name!r} missing active_cycles"
