# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for scheduler pybind11 bindings:
BareBonesScheduler, ConflictAwareScheduler, SchedulingEdgesScheduler.

Tests cover:
- Each scheduler produces a valid (non-empty, positive makespan) schedule on MLP.
  # TODO(H-TREE-DECOUPLE): needs H-tree scheduling edges (insert_scheduling_edges_htree is excluded from TRACE)
  Note: SchedulingEdgesScheduler requires H-tree-specific scheduling edges and
  will abort on a plain MLP graph — it is only tested for direct API surface here.
- Direct API: instantiation, schedule(), reset_scheduling_states() on a compiled graph.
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
from tests.utils.performance_comparator import get_schedule_summary, load_performance_yaml

MLP_YAML_DIR = Path(__file__).resolve().parents[2] / "examples" / "MLP" / "yaml"


# ---------------------------------------------------------------------------
# Shared model
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Fixture: work directory with MLP YAMLs
# ---------------------------------------------------------------------------


@pytest.fixture()
def mlp_work_dir(tmp_path):
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "debug").mkdir()
    shutil.copytree(MLP_YAML_DIR, work_dir / "yaml")
    orig_cwd = os.getcwd()
    os.chdir(work_dir)
    seed_everything(0)
    torch.set_grad_enabled(False)
    yield work_dir
    os.chdir(orig_cwd)


# ---------------------------------------------------------------------------
# Tests: schedule() produces valid output (via performance logging)
# ---------------------------------------------------------------------------


@pytest.mark.fast
@pytest.mark.parametrize(
    "scheduler_name",
    ["BareBonesScheduler", "ConflictAwareScheduler"],
)
def test_scheduler_produces_valid_schedule(scheduler_name, mlp_work_dir, tmp_path):
    """Each scheduler should produce a non-empty schedule with positive makespan."""
    perf_path = tmp_path / f"perf_{scheduler_name}.yaml"

    model = SimpleMLP()
    input_t = torch.randn(1, 15)

    options = CompileOptions(
        system_path="yaml/system.yaml",
        torch_patterns=[MMPattern, AddMMPatternSplit],
        scheduling_strategy=scheduler_name,
        performance_logging=True,
        performance_logging_path=str(perf_path),
        render_pdfs=False,
    )

    compiled = torch.compile(model, backend="trace", options=options)
    compiled(input_t)

    assert perf_path.is_file(), f"{scheduler_name} did not write performance YAML"
    perf_data = load_performance_yaml(perf_path)
    summary = get_schedule_summary(perf_data)
    assert summary["num_components"] > 0, f"{scheduler_name}: no scheduled components"
    assert summary["makespan_cycles"] > 0, f"{scheduler_name}: zero makespan"


# ---------------------------------------------------------------------------
# Tests: direct scheduler binding API (instantiation, schedule, reset)
# ---------------------------------------------------------------------------


def _compile_mlp_and_get_graph(work_dir, tmp_path):
    """Compile MLP to Level.JOB via TRACECompile and return the CallableLayerJobGraph."""
    from tracesim.torch_compile_backend.register_backend import TRACECompile

    options = CompileOptions(
        system_path="yaml/system.yaml",
        torch_patterns=[MMPattern, AddMMPatternSplit],
        scheduling_strategy="BareBonesScheduler",
        render_pdfs=False,
    )

    compiler = TRACECompile(options)
    model = SimpleMLP()
    input_t = torch.randn(1, 15)

    # TRACECompile(options)(model) returns a LazyCompiledModule; calling it triggers
    # compilation via process_model() which populates compiler.combined_graph.
    lazy_module = compiler(model)
    lazy_module(input_t)
    return compiler.combined_graph


@pytest.mark.fast
@pytest.mark.parametrize(
    "scheduler_cls_name",
    ["BareBonesScheduler", "ConflictAwareScheduler"],
)
def test_scheduler_direct_api(scheduler_cls_name, mlp_work_dir, tmp_path):
    """
    Instantiate each scheduler directly from the binding and drive schedule()
    and reset_scheduling_states() on a compiled MLP job graph.
    """
    callable_graph = _compile_mlp_and_get_graph(mlp_work_dir, tmp_path)
    assert callable_graph is not None

    base_graph = callable_graph.graph.get_base_graph_by_reference()
    scheduler_cls = getattr(traceb, scheduler_cls_name)
    scheduler = scheduler_cls(base_graph)

    latency = scheduler.schedule()
    assert latency >= 0, f"{scheduler_cls_name}.schedule() returned negative latency: {latency}"

    # reset should not raise
    scheduler.reset_scheduling_states()

    # re-schedule after reset must also succeed
    latency2 = scheduler.schedule()
    assert latency2 >= 0
    scheduler.reset_scheduling_states()


@pytest.mark.fast
def test_scheduling_edges_scheduler_instantiation(mlp_work_dir, tmp_path):
    """
    # TODO(H-TREE-DECOUPLE): needs H-tree scheduling edges (insert_scheduling_edges_htree is excluded from TRACE)
    SchedulingEdgesScheduler requires H-tree scheduling edges to produce a
    valid schedule, so we only verify instantiation and that reset_scheduling_states()
    runs without error on the MLP graph.
    """
    callable_graph = _compile_mlp_and_get_graph(mlp_work_dir, tmp_path)
    base_graph = callable_graph.graph.get_base_graph_by_reference()

    scheduler = traceb.SchedulingEdgesScheduler(base_graph)
    assert scheduler is not None
    scheduler.reset_scheduling_states()
