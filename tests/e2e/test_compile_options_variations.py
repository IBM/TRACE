# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tracesim.torch_compile_backend import CompileOptions, Level, MappingPreference
from tracesim.ops.torch_fx_patterns import MMPattern, AddMMPatternSplit
from tracesim.utils.seed import seed_everything
from tests.utils.performance_comparator import get_schedule_summary, load_performance_yaml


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


@pytest.fixture(autouse=True)
def setup_teardown_env(tmp_path):
    orig_cwd = os.getcwd()
    test_work_dir = tmp_path / "work"
    test_work_dir.mkdir()
    (test_work_dir / "debug").mkdir(exist_ok=True)
    mlp_yaml = Path(__file__).resolve().parents[2] / "examples" / "MLP" / "yaml"
    import shutil

    shutil.copytree(mlp_yaml, test_work_dir / "yaml")
    os.chdir(test_work_dir)
    seed_everything(0)
    torch.set_grad_enabled(False)
    yield
    os.chdir(orig_cwd)


@pytest.mark.fast
@pytest.mark.parametrize("level", [Level.FX, Level.LAYER, Level.JOB])
def test_compile_levels(level):
    """Test that all three compilation levels (FX, LAYER, JOB) execute correctly."""
    model = SimpleMLP()
    input_t = torch.randn(1, 15)
    ref_out = model(input_t)

    options = CompileOptions(
        system_path="yaml/system.yaml",
        level=level,
        torch_patterns=[MMPattern, AddMMPatternSplit],
        render_pdfs=False,
    )

    compiled = torch.compile(model, backend="trace", options=options)
    out = compiled(input_t)
    assert torch.isclose(out, ref_out, atol=1e-4).all()


@pytest.mark.fast
@pytest.mark.parametrize(
    "scheduler_name",
    ["BareBonesScheduler", "ConflictAwareScheduler"],
)
def test_schedulers(scheduler_name, tmp_path):
    """Test different schedulers produce valid execution and non-empty schedules."""
    model = SimpleMLP()
    input_t = torch.randn(1, 15)
    ref_out = model(input_t)
    perf_path = tmp_path / f"perf_{scheduler_name}.yaml"

    options = CompileOptions(
        system_path="yaml/system.yaml",
        torch_patterns=[MMPattern, AddMMPatternSplit],
        scheduling_strategy=scheduler_name,
        performance_logging=True,
        performance_logging_path=str(perf_path),
        render_pdfs=False,
    )

    compiled = torch.compile(model, backend="trace", options=options)
    out = compiled(input_t)
    assert torch.isclose(out, ref_out, atol=1e-4).all()
    assert perf_path.is_file()

    perf_data = load_performance_yaml(perf_path)
    summary = get_schedule_summary(perf_data)
    assert summary["num_components"] > 0
    assert summary["makespan_cycles"] > 0


@pytest.mark.fast
@pytest.mark.parametrize(
    "pref",
    [MappingPreference.ANALOG, MappingPreference.DIGITAL],
)
def test_mapping_preference(pref):
    """Test compilation with ANALOG vs DIGITAL mapping preference."""
    model = SimpleMLP()
    input_t = torch.randn(1, 15)
    ref_out = model(input_t)

    options = CompileOptions(
        system_path="yaml/system.yaml",
        torch_patterns=[MMPattern, AddMMPatternSplit],
        mapping_preference=pref,
        scheduling_strategy="ConflictAwareScheduler",
        render_pdfs=False,
    )

    compiled = torch.compile(model, backend="trace", options=options)
    out = compiled(input_t)
    assert torch.isclose(out, ref_out, atol=1e-4).all()


@pytest.mark.fast
def test_verify_schedule_flag():
    """Test execution with verify_schedule=True."""
    model = SimpleMLP()
    input_t = torch.randn(1, 15)
    ref_out = model(input_t)

    options = CompileOptions(
        system_path="yaml/system.yaml",
        torch_patterns=[MMPattern, AddMMPatternSplit],
        scheduling_strategy="ConflictAwareScheduler",
        verify_schedule=True,
        render_pdfs=False,
    )

    compiled = torch.compile(model, backend="trace", options=options)
    out = compiled(input_t)
    assert torch.isclose(out, ref_out, atol=1e-4).all()


@pytest.mark.fast
def test_graph_and_mapping_reuse(tmp_path):
    """Test reusing layer job graph across multiple calls."""
    model = SimpleMLP()
    input_t = torch.randn(1, 15)
    ref_out = model(input_t)

    options = CompileOptions(
        system_path="yaml/system.yaml",
        torch_patterns=[MMPattern, AddMMPatternSplit],
        scheduling_strategy="ConflictAwareScheduler",
        reuse_layer_job_graph=True,
        render_pdfs=False,
    )

    compiled = torch.compile(model, backend="trace", options=options)
    out1 = compiled(input_t)
    out2 = compiled(input_t)
    assert torch.isclose(out1, ref_out, atol=1e-4).all()
    assert torch.isclose(out2, ref_out, atol=1e-4).all()
