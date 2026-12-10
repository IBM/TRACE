# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tracesim.torch_compile_backend import CompileOptions, MappingPreference
from tracesim.ops.torch_fx_patterns import MMPattern, AddMMPatternSplit
from tracesim.utils.seed import seed_everything
from tracesim.utils.tag_inputs import TagInputs
from tests.utils.performance_comparator import compare_performance_data


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(15, 10)
        self.fc2 = nn.Linear(10, 5, bias=False)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = torch.div(x, 5)
        return x


@pytest.mark.fast
@pytest.mark.e2e
def test_mlp_baseline_compilation_and_scheduling(tmp_path):
    orig_cwd = os.getcwd()
    mlp_dir = Path(__file__).resolve().parents[2] / "examples" / "MLP"
    golden_yaml = (
        Path(__file__).resolve().parent / "golden_records" / "mlp_baseline_performance.yaml"
    )
    perf_output_path = tmp_path / "test_perf.yaml"

    try:
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (work_dir / "debug").mkdir(exist_ok=True)
        import shutil

        shutil.copytree(mlp_dir / "yaml", work_dir / "yaml")
        os.chdir(work_dir)
        seed_everything(0)
        torch.set_grad_enabled(False)
        model = TinyModel()
        model = TagInputs(model, [0])

        input_2 = torch.randn(2, 15)
        input_4 = torch.randn(4, 15)

        reference_output_2 = model(input_2)
        reference_output_4 = model(input_4)

        compile_options = CompileOptions(
            system_path="yaml/system.yaml",
            mapping_path="yaml/mapping.yaml",
            reuse_mapping=None,
            placement_path="yaml/placement.yaml",
            reuse_placement=None,
            routing_path="yaml/routing.yaml",
            reuse_routing=None,
            torch_patterns=[MMPattern, AddMMPatternSplit],
            performance_logging=True,
            performance_logging_path=str(perf_output_path),
            interactive=[],
            mapping_preference=MappingPreference.ANALOG,
            scheduling_strategy="ConflictAwareScheduler",
            render_pdfs=False,
        )

        compiled_model = torch.compile(
            model,
            backend="trace",
            options=compile_options,
        )

        torch._dynamo.mark_dynamic(
            input_2, 0, specialize_on=[lambda x, y=y: x == y for y in range(1000)]
        )

        output_2 = compiled_model(input_2)
        assert torch.isclose(
            output_2, reference_output_2, atol=1e-4
        ).all(), "Numerical output mismatch on input_2"

        output_4 = compiled_model(input_4)
        assert torch.isclose(
            output_4, reference_output_4, atol=1e-4
        ).all(), "Numerical output mismatch on input_4"

        # Third and fourth calls match compile_model.py exactly:
        compiled_model(input_2)
        compiled_model(input_4)

        assert perf_output_path.is_file(), "Performance YAML was not generated"

        if not golden_yaml.exists() or os.environ.get("UPDATE_GOLDEN"):
            import shutil

            shutil.copy(perf_output_path, golden_yaml)

        match, diffs = compare_performance_data(perf_output_path, golden_yaml, normalize_keys=True)
        assert match, "Scheduling/performance mismatch with golden record:\n" + "\n".join(
            diffs[:10]
        )
    finally:
        os.chdir(orig_cwd)
