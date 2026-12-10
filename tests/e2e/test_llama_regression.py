# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end scheduling regression tests for the Llama example.

Each test runs ``examples/Llama/compile_model.py`` (Llama 3.1 8B truncated to two decoder layers,
``-n 8``) for one batch size / prefill length and compares the resulting performance YAML against
a golden record in ``tests/e2e/golden_records/``.

The example is executed in a subprocess whose working directory is a temporary copy of
``examples/Llama``: the script resolves ``yaml/`` and ``debug/`` relative to its own location and
wipes ``debug/`` on start, so running it from the source tree would modify the repository.

Model configuration requirement
-------------------------------
The example builds the model from the Hugging Face configuration and tokenizer of
``meta-llama/Meta-Llama-3.1-8B``. No weights are downloaded (the model is instantiated on the
``meta`` device), but the repository is gated. The tests are skipped when the configuration
cannot be resolved. To run them, do one of the following:

* Accept the Llama 3.1 license on https://huggingface.co/meta-llama/Meta-Llama-3.1-8B, run
  ``huggingface-cli login`` and run the tests once with network access to populate the cache.
* Pre-populate the Hugging Face cache (``HF_HOME``) with the configuration and tokenizer files of
  that repository and set ``HF_HUB_OFFLINE=1``.

Updating golden records
-----------------------
After an intentional scheduling change, regenerate the records with
``UPDATE_GOLDEN=1 pytest tests/e2e/test_llama_regression.py`` and review the diff. The expected
makespans in ``CONFIGS`` below must be updated together with the records.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.utils.performance_comparator import (
    compare_performance_data,
    get_schedule_summary,
    load_performance_yaml,
)

LLAMA_REPO_ID = "meta-llama/Meta-Llama-3.1-8B"
NUM_LAYERS = 2
RUN_TIMEOUT_SECONDS = 1800

LLAMA_DIR = Path(__file__).resolve().parents[2] / "examples" / "Llama"
GOLDEN_DIR = Path(__file__).resolve().parent / "golden_records"

# (batch size, prefill length, expected makespan in cycles)
CONFIGS = [
    pytest.param(1, 1, 27582, id="b1_t1"),
    # A long prefill exercises the attention K/V dependency edges and the long-context path.
    pytest.param(1, 16384, 49525, id="b1_t16384"),
    # Batch 2 exercises the symbolic batch dimension split (split_sym_dim).
    pytest.param(2, 1, 28982, id="b2_t1"),
]


@pytest.fixture(scope="module")
def llama_hf_files():
    """Skip the module unless the Llama configuration and tokenizer are available locally."""
    from transformers import AutoConfig, AutoTokenizer

    try:
        AutoConfig.from_pretrained(LLAMA_REPO_ID)
        AutoTokenizer.from_pretrained(LLAMA_REPO_ID)
    except OSError as exc:
        pytest.skip(
            f"Cannot load the Hugging Face config/tokenizer of {LLAMA_REPO_ID} (gated repository: "
            "run 'huggingface-cli login' after accepting the license, or pre-populate the "
            f"Hugging Face cache and set HF_HUB_OFFLINE=1): {str(exc).splitlines()[0]}"
        )


def _copy_example(work_dir: Path) -> None:
    """Copy the example's scripts and input YAMLs into ``work_dir`` with an empty ``debug/``."""
    work_dir.mkdir()
    for script in ("compile_model.py", "llama_patterns.py"):
        shutil.copy(LLAMA_DIR / script, work_dir / script)
    # Skip the mapping/placement files that earlier runs of the example write into yaml/.
    shutil.copytree(
        LLAMA_DIR / "yaml",
        work_dir / "yaml",
        ignore=shutil.ignore_patterns("mapping*.yaml", "placement*.yaml"),
    )
    (work_dir / "debug").mkdir()


@pytest.mark.slow
@pytest.mark.e2e
@pytest.mark.parametrize("batch_size, prefill, expected_makespan", CONFIGS)
def test_llama_8b_scheduling_regression(
    llama_hf_files, tmp_path, batch_size, prefill, expected_makespan
):
    work_dir = tmp_path / "llama"
    _copy_example(work_dir)
    golden_yaml = GOLDEN_DIR / f"llama_8b_b{batch_size}_t{prefill}_performance.yaml"

    result = subprocess.run(
        [
            sys.executable,
            "compile_model.py",
            "-n",
            "8",
            "-p",
            str(prefill),
            "-l",
            str(NUM_LAYERS),
            "-b",
            str(batch_size),
        ],
        cwd=work_dir,
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_SECONDS,
    )
    assert (
        result.returncode == 0
    ), f"compile_model.py failed with exit code {result.returncode}:\n" + "\n".join(
        (result.stdout + result.stderr).splitlines()[-30:]
    )

    perf_output_path = (
        work_dir / "_results" / "8B" / f"b{batch_size}_t{prefill}_auto_performance_split.yaml"
    )
    assert perf_output_path.is_file(), "Performance YAML was not generated"

    summary = get_schedule_summary(load_performance_yaml(perf_output_path))
    assert summary["num_components"] > 0
    assert summary["total_active_intervals"] > 0
    assert summary["makespan_cycles"] == expected_makespan

    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN_DIR.mkdir(exist_ok=True)
        shutil.copy(perf_output_path, golden_yaml)
    assert (
        golden_yaml.is_file()
    ), f"Golden record {golden_yaml.name} not found; generate it with UPDATE_GOLDEN=1"

    match, diffs = compare_performance_data(perf_output_path, golden_yaml, normalize_keys=True)
    assert match, "Scheduling/performance mismatch with golden record:\n" + "\n".join(diffs[:10])
