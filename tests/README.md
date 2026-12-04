# TRACE Test Suite

This directory contains unit tests, integration tests, and end-to-end regression tests for TRACE.

## Test Categorization & Markers

Tests are categorized using `pytest` markers configured in `pyproject.toml`:

- **`@pytest.mark.fast`**: Fast unit and regression tests meant to execute in under 5–10 seconds. These are run automatically on pre-commit.
- **`@pytest.mark.slow`**: Heavy transformer or multi-layer models intended for CI or manual validation.
- **`@pytest.mark.e2e`**: End-to-end tests exercising `torch.compile` lowering through scheduling and performance logging.

## Directory Structure

```
tests/
├── test_performance_comparator.py   # Unit tests for the Python performance comparison utilities
├── utils/
│   └── performance_comparator.py    # Shared performance extraction and diffing utilities
├── unit/                            # Direct pybind11 binding unit tests (see below)
│   ├── test_aten_op_kernel.py
│   ├── test_serialization.py
│   ├── test_graph_construction.py
│   ├── test_system_bindings.py
│   ├── test_scheduler_bindings.py
│   ├── test_performance_logger.py
│   ├── test_insert_attention_kv_dependencies.py
│   ├── test_insert_transfer_params.py
│   └── test_transfer_job_clone.py
└── e2e/                             # End-to-end compilation and scheduling regression tests
    ├── test_mlp_scheduling.py
    ├── test_llama_regression.py
    ├── test_compile_options_variations.py
    └── golden_records/
```

## Unit Tests (`tests/unit/`)

These tests target pybind11-exposed C++ functionality directly, without going through the full
`torch.compile` compilation pipeline.

| File | Scope | Marker |
|---|---|---|
| `test_aten_op_kernel.py` | `execute_aten_op` and custom `trace_ops` operations | `fast` |
| `test_serialization.py` | `LayerJobGraph` construction, execution, and JSON round-trip | `fast` |
| `test_graph_construction.py` | `SymDim`, `argument`, `VirtualNode`, `GlobalIOLayer`, `Dependency`, `LayerJobGraph` topology, enums | `fast` |
| `test_system_bindings.py` | `Coordinate2D`, `Op`, `InterconnectEdge`, `StatefulResourceNode`, system YAML load, enums | `fast` |
| `test_scheduler_bindings.py` | `BareBonesScheduler`, `ConflictAwareScheduler`, `SchedulingEdgesScheduler` (API + schedule validity) | `fast` |
| `test_performance_logger.py` | `PerformanceLogger.run()` output YAML structure | `slow` |
| `test_insert_attention_kv_dependencies.py` | `insert_attention_kv_dependencies` transformation (error on missing K/V edges, edges added on a valid graph) | `fast` |
| `test_insert_transfer_params.py` | `insert_transfer_params` transformation (`mat2`/`L`/`residual` copied to transfers, error cases, re-run) | `fast` |
| `test_transfer_job_clone.py` | `TransferJob.clone()` keeps the input arguments of the transfer | `fast` |

### Running Unit Tests

```bash
# All fast unit tests
mamba run -n trace_env pytest tests/unit/ -m "fast" -v

# All unit tests including slow
mamba run -n trace_env pytest tests/unit/ -v

# A single unit test file
mamba run -n trace_env pytest tests/unit/test_graph_construction.py -v
```

## Running Tests

### Fast Tests (Pre-Commit / Local Iteration)

```bash
mamba run -n trace_env pytest -m "fast"
```

### Full Test Suite (including slow tests)

```bash
mamba run -n trace_env pytest
```

### Running Specific E2E Test Files

```bash
mamba run -n trace_env pytest tests/e2e/test_mlp_scheduling.py
mamba run -n trace_env pytest tests/e2e/test_compile_options_variations.py
mamba run -n trace_env pytest -m "slow and e2e" tests/e2e/test_llama_regression.py
```

### Llama Regression Test

`tests/e2e/test_llama_regression.py` runs `examples/Llama/compile_model.py` (Llama 3.1 8B, two
layers) for three batch size / prefill configurations and compares each result with a golden
record. The Hugging Face repository `meta-llama/Meta-Llama-3.1-8B` is gated: the test needs its
configuration and tokenizer (no weights) in the local Hugging Face cache, and is skipped otherwise.
See the module docstring for how to make them available.

The test also checks the makespan of each configuration:

| Batch size | Prefill tokens | Golden record | Expected makespan (cycles) |
|---|---|---|---|
| 1 | 1 | `llama_8b_b1_t1_performance.yaml` | 27,582 |
| 1 | 16384 | `llama_8b_b1_t16384_performance.yaml` | 49,525 |
| 2 | 1 | `llama_8b_b2_t1_performance.yaml` | 28,982 |

Update the expected makespans in the test together with the golden records after an intentional
scheduling change.

## Golden Performance Records & Regression Detection

End-to-end tests compare generated performance YAMLs against golden reference files in `tests/e2e/golden_records/`.

The comparator checks:
- Active cycle intervals per hardware resource/interconnect
- Total dynamic and static energy
- Component counts and execution order

### Updating Golden Records

When code changes intentionally optimize or modify scheduling outputs:

```bash
UPDATE_GOLDEN=1 mamba run -n trace_env pytest tests/e2e/test_mlp_scheduling.py
UPDATE_GOLDEN=1 mamba run -n trace_env pytest tests/e2e/test_llama_regression.py
```
