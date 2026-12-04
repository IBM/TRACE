# TRACE: Trace-to-Runtime Analyzer for CIM Exploration

TRACE is a hardware-aware performance profiler for PyTorch models that bridges the gap between neural network definitions and custom hardware specifications. It provides detailed energy and latency metrics for inference runs on user-defined hardware architectures, from simple digital processors to complex analog-in-memory computing (AIMC) accelerators.

## Overview

TRACE transforms PyTorch models into hardware-executable job graphs through a series of progressive lowerings and transformations. The system integrates seamlessly with PyTorch's `torch.compile` infrastructure, enabling frictionless profiling of existing models.

### Key Features

- **Flexible Hardware Modeling**: Define custom hardware architectures via YAML configuration files
- **PyTorch Integration**: Works with standard PyTorch models through `torch.compile`
- **Multi-Stage Transformation Pipeline**: Progressive lowering from high-level operations to hardware-specific instructions
- **Multiple Scheduling Strategies**: From simple ASAP to constraint-based optimal scheduling
- **Detailed Performance Analysis**: Interactive visualization of latency, energy, and resource utilization
- **Hardware-Aware Optimization**: Automatic or user-defined transformation based on target hardware capabilities

## Quick Start

### Installation

1. **Prerequisites**: Install mamba (or conda), git, and GCC with C++20 support. The build needs network access: Boost 1.86.0 is downloaded by CPM at build time. VSCode is only needed for the debugging setup below.

2. **Clone and Build**:

```bash
git clone --recursive https://github.com/IBM/TRACE.git
cd TRACE

# Recommended: Use mamba environment
mamba env create --name trace_env python=3.13 cmake=3.27 gxx=13.3.0 ninja clang-format
mamba activate trace_env

# Optional but highly recommended: Install torch 2.15.0 according to your specific system
# See: https://pytorch.org/get-started/previous-versions/
# Example for CUDA 13.2:
python3 -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132

# Install dependencies and build
pip install -r requirements.txt
# Patches torch.fx.subgraph_rewriter (known upstream bug); requires torch to be installed
bash scripts/apply_patches.sh
pre-commit install

# Build with the isomorphisms/transformations in transformations/ (optional: add --verbose to debug the build output).
# CMake creates symlinks to these sources inside src/cpp/layer_job_graph/iso_trans/. The linked folder will be explored recursively
# (subdirectories such as transformations/isomorphisms/common/ are allowed). The symlinks are listed in .gitignore:
# add an entry there for every new source file in transformations/.
python3 -m pip install -e . --no-build-isolation --config-settings=override=cmake.options.EXTERNAL_ISO_TRANS_SOURCES=$PWD/transformations

```

3. **Verify Installation**:

```bash
python examples/MLP/compile_model.py
```

### Basic Usage

```python
import torch
from tracesim.torch_compile_backend.compile_options import CompileOptions
from tracesim.ops.torch_fx_patterns import MMPattern, AddMMPatternSplit

# Load your model
model = MyModel()
model.eval()

# Configure TRACE
options = CompileOptions(
    system_path="yaml/system.yaml",
    pipeline_path="yaml/transformation_pipeline.yaml",
    torch_patterns=[MMPattern, AddMMPatternSplit],
    torch_pattern_matching=True,
    scheduling_strategy="ConflictAwareScheduler",
    performance_logging=True,
    performance_logging_path="performance.yaml"
)

# Compile with TRACE backend
torch.set_grad_enabled(False)
compiled_model = torch.compile(model, backend="trace", options=options)

# Run inference (triggers compilation and profiling)
output = compiled_model(input_tensor)
```

## Architecture

TRACE operates through a multi-stage pipeline:

```txt
PyTorch Model
    ↓
[torch.compile captures FX graph]
    ↓
PyTorch Transformations (pattern matching, graph cleanup)
    ↓
[Lower to GHL/C++ job graph]
    ↓
GHL Transformations (mapping, lowering, placement)
    ↓
[Execution on inputs]
    ↓
[Scheduling with resource awareness]
    ↓
Performance Metrics (latency, energy, utilization)
```

### Core Components

1. **Hardware Specification**: YAML-based definition of processing units, operations, and interconnects
2. **Transformation Pipeline**: Progressive lowering from PyTorch ops to hardware-specific jobs
3. **Torch Compile Backend**: Integration with PyTorch's compilation infrastructure
4. **Execution Engine**: Runs job graph on actual inputs to produce outputs
5. **Scheduling System**: Assigns timing and resources while respecting dependencies and constraints
6. **Performance Profiling**: Exports detailed metrics for analysis and visualization

## Documentation

### Core Documentation

<!-- [TODO: Verify] The docs/ directory does not exist in the repository yet: the links below (and the "docs/" reference under Support) are dead until the guides are added. -->

- **[Hardware Specification](docs/guides/hardware_specification.md)**: Define custom hardware architectures via YAML
  - Implementations, ops, interconnects, and hierarchical nodes
  - System graph construction and validation
  - Examples and best practices

- **[Transformations](docs/guides/transformations.md)**: Progressive lowering pipeline
  - PyTorch transformations (pattern matching, graph passes)
  - GHL transformations (mapping, lowering, placement, transfers)
  - Transformation pipeline YAML configuration
  - Writing custom transformations

- **[Torch Compile Backend](docs/guides/torch_compile_backend.md)**: Integration with PyTorch
  - Compilation flow and caching
  - CompileOptions configuration
  - Interactive mode and debugging
  - Multi-tenant support (experimental)

- **[Scheduling](docs/guides/scheduling.md)**: Job scheduling strategies
  - BareBonesScheduler (fast, no resource checking)
  - ConflictAwareScheduler (resource-aware, production-ready)
  - SchedulingEdgesScheduler (advanced constraints)
  - ConstraintScheduler (optimal with memory constraints)

- **[Execution](docs/guides/execution.md)**: Job graph execution
  - Execution flow and boundaries
  - Post-execution transformation hooks
  - Debug artifacts

- **[Profiling](docs/guides/profiling.md)**: Performance analysis and visualization
  - PerformanceLogger API
  - Interactive GUI for timeline and energy analysis
  - CSV export and custom analysis scripts

## Workflow

### 1. Define Hardware

Create a YAML file describing your target hardware architecture:

```yaml
use_system_defaults: True

implementations:
  add:
    - aten::add
  vmm:
    - trace_ops::dense_layer

ops:
  alu_add:
    type: add
    width: 32
    base_latency: 5
    dynamic_energy: 0.5

  tile_vmm:
    type: vmm
    tags: [analog]
    width: 512
    base_latency: 100
    transformations:
      split_tall_mm:
        max_height: 512

interconnects:
  fabric_bus:
    type: bus
    dir: DUAL
    width: 64
    base_latency: 30

nodes:
  alu_unit:
    ops:
      - alu_add

  tile_unit:
    ops:
      - tile_vmm

  system:
    vertices:
      (0,0): alu_unit
      (1,0): tile_unit
```

See [Hardware Specification](docs/guides/hardware_specification.md) for details.

### 2. Configure Transformations

Define PyTorch-level transformations:

```python
import torch
from tracesim.ops.utils import BasePattern


class MMPattern(BasePattern):
    @staticmethod
    def pattern_to_match(x, y):
        p = torch.ops.aten.t.default(y)
        return torch.ops.aten.mm.default(x, p)

    @staticmethod
    def replacement(x, y):
        return torch.ops.trace_ops.dense_layer.default(x, y, None)
```

Define the GHL transformation pipeline in YAML:

```yaml
- map_jobs:
    import: .mapping_placement
    arguments:
      - layer_job_graph
      - options
    return: mapping_d

- apply_transformation:
    import: tracesim.trace_bindings
    arguments:
      - layer_job_graph
      - "lower_layers_to_jobs"
      - system: system
      - mappings: mapping_d

- place_jobs:
    import: .mapping_placement
    arguments:
      - layer_job_graph
      - options

- apply_transformation:
    import: tracesim.trace_bindings
    arguments:
      - layer_job_graph
      - "insert_transfer_jobs"
      - system: system
```

Select transformations in CompileOptions:

```python
from tracesim.torch_compile_backend.compile_options import CompileOptions
from tracesim.ops.torch_fx_patterns import (
    MMPattern,           # Convert mm(x, transpose(y)) to dense_layer(x, y)
    AddMMPatternSplit,   # Split addmm into separate operations
    LayerNorm,           # Replace layer norm with single op
    cleaning_patterns,   # Remove useless ops (reshape, clone, etc.)
    common_patterns      # Common pattern replacements
)


options = CompileOptions(
    system_path="yaml/system.yaml",
    pipeline_path="yaml/transformation_pipeline.yaml",
    torch_pattern_matching=True,
    torch_patterns=[
        *cleaning_patterns,  # Apply cleanup first
        *common_patterns,    # Then common replacements
        MMPattern,           # Custom patterns
        AddMMPatternSplit,
        LayerNorm,
    ]
)
```

See [Transformations](docs/guides/transformations.md) for details.

### 3. Compile and Profile

Use `torch.compile` with TRACE backend:

```python
options = CompileOptions(
    system_path="yaml/system.yaml",
    pipeline_path="yaml/transformation_pipeline.yaml",
    scheduling_strategy="ConflictAwareScheduler",
    performance_logging=True
)

compiled_model = torch.compile(model, backend="trace", options=options)
output = compiled_model(input_tensor)
```

### 4. Analyze Results

Visualize performance metrics:

```bash
python python_project/tracesim/performance_explorer/performance_explorer.py --data_yaml performance.yaml --output .
```

`--config_yaml` optionally takes a plot options YAML file (ordering, renaming and exclusion of the plotted elements); `--output` is the folder for the SVG and CSV files. This generates:

- Interactive GUI with timeline and energy plots
- SVG visualizations
- CSV summary with latency, energy, and power metrics

See [Profiling](docs/guides/profiling.md) for details.

## Key Concepts

### Virtual vs. Physical Jobs

- **Virtual Jobs**: Default node in GHL graph when converted from Python. Have 0 latency/energy.
- **Physical Jobs**: Hardware-specific operations after mapping and lowering (e.g., tiled MVM on analog crossbar)

The transformation pipeline converts virtual jobs to physical jobs through:

1. **Mapping**: Assign virtual ops to hardware op types
2. **Lowering**: Apply hardware-specific transformations (e.g., tiling)
3. **Placement**: Assign jobs to specific hardware nodes
4. **Transfer Insertion**: Add data movement between nodes

### Compilation Caching

Torch.compile caches compiled graphs per input shape. Compilation occurs once per unique shape, with subsequent calls reusing the cached graph.

### Interactive Mode

Pause compilation for manual intervention:

```python
options = CompileOptions(
    system_path="yaml/system.yaml",
    interactive=["mapping", "placement", "scheduling"]
)
```

TRACE will pause after generating mapping/placement files, allowing manual editing before continuing.

## Development


### Code Formatting

```bash
# Python
black python_project

# C++ (clang-format hook from .pre-commit-config.yaml; style in src/cpp/.clang-format)
pre-commit run clang-format --all-files
```

### Pre-commit Hooks

`pre-commit install` registers the hooks of `.pre-commit-config.yaml`: `ruff-check` (with `--fix`), `black`, `trailing-whitespace`, `clang-format` (excluding `external/`) and `pytest-fast`, which runs `mamba run -n trace_env pytest -m "fast"`. Run all of them with `pre-commit run --all-files`. See [tests/README.md](tests/README.md) for the test markers.

## Important Notes

- **Disable Gradients**: TRACE does not support backward passes. Always use `torch.set_grad_enabled(False)`

## Examples

Working examples are available in the `examples/` directory. The best supported models are:

- **MLP**: Simple multi-layer perceptron
- **Llama**: Llama 3.1 decoder with point-to-point (p2p) cluster interconnects

Each example includes:

- Model definition (for Llama: built from the Hugging Face configuration)
- System YAML configuration
- Transformation pipeline YAML
- Compilation script

### Llama Example

`examples/Llama/compile_model.py` compiles one decoding step of a Llama 3.1 model with the `trace` backend and schedules it on the system described in `yaml/p2p_system.yaml`.

**What it does** (from `compile_model.py`):

1. Loads the configuration and tokenizer of `meta-llama/Meta-Llama-3.1-<N>B` from the Hugging Face Hub and sets the number of decoder layers (`-l`). The model is instantiated on the `meta` device, so no weights are downloaded.
2. Runs the model once on `-p` prefill tokens (batch size `-b`) to obtain the KV cache, then compiles and schedules the following single-token step that uses this cache. The batch dimension of the inputs and of the KV cache is marked dynamic.
3. Applies the torch patterns of `llama_patterns.py` (for example `FuseKQV`, which fuses the Q, K and V projections into one dense layer, and `IgnoreMulinRoPE`/`IgnoreLMHead`, which exclude those operations from mapping) together with `RMSNorm`, `cleaning_patterns` and `common_patterns`, then runs the transformation pipeline and the `SchedulingEdgesScheduler`.

**Requirements**: the `meta-llama/Meta-Llama-3.1-8B` repository is gated. Accept the license on [Hugging Face](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B) and run `huggingface-cli login`, or pre-populate the Hugging Face cache (`HF_HOME`) with its configuration and tokenizer files and set `HF_HUB_OFFLINE=1`.

**Run** (the script changes into its own directory and clears `debug/` on start):

```bash
python examples/Llama/compile_model.py -n 8 -p 1 -l 2 -b 1
```

| Argument | Default | Meaning |
|---|---|---|
| `-n`, `--network` | `8` | Network size in billions of parameters (choices: 8, 70, 405). |
| `-p`, `--prefill` | `1` | Number of tokens in the prefill |
| `-l`, `--layer_count` | `2` | Number of decoder layers |
| `-b`, `--batch_size` | `1` | Batch size |

**Outputs** (relative to `examples/Llama/`):

- `_results/<N>B/b<batch>_t<prefill>_auto_performance_split.yaml`: performance log (analyze it as described in [Analyze Results](#4-analyze-results)).
- `debug/`: graph dumps (`.dot`) written by the pipeline steps (`generate_graphs`) and by the compiler (`executed.dot`, `scheduled.dot`), and `p2p.svg` (system edges, `plot_edges` in the system YAML).
- `yaml/mapping_l<layers>.yaml` and `yaml/placement.yaml`: mapping and placement generated by the `map_jobs` and `place_jobs` steps (both are listed in `.gitignore`).

**System** (`yaml/p2p_system.yaml`): 64 `mvm_cluster` nodes (ops `cluster_vmm`, `cluster_silu`, `cluster_mul`), each connected to the `io_landing_pad` node by a dedicated input (`p2p_in`) and output (`p2p_out`) interconnect; a `post_processor` node (`macro_add`), an `npu_element` node (`npu_attention`, `staging_npu`), DRAM `memory` nodes and a `clock`. The latency lambdas of `cluster_vmm`, `p2p_in` and `p2p_out` read the `L` and `residual` arguments that the pipeline attaches to jobs and transfers.

**Pipeline** (`yaml/transformation_pipeline.yaml`, in execution order):

| Step | What it does |
|---|---|
| `map_jobs` | Assigns each virtual node a hardware op of the system (writes `yaml/mapping_l<layers>.yaml`) |
| `lower_layers_to_jobs` | Lowers the virtual nodes to jobs using the mapping |
| `split_wide_mm_cluster` | Splits each `dense_layer` job mapped to `cluster_vmm` into cluster-sized slices (see below) |
| `place_jobs` | Assigns each job to a resource of the system (writes `yaml/placement.yaml`) |
| `insert_transfer_jobs` | Inserts transfer jobs for the data movement between jobs placed on different resources |
| `split_sym_dim` | Resolves the symbolic (batch) dimension by replicating the splittable part of the graph per batch element |
| `insert_attention_kv_dependencies` | Adds scheduling dependencies between the K/V transfers of the attention jobs (see below) |
| `insert_transfer_params` | Copies `mat2`, `L` and `residual` of each dense job to its input and output transfers (see below) |

`split_sym_dim` runs before `insert_transfer_params` and `TransferJob.clone()` keeps the input arguments of the transfer (covered by `tests/unit/test_transfer_job_clone.py`).

**Transformations added for this example** (`transformations/`; arguments are set in the pipeline YAML):

| Transformation | Arguments | Description |
|---|---|---|
| `split_wide_mm_cluster` (isomorphism, applied with `apply_isomorphism`) | `system` (required): system definition, used to count the `cluster_vmm` resources and to find the op of type `cat`; `split_bias_act` (required, bool): split the following `cluster_silu`/`cluster_mul` jobs together with the matrix multiplication; `num_clusters` (optional, int): overrides the count derived from `system`; `can_overlap` (optional, bool, handled by `apply_isomorphism`; the example sets `false`) | Splits the weight into slices, selects the leaf configuration `L` (1, 2 or 4) from the weight shape and the number of clusters, sets `L` on the slice jobs and joins the slice outputs with an `aten::cat` job mapped to the system op of type `cat`. Slices are not bound to clusters: `place_jobs` chooses the resource |
| `insert_attention_kv_dependencies` | none | For each attention job (`trace_ops::attention`, `trace_ops::attention_2`): relaxes the K edge to an unspecified dependency, adds an atomic edge from K to V and a `load` edge from the previous attention job to K. K and V are identified by the edge tags `arg5_1` and `arg11_1`; the previous attention job is the one with the next lower vertex ID. Throws if the tags are missing |
| `insert_transfer_params` | `input_interconnects` (required, non-empty list of names), `output_interconnects` (required, non-empty list of names) | Transfers on the listed interconnects (matched as substrings of the interconnect name) get the `mat2`, `L` and, if present, `residual` arguments of their dense job, which the interconnect latency lambdas use. Throws if no transfer matches a list |

**Expected results** (`-n 8 -l 2`, as checked by `tests/e2e/test_llama_regression.py`):

| Batch size | Prefill tokens | Makespan (cycles) |
|---|---|---|
| 1 | 1 | 27,582 |
| 1 | 16384 | 49,525 |
| 2 | 1 | 28,982 |

The batch size 2 value reflects each weight matrix being placed on its own set of clusters. See [tests/README.md](tests/README.md) for the regression test.

## License

TRACE is licensed under the [Apache License 2.0](./LICENSE). Per [CONTRIBUTING.md](CONTRIBUTING.md), every source file must include an Apache-2.0 license header, preferably in SPDX format (`SPDX-License-Identifier: Apache-2.0`).

### Third-party software

TRACE builds against the following third-party software, which is distributed under its own license:

| Component | License |
|---|---|
| [pybind11](https://github.com/pybind/pybind11) (`external/pybind11`) | BSD-3-Clause |
| [pybind11_log](https://github.com/tanghaibao/pybind11_log) (`external/pybind11_log`) | BSD-3-Clause |
| [spdlog](https://github.com/gabime/spdlog) (`external/spdlog`) | MIT |
| [magic_enum](https://github.com/Neargye/magic_enum) (`external/magic_enum`) | MIT |
| [cereal](https://github.com/USCiLab/cereal) (`external/cereal`) | BSD-3-Clause |
| [nlohmann/json](https://github.com/nlohmann/json) (`external/json`) | MIT |
| [yaml-cpp](https://github.com/jbeder/yaml-cpp) (`external/yaml-cpp`) | MIT |
| [graph-hook-library](https://github.com/IBM/graph-hook-library) (`external/graph-hook-library`) | MIT |
| [CPM.cmake](https://github.com/cpm-cmake/CPM.cmake) (`cmake/CPM.cmake`) | MIT |
| [Boost](https://www.boost.org/) 1.86.0 (downloaded by CPM at build time) | Boost Software License 1.0 |

See the `LICENSE` file of each submodule under `external/` for the full license text.

## Support

For questions or issues:

1. Check the detailed documentation in `docs/`
2. Review working examples in `examples/`
3. Ask [code maintainers](MAINTAINERS.md).