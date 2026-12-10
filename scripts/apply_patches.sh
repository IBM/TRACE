#!/bin/bash

# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Applies patches for known upstream bugs in dependencies.
# Run this once after pip install: bash scripts/apply_patches.sh

set -e

TORCH_FX="$(python -c "import torch; print(torch.__file__.rsplit('/', 1)[0])")/fx/subgraph_rewriter.py"

echo "Patching: $TORCH_FX"

# Check if already patched
if grep -q "not n in match.nodes_map.values()" "$TORCH_FX"; then
    echo "Already patched, skipping."
    exit 0
fi

patch "$TORCH_FX" patches/torch_subgraph_rewriter.patch
echo "Patch applied successfully."
