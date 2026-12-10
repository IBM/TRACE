# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import tracesim.logging.logging as logging
from tracesim.torch_compile_backend import CompileOptions, MappingPreference
from tracesim.ops.torch_fx_patterns import MMPattern, AddMMPatternSplit
from tracesim.utils.seed import seed_everything
from tracesim.utils.tag_inputs import TagInputs


class TinyModel(torch.nn.Module):

    def __init__(self):
        super(TinyModel, self).__init__()
        self.fc1 = nn.Linear(15, 10)
        self.fc2 = nn.Linear(10, 5, bias=False)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = torch.div(x, 5)
        return x


def compile_model(**kwargs):
    os.chdir(Path(__file__).parent)
    os.system(f"rm -rf {os.getcwd()}/debug/*")
    os.makedirs("debug", exist_ok=True)

    seed_everything(0)
    model = TinyModel()
    model = TagInputs(model, [0])
    input_2 = torch.randn(2, 15)
    input_4 = torch.randn(4, 15)
    reference_output_2 = model(input_2)
    reference_output_4 = model(input_4)
    # This line eliminates the backward pass connections, and works on the forward-only graph.
    torch.set_grad_enabled(False)
    compile_options = CompileOptions(
        system_path="yaml/system.yaml",
        log_level=logging.INFO,
        torch_patterns=[MMPattern, AddMMPatternSplit],
        performance_logging=True,
        interactive=[],
        mapping_preference=MappingPreference.ANALOG,
        scheduling_strategy="ConflictAwareScheduler",
    )
    compiled_model = torch.compile(
        model,
        backend="trace",
        options=compile_options,
    )

    torch._dynamo.mark_dynamic(
        input_2, 0, specialize_on=[lambda x, y=y: x == y for y in range(1000)]
    )
    output = compiled_model(input_2)  # << Recompiles
    if torch.isclose(output, reference_output_2, atol=1e-4).all():
        logging.info("All values match :)")
    else:
        logging.error("All values do not match :(")
        return
    output = compiled_model(input_4)  # << Recompiles
    if torch.isclose(output, reference_output_4, atol=1e-4).all():
        logging.info("All values match :)")
    else:
        logging.error("All values do not match :(")
        return
    output = compiled_model(input_2)  # << Doesn't recompile
    output = compiled_model(input_4)  # << Doesn't recompile
    print("done")


if __name__ == "__main__":
    compile_model()
