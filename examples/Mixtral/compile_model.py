# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import os
from pathlib import Path

import copy
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import argparse
from tracesim.utils.seed import seed_everything
from tracesim.torch_compile_backend.compile_options import CompileOptions, Level
import tracesim.logging.logging as logging
from functools import partial
from mixtral_patterns import (
    FuseKQV,
    AttentionBlocks,
    PositionalEncodings,
    AttentionMask,
    SplitHistcCumSum,
    GroupedMMPattern,
    IgnorePatterns,
    IgnoreLMHead,
    GroupedMMMul,
    RemoveSentinelMaskedFill,
    ResidualAddStaging,
)
from tracesim.ops.torch_fx_patterns import cleaning_patterns, common_patterns, RMSNorm
from tracesim.utils.tag_inputs import TagInputs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(network, prefill, num_layers, batch_size):
    os.chdir(Path(__file__).parent)
    os.makedirs("debug", exist_ok=True)
    os.system(f"rm -rf {os.getcwd()}/debug/*")
    seed_everything(0)
    torch.set_grad_enabled(False)
    torch.set_default_device(device)
    tokenizer = AutoTokenizer.from_pretrained("mistralai/Mixtral-8x7B-v0.1")
    config = AutoConfig.from_pretrained("mistralai/Mixtral-8x7B-v0.1")
    config.num_hidden_layers = num_layers
    config.num_experts_per_tok = 2
    config.num_local_experts = 4

    compile_options = CompileOptions(
        # Generic options
        system_path="yaml/p2p_system.yaml",
        reuse_mapping=False,
        mapping_path=f"yaml/mapping_l{num_layers}.yaml",
        post_exec_pipeline_path="yaml/post_execute_transformation_pipeline.yaml",
        reuse_placement=False,
        level=Level.JOB,
        torch_pattern_matching=True,
        scheduling_strategy="SchedulingEdgesScheduler",
        reuse_layer_job_graph=False,
        render_pdfs=False,
        performance_logging=True,
        interactive=[],
        log_level=logging.INFO,
        performance_logging_path=f"_results/8B/b{batch_size}_t{prefill}_e{config.num_local_experts}_s{config.num_experts_per_tok}.yaml",
        torch_patterns=[
            *cleaning_patterns,
            *common_patterns,
            RemoveSentinelMaskedFill,
            GroupedMMPattern,
            GroupedMMMul,
            RMSNorm,
            FuseKQV,
            *PositionalEncodings,
            AttentionMask,
            *AttentionBlocks,
            SplitHistcCumSum,
            ResidualAddStaging,
            *IgnorePatterns,
            partial(IgnoreLMHead, vocab_size=config.vocab_size),
        ],
    )
    model = AutoModelForCausalLM.from_config(config)
    model = TagInputs(
        model,
        kw_names={"input_ids"},
    )
    prompt = ["FFF FFF"] * batch_size
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs.input_ids = inputs.input_ids[:, 1 : 1 + prefill]
    seq_len = inputs.input_ids.shape[1]
    model_inputs = {}
    model_inputs["cache_position"] = torch.arange(0, seq_len)
    model_inputs["input_ids"] = inputs.input_ids
    model_inputs["position_ids"] = torch.arange(0, seq_len).repeat(batch_size, 1)
    model_inputs["attention_mask"] = None
    model_inputs["logits_to_keep"] = 1
    model_inputs["use_cache"] = True
    new_output_logits = model(**model_inputs)
    next_tokens = torch.argmax(new_output_logits.logits, dim=-1)
    new_model_inputs = copy.deepcopy(model_inputs)
    new_model_inputs["input_ids"] = next_tokens
    new_model_inputs["cache_position"] = torch.tensor(
        [model_inputs["cache_position"].flatten()[-1].item() + 1]
    )
    new_model_inputs["position_ids"] = torch.tensor(
        [[model_inputs["position_ids"].flatten()[-1].item() + 1]]
    ).repeat(batch_size, 1)
    new_model_inputs["attention_mask"] = None
    new_model_inputs["past_key_values"] = new_output_logits.past_key_values
    compiled_model = torch.compile(
        model,
        backend="trace",
        options=compile_options,
        fullgraph=True,
    )
    torch._dynamo.mark_dynamic(new_model_inputs["input_ids"], 0)
    torch._dynamo.mark_dynamic(new_model_inputs["position_ids"], 0)
    for layer in new_output_logits.past_key_values.layers:
        torch._dynamo.mark_dynamic(layer.keys, 0)
        torch._dynamo.mark_dynamic(layer.values, 0)
    compiled_model(**new_model_inputs)
    print("Run complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Call Mixtral 8x7B with a specific layer count and batch size"
    )
    parser.add_argument(
        "-n", "--network", default=8, choices=[8, 70, 405], type=int, help="Network to run."
    )
    parser.add_argument("-p", "--prefill", default=1, type=int, help="Number of tokens in prefill.")
    parser.add_argument("-l", "--layer_count", default=1, type=int, help="# layers in model.")
    parser.add_argument("-b", "--batch_size", default=1, type=int, help="Batch size.")
    args = parser.parse_args()
    main(args.network, args.prefill, args.layer_count, args.batch_size)
