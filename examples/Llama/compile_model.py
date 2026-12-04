# Copyright IBM Corp. All Rights Reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import os
from pathlib import Path

import copy
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import argparse

from tracesim.torch_compile_backend.compile_options import CompileOptions, Level
import tracesim.logging.logging as logging
from functools import partial
from llama_patterns import (
    FuseKQV,
    FuseGM,
    AttentionBlocks,
    PositionalEncodings,
    AttentionMask,
    DenseResidualRMS,
    ResidualAddStaging,
    IgnoreMulinRoPE,
    IgnoreLMHead,
)
from tracesim.ops.torch_fx_patterns import cleaning_patterns, common_patterns, RMSNorm
from tracesim.utils.tag_inputs import TagInputs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(network, prefill, num_layers, batch_size):
    os.chdir(Path(__file__).parent)
    os.makedirs("debug", exist_ok=True)
    os.system(f"rm -rf {os.getcwd()}/debug/*")
    torch.set_grad_enabled(False)
    torch.set_default_device("meta")
    logging.info("Retrieving model")
    tokenizer = AutoTokenizer.from_pretrained(f"meta-llama/Meta-Llama-3.1-{network}B")
    config = AutoConfig.from_pretrained(f"meta-llama/Meta-Llama-3.1-{network}B")
    logging.info("Model Retrieved")
    config.num_hidden_layers = num_layers
    compile_options = CompileOptions(
        # Generic options
        system_path="yaml/p2p_system.yaml",
        reuse_mapping=False,
        mapping_path=f"yaml/mapping_l{num_layers}.yaml",
        reuse_placement=False,
        level=Level.JOB,
        torch_pattern_matching=True,
        scheduling_strategy="SchedulingEdgesScheduler",
        reuse_layer_job_graph=False,
        render_pdfs=False,
        performance_logging=True,
        interactive=[],
        log_level=logging.INFO,
        performance_logging_path=f"_results/{network}B/b{batch_size}_t{prefill}_auto_performance_split.yaml",
        torch_patterns=[
            *cleaning_patterns,
            *common_patterns,
            RMSNorm,
            FuseKQV,
            FuseGM,
            DenseResidualRMS,
            *PositionalEncodings,
            AttentionMask,
            *AttentionBlocks,
            ResidualAddStaging,
            IgnoreMulinRoPE,
            partial(IgnoreLMHead, vocab_size=config.vocab_size),
        ],
    )
    model = AutoModelForCausalLM.from_config(config)
    torch.set_default_device(device)
    model = model.to_empty(device=device)
    model = TagInputs(
        model,
        kw_names={"input_ids"},
    )
    prompt = ["Hey, are you conscious? Can you talk to me?"] * batch_size
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs.input_ids = inputs.input_ids[:, 0:1].repeat(1, prefill)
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
    )
    torch._dynamo.mark_dynamic(new_model_inputs["input_ids"], 0)
    torch._dynamo.mark_dynamic(new_model_inputs["position_ids"], 0)
    for layer in new_output_logits.past_key_values.layers:
        torch._dynamo.mark_dynamic(layer.keys, 0)
        torch._dynamo.mark_dynamic(layer.values, 0)
    _ = compiled_model(**new_model_inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Call llama 8b with a specific layer count and batch size"
    )
    parser.add_argument(
        "-n",
        "--network",
        default=8,
        choices=[8, 70, 405],
        type=int,
        help="Network to run.",
    )
    parser.add_argument("-p", "--prefill", default=1, type=int, help="Number of tokens in prefill.")
    parser.add_argument("-l", "--layer_count", default=2, type=int, help="# layers in model.")
    parser.add_argument("-b", "--batch_size", default=1, type=int, help="Batch size.")
    args = parser.parse_args()
    main(args.network, args.prefill, args.layer_count, args.batch_size)
