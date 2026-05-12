"""
Load the model once, then run tests for multiple batch sizes and sequence lengths.
Recommended for comprehensive sweeps where model load cost dominates.
"""

import importlib
import os
import sys
import traceback
from types import SimpleNamespace

import numpy as np
import torch
from vllm import SamplingParams

from Utils.model import load_model
from Utils.parser import parse_arguments
from Utils.results import metrics, save_results


def instantiate_profiler(platform: str, total_gpus: int, active_gpus: int):
    platform_packages = {"cuda": "Nvidia", "rocm": "AMD", "xpu": "Intel"}
    package_name = platform_packages.get(platform.lower())
    if package_name is None:
        raise ValueError(
            f"Unknown platform {platform!r}; use one of {sorted(platform_packages)} or set LLM_INFER_PLATFORM."
        )
    profiler_module = importlib.import_module(f"{package_name}.profiler")
    return profiler_module.Profiler(gpus=total_gpus, active_gpus=active_gpus)


def main() -> None:
    args = parse_arguments()
    platform = os.environ.get("LLM_INFER_PLATFORM", "cuda")

    total_gpus = torch.cuda.device_count()
    active_gpus = args.pp * args.tp

    try:
        llm = load_model(
            args.model_name,
            batch_size=1,
            tp=args.tp,
            pp=args.pp,
            ep=args.ep,
        )
    except Exception as exc:
        print(f"An error occurred while loading model {args.model_name}:", file=sys.stderr)
        print(f"Error type: {type(exc).__name__}", file=sys.stderr)
        print(f"Error message: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    csv_args = SimpleNamespace(
        model_name=args.model_name,
        tensor_parallel=args.tp,
        pipeline_parallel=args.pp,
        expert_parallel=args.ep,
        data_parallel=1,
        data_type="bfloat16",
        batch_size=None,
    )

    print("Warmup")

    sampling_params = SamplingParams(
        n=1,
        temperature=1.0,
        top_p=1.0,
        ignore_eos=True,
        max_tokens=10,
    )
    dummy_prompt_token_ids = np.random.randint(10000, size=(1, 128))
    dummy_inputs = [{"prompt_token_ids": batch} for batch in dummy_prompt_token_ids.tolist()]

    llm.generate(dummy_inputs, sampling_params=sampling_params, use_tqdm=False)

    for batch_size in [1, 2, 4, 8, 16, 32, 64, 128]:
        for length in [128, 256, 512, 1024, 2048]:
            input_len = length
            out_len = length

            print("\n----------------Testing----------------\n")
            print(f"In length: {input_len}")
            print(f"Out length: {out_len}")
            print(f"Batch size: {batch_size}")

            sampling_params = SamplingParams(
                n=1,
                temperature=1.0,
                top_p=1.0,
                ignore_eos=True,
                max_tokens=out_len,
            )

            dummy_prompt_token_ids = np.random.randint(10000, size=(batch_size, input_len))
            dummy_inputs = [{"prompt_token_ids": batch} for batch in dummy_prompt_token_ids.tolist()]

            print("Measuring latency")
            power_profiler = instantiate_profiler(platform, total_gpus, active_gpus)

            power_profiler.start()

            results = llm.generate(dummy_inputs, sampling_params=sampling_params, use_tqdm=False)

            power_profiler.stop()

            _latency_data, aggregated_data = metrics(results, power_profiler, verbose=True)

            save_results(
                csv_args,
                aggregated_data,
                "Results/synthetic_inference_results.csv",
                batch_size=batch_size,
            )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
