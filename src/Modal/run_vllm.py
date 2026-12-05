"""Run vLLM on the exact workload saved by DistEngine's capacity benchmark."""

import json
from pathlib import Path
from time import perf_counter

import modal

app = modal.App("distengine-vllm-benchmark")
cache = modal.Volume.from_name("distengine-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.21.0")
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            # Startup profiles sampling kernels even for a greedy workload.
            # The FlashInfer sampler needs nvcc to compile on this image.
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
    )
)


@app.function(
    image=image, gpu="A100-80GB:8", cpu=8, memory=65536, timeout=900, volumes={"/cache": cache}
)
def benchmark(model, revision, requests, max_num_seqs):
    from vllm import LLM, SamplingParams

    prompts = [{"prompt_token_ids": request["prompt_token_ids"]} for request in requests]
    params = [
        SamplingParams(
            temperature=0.0,
            ignore_eos=True,
            max_tokens=request["max_new_tokens"],
            detokenize=False,
        )
        for request in requests
    ]
    llm = LLM(
        model=model,
        revision=revision,
        dtype="float32",
        tensor_parallel_size=8,
        max_model_len=2048,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=False,
        generation_config="vllm",
        attention_config={"backend": "FLEX_ATTENTION"},
    )

    warmup = max(range(len(prompts)), key=lambda i: len(prompts[i]["prompt_token_ids"]))
    llm.generate([prompts[warmup]], [params[warmup]], use_tqdm=False)
    start = perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    elapsed = perf_counter() - start

    token_counts = [len(result.outputs[0].token_ids) for result in outputs]
    expected = [request["max_new_tokens"] for request in requests]
    if token_counts != expected:
        raise RuntimeError("vLLM output lengths differ from the requested workload")

    cache.commit()
    return {
        "requests": len(outputs),
        "output_tokens": sum(token_counts),
        "duration_s": elapsed,
        "output_tokens_per_s": sum(token_counts) / elapsed,
        "requests_per_s": len(outputs) / elapsed,
    }


@app.local_entrypoint()
def main(
    report: str = "results/v1.1-distengine/baseline.json",
    max_num_seqs: int = 64,
):
    """Read a DistEngine capacity report and print vLLM throughput."""
    source = json.loads(Path(report).read_text())
    requests = source["workload"]["requests"]
    if max_num_seqs <= 0:
        raise ValueError("Maximum scheduled sequences must be positive")
    if not requests or any(
        request["arrival_offset_s"] != 0.0 or request["eos_token_id"] != -1
        for request in requests
    ):
        raise ValueError("Use a capacity report with simultaneous arrivals and EOS disabled")
    result = benchmark.remote(source["model"], source["revision"], requests, max_num_seqs)
    print(
        f"Complete: {result['requests']} requests, {result['output_tokens']:,} tokens, "
        f"{result['duration_s']:.3f}s, {result['output_tokens_per_s']:.2f} tokens/s, "
        f"{result['requests_per_s']:.3f} requests/s"
    )
