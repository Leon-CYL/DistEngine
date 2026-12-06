"""Benchmark eight vLLM replicas on the DistEngine capacity workload."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import modal

app = modal.App("distengine-vllm-benchmark")
cache = modal.Volume.from_name("distengine-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.21.0")
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "OMP_NUM_THREADS": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            # Startup profiles sampling kernels even for a greedy workload.
            # The FlashInfer sampler needs nvcc to compile on this image.
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
    )
)


def run_replica(directory):
    config = json.loads((directory / "config.json").read_text())
    requests = config["requests"]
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
        model=config["model"],
        revision=config["revision"],
        dtype="float32",
        tensor_parallel_size=1,
        max_model_len=2048,
        max_num_seqs=config["max_num_seqs"],
        enable_prefix_caching=False,
        generation_config="vllm",
        attention_config={"backend": "FLEX_ATTENTION"},
    )

    warmup = max(range(len(prompts)), key=lambda i: len(prompts[i]["prompt_token_ids"]))
    llm.generate([prompts[warmup]], [params[warmup]], use_tqdm=False)
    (directory / "ready").touch()
    if sys.stdin.readline() != "start\n":
        raise RuntimeError("Replica did not receive the benchmark start signal")
    start = perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    finished_at = perf_counter()

    token_counts = [len(result.outputs[0].token_ids) for result in outputs]
    expected = [request["max_new_tokens"] for request in requests]
    if token_counts != expected:
        raise RuntimeError("vLLM output lengths differ from the requested workload")

    (directory / "result.json").write_text(json.dumps({
        "requests": len(outputs),
        "output_tokens": sum(token_counts),
        "duration_s": finished_at - start,
        "finished_at": finished_at,
    }))


def check_replicas(processes):
    for index, process in enumerate(processes):
        code = process.poll()
        if code is not None and code != 0:
            raise RuntimeError(f"vLLM replica {index} exited with status {code}")


@app.function(
    image=image, gpu="A100-80GB:8", cpu=8, memory=65536, timeout=900, volumes={"/cache": cache}
)
def benchmark(model, revision, requests, max_num_seqs):
    gpu_ids = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(8)))).split(",")
    if len(gpu_ids) != 8 or len(set(gpu_ids)) != 8 or "" in gpu_ids:
        raise RuntimeError("Expected eight distinct visible GPUs")
    processes = []
    with TemporaryDirectory(prefix="distengine-vllm-") as temp:
        directories = [Path(temp) / str(i) for i in range(8)]
        try:
            for i, (gpu, directory) in enumerate(zip(gpu_ids, directories)):
                directory.mkdir()
                (directory / "config.json").write_text(json.dumps({
                    "model": model,
                    "revision": revision,
                    "requests": requests[i::8],
                    "max_num_seqs": max_num_seqs,
                }))
                processes.append(subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), str(directory)],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    stdin=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                ))

            while not all((directory / "ready").exists() for directory in directories):
                check_replicas(processes)
                if any(process.poll() is not None for process in processes):
                    raise RuntimeError("A vLLM replica exited before the timed pass")
                sleep(0.05)

            start = perf_counter()
            for process in processes:
                process.stdin.write("start\n")
                process.stdin.close()
            while any(process.poll() is None for process in processes):
                check_replicas(processes)
                sleep(0.05)
            check_replicas(processes)

            replicas = [
                json.loads((directory / "result.json").read_text()) for directory in directories
            ]
            elapsed = max(replica.pop("finished_at") for replica in replicas) - start
        finally:
            for process in processes:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                process.wait()

    completed = sum(replica["requests"] for replica in replicas)
    output_tokens = sum(replica["output_tokens"] for replica in replicas)
    cache.commit()
    return {
        "requests": completed,
        "output_tokens": output_tokens,
        "duration_s": elapsed,
        "output_tokens_per_s": output_tokens / elapsed,
        "requests_per_s": completed / elapsed,
        "replicas": replicas,
    }


@app.local_entrypoint()
def main(
    report: str = "",
    max_num_seqs: int = 64,
):
    """Replay a saved report or regenerate the recorded seed-0 workload."""
    if report:
        source = json.loads(Path(report).read_text())
        model, revision = source["model"], source["revision"]
        requests = source["workload"]["requests"]
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from models import MODEL_ID, REVISION
        from utils.capacity import random_backlog

        model, revision = MODEL_ID, REVISION
        requests = random_backlog(256, 1024, 1024, 0)["requests"]
    if max_num_seqs <= 0:
        raise ValueError("Maximum scheduled sequences must be positive")
    if len(requests) < 8:
        raise ValueError("The workload must contain at least one request per replica")
    if any(
        request["arrival_offset_s"] != 0.0 or request["eos_token_id"] != -1
        for request in requests
    ):
        raise ValueError("Use a capacity report with simultaneous arrivals and EOS disabled")
    result = benchmark.remote(model, revision, requests, max_num_seqs)
    for i, replica in enumerate(result["replicas"]):
        print(
            f"Replica {i}: {replica['requests']} requests, {replica['output_tokens']:,} tokens, "
            f"{replica['duration_s']:.3f}s"
        )
    print(
        f"Complete: {result['requests']} requests, {result['output_tokens']:,} tokens, "
        f"{result['duration_s']:.3f}s, {result['output_tokens_per_s']:.2f} tokens/s, "
        f"{result['requests_per_s']:.3f} requests/s"
    )


if __name__ == "__main__":
    run_replica(Path(sys.argv[1]))
