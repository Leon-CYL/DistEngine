"""Benchmark a seeded random backlog on A100s."""

from pathlib import Path

import modal

app = modal.App("distengine-benchmark")
cache = modal.Volume.from_name("distengine-hf-cache", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11")
if modal.is_local():
    root = Path(__file__).resolve().parents[2]
    image = (
        image.uv_sync(str(root))
        .run_commands(
            "/.uv/uv pip install --python /.uv/.venv/bin/python 'cupy-cuda13x[ctk]==14.2.0'"
        )
        .env(
            {
                "PYTHONPATH": "/app/src",
                "HF_HOME": "/cache/huggingface",
                "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
            }
        )
        .add_local_dir(root / "src", "/app/src", ignore=["**/__pycache__/**", "**/*.pyc"])
    )


@app.function(
    image=image, gpu="A100-80GB:8", cpu=8, memory=65536, timeout=2100, volumes={"/cache": cache}
)
def benchmark(payload, provenance, stealing, repeats):
    from utils.benchmark import run_benchmark

    report = run_benchmark(
        payload,
        repeats=repeats,
        interval_s=0.5,
        provenance=provenance,
        prefill_workers=2,
        decode_workers=6,
        decode_batch_size=64,
        num_blocks=2048,
        block_size=16,
        max_held_requests=4,
        warmup_requests=1,
        gpu_family="A100",
        min_gpu_memory_gib=75,
        stealing_enabled=stealing,
        check_reference=False,
        max_run_s=600,
    )
    cache.commit()
    return report


@app.local_entrypoint()
def main(
    num_requests: int = 256,
    max_input_len: int = 1024,
    max_output_len: int = 1024,
    seed: int = 0,
    stealing: bool = False,
    repeats: int = 1,
    output: str = "",
):
    """Warm up and measure a backlog of variable-length requests per pass."""
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "src"))
    from utils.benchmark_io import save_report, source_identity
    from utils.capacity import random_backlog

    if repeats <= 0:
        raise ValueError("Repeats must be positive")
    if output and Path(output).exists():
        raise ValueError("Choose a new output directory")
    payload = random_backlog(num_requests, max_input_len, max_output_len, seed)
    report = benchmark.remote(payload, source_identity(root), stealing, repeats)
    if output:
        save_report(report, output)

    run = report["runs"][0]
    print(f"Decode batch limit: {run['decode_batch_size']} requests per worker")
    for index, run in enumerate(report["runs"], start=1):
        metrics = run["request_metrics"]
        status = "Complete" if run["complete"] else "Partial"
        print(
            f"Pass {index}/{repeats} {status.lower()}: {len(run['outputs'])}/{num_requests} requests, "
            f"{metrics['observed_output_tokens']} tokens, {metrics['duration_s']:.2f}s, "
            f"{metrics['observed_output_tokens_per_s']:.2f} tokens/s"
        )
        e2e = metrics["latencies"]["e2e_s"]
        if e2e["count"]:
            print(
                f"End-to-end latency ({e2e['count']} completed requests): "
                f"p50 {e2e['p50']:.3f}s, p95 {e2e['p95']:.3f}s, p99 {e2e['p99']:.3f}s"
            )
        else:
            print("End-to-end latency unavailable (0 completed requests)")
        padding = run["decode_padding_fraction"]
        if padding is not None:
            print(f"Decode KV padding: {padding:.1%}")
    if not report["complete"]:
        raise RuntimeError("Capacity benchmark reached its time limit before draining")
