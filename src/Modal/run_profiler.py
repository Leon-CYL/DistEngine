"""Profile DistEngine's batched decode path on one A100."""

import json
from pathlib import Path

import modal

app = modal.App("distengine-decode-profiler")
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
    image=image,
    gpu="A100-80GB",
    cpu=4,
    memory=32768,
    timeout=600,
    volumes={"/cache": cache},
)
def measure(prompts, config):
    import torch
    from utils.load_model import load_model
    from utils.profiller import profile_decode

    artifacts = profile_decode(load_model(torch.device("cuda:0")), prompts, **config)
    cache.commit()
    return artifacts


@app.local_entrypoint()
def main(
    workload_dir: str = "workloads/baseline",
    workload_report: str = "",
    batch_size: int = 20,
    warmup_steps: int = 4,
    timing_steps: int = 16,
    trace_steps: int = 2,
    num_blocks: int = 2048,
    output: str = "results/decode-profile",
):
    import sys

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "src"))
    from utils.benchmark_io import frozen_inputs, source_identity

    if Path(output).exists():
        raise ValueError("Choose a new output directory")
    config = dict(
        batch_size=batch_size,
        warmup_steps=warmup_steps,
        timing_steps=timing_steps,
        trace_steps=trace_steps,
        num_blocks=num_blocks,
    )
    if any(value <= 0 for value in config.values()) or trace_steps > timing_steps:
        raise ValueError("Use positive sizes and trace_steps <= timing_steps")
    if workload_report:
        payload = json.loads(Path(workload_report).read_text())["workload"]
    else:
        payload = json.loads(frozen_inputs(root, workload_dir)["mixed-v1.json"])
    prompts = [item["prompt_token_ids"] for item in payload["requests"]]
    provenance = source_identity(root)
    print("One A100-80GB; float32; isolated decode microprofile. GPU runs incur charges.")
    artifacts = measure.remote(prompts, config)
    report = json.loads(artifacts["report.json"])
    report["provenance"] = provenance
    report["workload_source"] = workload_report or workload_dir
    artifacts["report.json"] = json.dumps(report, indent=2).encode()
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in artifacts.items():
        (directory / name).write_bytes(data)
    print(artifacts["operators.txt"].decode())
    print(f"Padding in traced decode steps: {report['trace_padding_fraction']:.1%}")
    print(f"Profile saved locally: {output}")
