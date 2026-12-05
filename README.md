# DistEngine

![DistEngine cartoon banner](docs/assets/distengine-banner-cartoon.png)

DistEngine is a distributed inference engine for TinyLlama, inspired by [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin). It runs prefill and decode independently across GPU workers, with paged KV storage, continuous decode batching, and optional work stealing to balance prefill queues. Ray coordinates the workers, and Modal runs the GPU benchmark.

## Benchmark results

Both engines ran one timed pass on separate eight-A100-80GB Modal allocations using the same seed-0 TinyLlama workload. DistEngine used two prefill and six decode workers, a 64-request batch limit per decode worker, and 2,048 KV blocks per worker. vLLM used eight-way tensor parallelism and a scheduler-wide limit of 64 sequences.

| Metric | DistEngine (2 prefill / 6 decode) | vLLM (TP=8) |
| --- | ---: | ---: |
| Completed requests | 256/256 | 256/256 |
| Failed / unfinished requests | 0 / 0 | 0 / 0 |
| Input tokens | 142,827 | 142,827 |
| Output tokens | 133,966 | 133,966 |
| Runtime (s) | 100.091 | 173.798 |
| Output throughput (tokens/s) | 1,338.45 | 770.82 |
| Request throughput (requests/s) | 2.558 | 1.473 |
| Output tokens/s per allocated GPU | 167.31 | 96.35 |
| Decode KV padding | 38.3% | Unmeasured |
| Decode steps across workers | 11,024 | Unmeasured |
| Mean requests per decode step | 12.1 | Unmeasured |
| Mean decode step wall time | 46.46 ms | Unmeasured |
| Goodput under configured targets (requests/s) | 0.020 | Unmeasured |

DistEngine delivered **73.6% higher output throughput** and **42.4% shorter runtime** than the tested vLLM configuration.

### Request latency

| Metric | DistEngine p50 / p95 / p99 | vLLM p50 / p95 / p99 |
| --- | ---: | ---: |
| Time to first token (s) | 24.386 / 46.011 / 49.201 | Unmeasured |
| Time per output token (ms) | 62.120 / 81.811 / 84.864 | Unmeasured |
| End-to-end latency (s) | 57.717 / 89.681 / 94.935 | Unmeasured |
| Prefill queue wait (s) | 23.929 / 45.565 / 48.644 | Unmeasured |
| Submission delay (ms) | 137.931 / 158.676 / 160.934 | Unmeasured |
| KV handoff (ms) | 16.884 / 23.926 / 51.286 | N/A |

### GPU utilization and memory

The table shows sampled DistEngine GPU metrics. GPU utilization and memory were unmeasured for the vLLM run.

| Worker | GPU utilization, mean / peak | GPU memory, mean / peak (GiB) | Peak sampled KV occupancy | Worker busy time | Decode batch, mean / max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill GPU 0 | 23.3% / 66% | 9.26 / 9.31 | 8.5% | 45.2% | — |
| Prefill GPU 1 | 22.4% / 53% | 10.14 / 10.29 | 8.6% | 48.3% | — |
| Decode GPU 2 | 50.4% / 68% | 21.59 / 27.73 | 100.0% | 88.7% | 13.0 / 27 |
| Decode GPU 3 | 50.4% / 66% | 22.84 / 29.08 | 99.9% | 87.9% | 12.8 / 25 |
| Decode GPU 4 | 42.3% / 66% | 15.53 / 19.72 | 82.6% | 77.5% | 9.2 / 23 |
| Decode GPU 5 | 48.1% / 68% | 23.27 / 29.93 | 98.7% | 81.4% | 13.5 / 28 |
| Decode GPU 6 | 49.3% / 65% | 16.80 / 20.53 | 92.3% | 84.8% | 12.5 / 26 |
| Decode GPU 7 | 52.7% / 67% | 18.53 / 23.69 | 99.9% | 92.1% | 12.0 / 27 |

## Run the benchmarks

Install dependencies and authenticate with Modal:

```bash
uv sync --locked
uv tool install modal
modal setup
```

Run one DistEngine pass on eight A100-80GB GPUs and save the report. The default workload uses seed 0 and independently samples prompt and output lengths from 100 to 1,024 tokens.

```bash
modal run src/Modal/run_capacity.py --output results/v1.1-distengine
```

Replay that report's exact workload in one vLLM pass on eight A100-80GB GPUs:

```bash
modal run src/Modal/run_vllm.py --report results/v1.1-distengine/baseline.json
```

Use a fresh output directory for each DistEngine run.

## References

Research papers behind the project's design and related LLM serving techniques:

- [PagedAttention (vLLM): Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Sarathi-Serve: Taming Throughput-Latency Tradeoff in LLM Inference](https://arxiv.org/abs/2403.02310)
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)
