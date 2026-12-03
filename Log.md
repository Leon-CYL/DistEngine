# Log

## Version 1.0

- Custom PyTorch TinyLlama inference with a pinned pretrained checkpoint and greedy generation.
- Separate prefill and decode workers managed by Ray, with NCCL KV-cache handoff, capacity-aware admission, and backpressure.
- Continuous decode batching with paged KV storage and vectorized cache updates, plus optional prefill work stealing.
- Reproducible workloads, token-level correctness checks, latency and throughput reports, and single-GPU decode profiling.

### Performance

Reported averages over three passes per configuration on four A100-80GB GPUs (two prefill and two decode). Each pass ran 256 simultaneous requests with 64 output tokens per request and a decode batch limit of 64 per worker.

| Metric | Work stealing off | Work stealing on | Change |
| --- | ---: | ---: | ---: |
| Average output throughput | 744.96 tokens/s | 905.48 tokens/s | +21.5% |
| Average request throughput | 11.64 requests/s | 14.15 requests/s | +21.6% |
| Average runtime | 21.994 s | 18.095 s | −17.7% |

## Random workload benchmark

Single pass per policy on four A100-80GB GPUs (two prefill and two decode).
Seed 0 generated 256 simultaneous requests with independently sampled prompt
and output lengths of 100–1,024 tokens, EOS disabled, and a decode batch limit
of 64 per worker.

All three runs replayed the same workload on separate four-GPU Modal allocations.
DistEngine used two prefill and two decode GPUs. vLLM used four-way tensor
parallelism with a scheduler-wide limit of 64 active sequences.

| Metric | DistEngine, stealing on | DistEngine, stealing off | vLLM |
| --- | ---: | ---: | ---: |
| Completed requests | 256/256 | 256/256 | 256/256 |
| Input tokens | 142,827 | 142,827 | 142,827 |
| Output tokens | 133,966 | 133,966 | 133,966 |
| Runtime (s) | 287.727 | 233.014 | 184.352 |
| Output throughput (tokens/s) | 465.60 | 574.93 | 726.69 |
| Request throughput (requests/s) | 0.890 | 1.099 | 1.389 |
| TTFT p50 / p95 / p99 (s) | 86.555 / 202.692 / 211.815 | 68.398 / 164.463 / 173.624 | Unmeasured |
| TPOT p50 / p95 / p99 (ms) | 106.407 / 148.749 / 194.014 | 88.700 / 126.566 / 147.965 | Unmeasured |
| End-to-end latency p50 / p95 / p99 (s) | 143.310 / 256.947 / 273.482 | 115.638 / 211.082 / 219.859 | Unmeasured |
| Prefill queue wait p50 / p95 / p99 (s) | 86.270 / 202.177 / 211.346 | 67.858 / 164.133 / 173.300 | Unmeasured |
| KV handoff p50 / p95 / p99 (ms) | 22.362 / 32.183 / 42.390 | 15.796 / 22.266 / 24.681 | N/A |
| Prefill requests stolen | 1 | 0 | N/A |
| Actual decode batch size (mean / max) | 20.0 / 30 | 20.4 / 31 | Unmeasured |

### GPU utilization and memory

Values are per GPU. Utilization and memory are sampled during the timed run.
Each GPU reported 80 GiB of total memory. vLLM GPU utilization and memory were
unmeasured.

| Run | Worker | Mean GPU utilization | Mean memory used (GiB) | Peak sampled memory (GiB) | Peak sampled KV occupancy |
| --- | --- | ---: | ---: | ---: | ---: |
| Stealing on | Prefill GPU 1 | 8.5% | 7.25 | 7.25 | 10.4% |
| Stealing on | Prefill GPU 0 | 10.3% | 9.06 | 9.18 | 11.3% |
| Stealing on | Decode GPU 2 | 43.5% | 43.66 | 58.43 | 100.0% |
| Stealing on | Decode GPU 3 | 45.4% | 38.50 | 42.88 | 100.0% |
| Stealing off | Prefill GPU 0 | 10.9% | 7.67 | 7.67 | 11.1% |
| Stealing off | Prefill GPU 1 | 10.2% | 8.67 | 8.77 | 11.3% |
| Stealing off | Decode GPU 2 | 53.3% | 39.82 | 44.79 | 100.0% |
| Stealing off | Decode GPU 3 | 55.3% | 42.19 | 53.02 | 100.0% |

### End-to-end latency by output length

| Output tokens | Completed per run | Stealing on p50 / p95 / p99 (s) | Stealing off p50 / p95 / p99 (s) | vLLM |
| --- | ---: | ---: | ---: | ---: |
| 100–255 | 56 | 120.890 / 214.784 / 233.951 | 96.080 / 177.626 / 193.348 | Unmeasured |
| 256–511 | 79 | 127.810 / 249.589 / 255.343 | 100.635 / 203.577 / 207.781 | Unmeasured |
| 512–767 | 60 | 150.356 / 256.305 / 263.341 | 119.972 / 210.911 / 213.480 | Unmeasured |
| 768–1024 | 61 | 178.357 / 271.667 / 285.070 | 147.607 / 218.050 / 229.935 | Unmeasured |

vLLM delivered 26.4% higher output throughput than DistEngine with stealing off
in these single runs. The offline vLLM launcher measured aggregate timing.

[Work-stealing Modal run](https://modal.com/apps/leonlin0106/main/ap-SLtX7hkDjUVyoskM4u70uQ) · [No-stealing Modal run](https://modal.com/apps/leonlin0106/main/ap-YYulBxWa6XRsQmlzeOw8o4) · [vLLM Modal run](https://modal.com/apps/leonlin0106/main/ap-f0ibwKXV7h0bnLOElODbEL)
