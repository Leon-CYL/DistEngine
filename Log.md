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

## Version 1.1

- Standardized benchmark reporting for output tokens/s, requests/s, runtime, request completion, TTFT, TPOT, end-to-end latency, and per-GPU utilization and memory.
- Added a reproducible seeded random workload with independently sampled prompt and output lengths.
- Made eight A100-80GB GPUs the default capacity benchmark layout, with two prefill workers, six decode workers, and decode-pull KV handoff.

### Eight-GPU random workload benchmark

Both engines ran one timed pass on separate eight-A100-80GB allocations with
the same seed-0 TinyLlama workload. vLLM used eight independent single-GPU
replicas, each assigned a round-robin partition of 32 requests.

| Metric | DistEngine (2 prefill / 6 decode) | vLLM (8 single-GPU replicas) |
| --- | ---: | ---: |
| Completed requests | 256/256 | 256/256 |
| Input tokens | 142,827 | 142,827 |
| Output tokens | 133,966 | 133,966 |
| Runtime (s) | 100.091 | 67.365 |
| Output throughput (tokens/s) | 1,338.45 | 1,988.66 |
| Request throughput (requests/s) | 2.558 | 3.800 |
| Output tokens/s per allocated GPU | 167.31 | 248.58 |
| Decode KV padding | 38.3% | Unmeasured |

In these single passes, vLLM’s eight-replica setup delivered **48.6% higher output throughput** and **32.7% shorter runtime** than DistEngine.

#### vLLM per-replica results

| Replica | Completed requests | Output tokens | Runtime (s) |
| --- | ---: | ---: | ---: |
| 0 | 32 | 16,975 | 52.074 |
| 1 | 32 | 16,504 | 60.841 |
| 2 | 32 | 15,662 | 54.112 |
| 3 | 32 | 14,494 | 47.865 |
| 4 | 32 | 21,860 | 67.365 |
| 5 | 32 | 16,034 | 57.429 |
| 6 | 32 | 14,950 | 54.433 |
| 7 | 32 | 17,487 | 55.886 |

Aggregate runtime runs from the common start signal to the last replica finishing. [vLLM Modal run](https://modal.com/apps/leonlin0106/main/ap-V2LAaOaNK2mLE9oqJNpWVB)

#### Request latency

| Metric | p50 | p95 | p99 |
| --- | ---: | ---: | ---: |
| Time to first token | 24.386 s | 46.011 s | 49.201 s |
| Time per output token | 62.120 ms | 81.811 ms | 84.864 ms |
| End-to-end latency | 57.717 s | 89.681 s | 94.935 s |
| Prefill queue wait | 23.929 s | 45.565 s | 48.644 s |
| KV handoff | 16.884 ms | 23.926 ms | 51.286 ms |

The offline vLLM launcher measured aggregate timing. The latency and GPU metrics
in this section describe the DistEngine pass.

#### GPU utilization and memory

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
