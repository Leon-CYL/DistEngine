"""Generate a repeatable synthetic backlog for the capacity benchmark."""

from random import Random


def random_backlog(num_requests, max_input_len, max_output_len, seed):
    if num_requests <= 0:
        raise ValueError("Request count must be positive")
    if min(max_input_len, max_output_len) < 100:
        raise ValueError("Maximum input and output lengths must each be at least 100")
    if max_input_len + max_output_len > 2048:
        raise ValueError("Combined maximum lengths must fit TinyLlama's 2048-token context")

    rng = Random(seed)
    prompts = [
        [rng.randint(0, 10000) for _ in range(rng.randint(100, max_input_len))]
        for _ in range(num_requests)
    ]
    return {
        "schema_version": 1,
        "arrival_mode": "constant",
        "rate_rps": float(num_requests),
        "seed": seed,
        "requests": [
            {
                "request_id": f"capacity-{index:06d}",
                "arrival_offset_s": 0.0,
                "prompt_token_ids": prompt,
                "max_new_tokens": rng.randint(100, max_output_len),
                "eos_token_id": -1,
            }
            for index, prompt in enumerate(prompts)
        ],
    }
