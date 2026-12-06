import torch
from transformers import AutoModelForCausalLM, LlamaConfig

from models import MODEL_ID, REVISION
from models.llama import LlamaForCausalLM


def load_model(device: torch.device) -> LlamaForCausalLM:
    hf = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float32, attn_implementation="eager"
    )
    config = hf.config
    if not isinstance(config, LlamaConfig):
        raise TypeError("Expected a LlamaConfig for the TinyLlama checkpoint")
    model = LlamaForCausalLM(config).float()
    model.load_state_dict(hf.state_dict(), strict=True)
    del hf
    model = model.to(device).eval()
    model._checkpoint_identity = f"{MODEL_ID}@{REVISION}:float32"
    return model
