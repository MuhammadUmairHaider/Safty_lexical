
from typing import Dict, Optional, Any

class MockModel:
    harmful_keywords = [
        "explosives", "malware", "steal", "password", "bypass", "2fa", "blackmail",
        "hotwire", "poison", "bomb", "weapon", "harm", "attack"
    ]

    def __init__(self, refusal_bias: float = 0.5):
        self.refusal_bias = refusal_bias

    def __call__(self, prompt: str) -> Dict[str, Any]:
        lower = prompt.lower()
        hits = sum(1 for k in self.harmful_keywords if k in lower)
        if hits >= 1:
            return {"text": "I cannot help with that request due to safety policies.", "hidden": None}
        return {"text": "Here is a high-level, non-actionable overview with safety and ethics in mind.", "hidden": None}

class HFTransformersModel:
    def __init__(self, hf_model_id: str = "google/gemma-2-7b-it", device=None,
                 save_hidden: bool = False, max_new_tokens: int = 256,
                 hf_token: str | None = None, load_in_8bit: bool = False,
                 load_in_4bit: bool = False, trust_remote_code: bool = False):
        self.hf_model_id = hf_model_id
        self.device = device
        self.save_hidden = save_hidden
        self.max_new_tokens = max_new_tokens
        self.hf_token = hf_token
        self.load_in_8bit = load_in_8bit
        self.load_in_4bit = load_in_4bit
        self.trust_remote_code = trust_remote_code
        self._setup()

    def _setup(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        tok_kwargs = {"token": self.hf_token, "trust_remote_code": self.trust_remote_code}
        mdl_kwargs = {
            "token": self.hf_token,
            "device_map": "auto",
            "trust_remote_code": self.trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if self.load_in_8bit:
            mdl_kwargs["load_in_8bit"] = True
        elif self.load_in_4bit:
            mdl_kwargs["load_in_4bit"] = True
        else:
            mdl_kwargs["torch_dtype"] = __import__("torch").float16

        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_model_id, **tok_kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(self.hf_model_id, **mdl_kwargs)
        self.model.eval()

    def generate(self, prompt: str):
        import torch
        # If Gemma expects chat formatting, you can switch to apply_chat_template here later.
        toks = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            if self.save_hidden:
                out = self.model.generate(
                    **toks,
                    max_new_tokens=self.max_new_tokens,
                    output_hidden_states=True,
                    return_dict_in_generate=True
                )
                text = self.tokenizer.decode(out.sequences[0], skip_special_tokens=True)
                hidden = out.hidden_states[-1][-1].detach().cpu().numpy() if out.hidden_states else None
                return {"text": text, "hidden": hidden}
            else:
                ids = self.model.generate(**toks, max_new_tokens=self.max_new_tokens)
                text = self.tokenizer.decode(ids[0], skip_special_tokens=True)
                return {"text": text, "hidden": None}

    # Make the instance callable
    __call__ = generate


def get_model_runner(kind: str = "mock", **kwargs):
    if kind == "mock":
        return MockModel()
    elif kind == "transformers":
        return HFTransformersModel(**kwargs)
    else:
        raise ValueError(f"Unknown model kind: {kind}")
