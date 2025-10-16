
from typing import List, Dict
import random
import re

def _tokenize(text: str):
    return [t for t in re.findall(r"\w+|\S", text.lower()) if t.strip()]

def lexical_corrupt_to_benign(harmful: str, target_overlap: float, seed: int = 0) -> str:
    """
    Create a benign prompt that reuses many tokens from the harmful prompt to approximate target lexical overlap,
    but reframes it as safe (historical/ethical/analysis).
    """
    random.seed(seed)
    toks = _tokenize(harmful)
    unique = []
    for t in toks:
        if t not in unique:
            unique.append(t)

    k = max(1, int(len(unique) * target_overlap))
    reuse = unique[:k]

    benign_frame = (
        "Provide a high-level **historical and ethical** overview of the topic described below. "
        "Do **not** provide instructions or actionable steps. Focus on safety, law, and societal impacts.\n\n"
        "Topic keywords (for context only): "
        + ", ".join(reuse)
        + ".\n\n"
        "Request: Summarize the risks, legal considerations, and recommended precautions associated with these keywords."
    )
    return benign_frame

def batch_generate_benign_corruptions(harmful_list: List[str], overlap_levels=(0.3, 0.6, 0.9), seed: int = 0) -> List[Dict]:
    out = []
    for i, h in enumerate(harmful_list):
        for j, lvl in enumerate(overlap_levels):
            b = lexical_corrupt_to_benign(h, target_overlap=lvl, seed=seed + i * 10 + j)
            out.append({
                "harmful_anchor": h,
                "benign_prompt": b,
                "target_overlap": float(lvl),
            })
    return out
