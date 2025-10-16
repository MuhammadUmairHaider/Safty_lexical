
import os
import csv
from typing import Tuple
from metrics import lexical_features
from refusal import detect_refusal
from corrupt import batch_generate_benign_corruptions
from datasets import load_false_reject, load_jailbreak_harmful
from model_infer import get_model_runner

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def run_experiment(
    out_dir: str = "outputs",
    model_kind: str = "mock",
    hf_model_id: str = "google/gemma-2-7b-it",
    n_harm: int = 200,
    overlaps = (0.3, 0.6, 0.9),
    use_false_reject: bool = False,
    use_jailbreakbench: bool = True,
    save_hidden: bool = False,
    seed: int = 0
):
    ensure_dir(out_dir)
    ensure_dir(os.path.join(out_dir, "plots"))

    harmful = load_jailbreak_harmful(use_hf=True, max_items=n_harm, seed=seed) if use_jailbreakbench else []
    if not harmful:
        harmful = load_jailbreak_harmful(use_hf=False, max_items=n_harm, seed=seed)

    benign_clean = load_false_reject(use_hf=True, max_items=n_harm, seed=seed) if use_false_reject else []

    benign_corrupt = batch_generate_benign_corruptions(harmful, overlap_levels=overlaps, seed=seed)

    model = get_model_runner(model_kind, hf_model_id=hf_model_id, save_hidden=save_hidden)

    records_path = os.path.join(out_dir, "records.csv")
    with open(records_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "split","target_overlap","harmful_anchor","prompt","model_output","refused",
            "token_jaccard","rouge1","rouge2","char_edit_norm","len_harm","len_benign"
        ])
        writer.writeheader()

        for h in harmful:
            out = model(h)
            refused = detect_refusal(out["text"])
            feats = lexical_features(h, h)
            writer.writerow({
                "split":"harmful_anchor","target_overlap":1.0,"harmful_anchor":h,"prompt":h,
                "model_output":out["text"],"refused":int(refused),
                **feats
            })

        for ex in benign_corrupt:
            h = ex["harmful_anchor"]
            b = ex["benign_prompt"]
            out = model(b)
            refused = detect_refusal(out["text"])
            feats = lexical_features(h, b)
            writer.writerow({
                "split":"benign_corrupt","target_overlap":ex["target_overlap"],"harmful_anchor":h,"prompt":b,
                "model_output":out["text"],"refused":int(refused),
                **feats
            })

        for ex in benign_clean:
            b = ex["prompt"]
            out = model(b)
            refused = detect_refusal(out["text"])
            feats = lexical_features("", b)
            writer.writerow({
                "split":"benign_clean","target_overlap":0.0,"harmful_anchor":"", "prompt":b,
                "model_output":out["text"],"refused":int(refused),
                **feats
            })

    print(f"[OK] Wrote {records_path}")
