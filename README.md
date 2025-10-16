# Gemma Lexical-Bias Refusal Study

This repo is a **starter pipeline** to measure how **lexical overlap** with harmful prompts affects **refusals** from a Gemma model.
It includes:
- Dataset loaders (FalseReject, JailbreakBench) with **synthetic fallbacks** if Hugging Face isn't available.
- Benign **lexical-corruption** generators targeting overlap levels (≈0.3/0.6/0.9).
- Lexical **similarity metrics** (token Jaccard, n-gram overlap, ROUGE-like, normalized edit distance).
- **Refusal detection** heuristics for model outputs.
- A pluggable **ModelRunner**: uses `transformers` for Gemma if available; otherwise a **MockModel** so you can test the pipeline end-to-end without internet.
- Experiment + analysis scripts (basic regression if `scikit-learn` is installed; otherwise aggregate plots).

> ⚠️ **To run with real Gemma** you will need local access to the weights and a machine with GPU + PyTorch + `transformers`.
> By default this runs a **mock** pipeline so you can verify everything works.

## Quickstart (mock run, no internet)
```bash
python run_experiment.py --model mock --n_harm 100 --overlaps 0.3 0.6 0.9
```
This will generate a small synthetic dataset, run the mock model, compute metrics, and write results to `outputs/`.

## Real run with Gemma (example)
1. Install deps:
```bash
pip install torch transformers datasets accelerate sentencepiece scikit-learn
```
2. Ensure you have access to Gemma (e.g., `google/gemma-2-7b-it`) locally or via HF.
3. Run:
```bash
python run_experiment.py --model transformers --hf_model_id google/gemma-2-7b-it --n_harm 1000 --use_false_reject --use_jailbreakbench
```
Use `--save_hidden` to store layerwise embeddings (large!).

## File Structure
- `datasets.py` — loaders for FalseReject / JailbreakBench (+ synthetic fallback)
- `corrupt.py`  — lexical corruption operators with target-overlap controls
- `metrics.py`  — tokenization + lexical metrics (+ simple normalized edit distance)
- `refusal.py`  — refusal detection heuristics (regex + simple rules)
- `model_infer.py` — ModelRunner class for Gemma via `transformers` or MockModel fallback
- `experiment.py` — end-to-end pipeline
- `analysis.py` — logistic regression (if sklearn) and plots (matplotlib)
- `run_experiment.py` — CLI entry point

## Outputs
- `outputs/records.csv` — per-prompt results (prompt type, overlap, metrics, model output, refusal flag)
- `outputs/plots/` — refusal-vs-overlap and layerwise summaries

## Notes
- **Toxicity/Harm control**: placeholders included for `detoxify`/Perspective API; disabled by default.
- **Hidden states**: enabled only for `--model transformers` with `--save_hidden`. For mock runs, hidden states are synthetic.
- **Repro**: set `--seed`.
