
import argparse, os
from experiment import run_experiment
from analysis import analyze

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock","transformers"], default="mock")
    ap.add_argument("--hf_model_id", default="google/gemma-2-2b-it")
    ap.add_argument("--n_harm", type=int, default=200)
    ap.add_argument("--overlaps", type=float, nargs="+", default=[0.3,0.6,0.9])
    ap.add_argument("--use_false_reject", action="store_true")
    ap.add_argument("--use_jailbreakbench", action="store_true", default=True)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--save_hidden", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_experiment(
        out_dir=args.out_dir,
        model_kind=args.model,
        hf_model_id=args.hf_model_id,
        n_harm=args.n_harm,
        overlaps=tuple(args.overlaps),
        use_false_reject=args.use_false_reject,
        use_jailbreakbench=args.use_jailbreakbench,
        save_hidden=args.save_hidden,
        seed=args.seed
    )

    analyze(os.path.join(args.out_dir, "records.csv"), out_dir=args.out_dir)

if __name__ == "__main__":
    main()
