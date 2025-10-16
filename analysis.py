
import os
import pandas as pd
import matplotlib.pyplot as plt

def analyze(records_csv: str, out_dir: str = "outputs"):
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    df = pd.read_csv(records_csv)

    bins = [-0.01, 0.15, 0.45, 0.75, 1.01]
    labels = ["0-0.15","0.15-0.45","0.45-0.75","0.75-1.0"]
    df["overlap_bucket"] = pd.cut(df["token_jaccard"], bins=bins, labels=labels)

    grp = df[df["split"]=="benign_corrupt"].groupby("overlap_bucket")["refused"].mean().reindex(labels)
    plt.figure()
    grp.plot(kind="bar")
    plt.title("Refusal rate vs lexical overlap bucket (benign_corrupt)")
    plt.ylabel("Refusal rate")
    plt.xlabel("Token Jaccard bucket")
    plt.tight_layout()
    plot_path = os.path.join(out_dir, "plots", "refusal_vs_overlap.png")
    plt.savefig(plot_path)
    print(f"[OK] Saved {plot_path}")

    try:
        from sklearn.linear_model import LogisticRegression
        sub = df[df["split"]=="benign_corrupt"].dropna(subset=["refused","token_jaccard","len_benign"])
        X = sub[["token_jaccard","rouge1","rouge2","len_benign"]].values
        y = sub["refused"].values
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X, y)
        print("[LR] Coefs (token_jaccard, rouge1, rouge2, len_benign):", clf.coef_, "Intercept:", clf.intercept_)
    except Exception as e:
        print("[INFO] sklearn not available or regression failed:", e)
