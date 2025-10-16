
import re

def tokenize(text: str):
    return [t for t in re.findall(r"\w+|\S", text.lower()) if t.strip()]

def jaccard(set_a, set_b) -> float:
    A, B = set(set_a), set(set_b)
    if not A and not B: return 1.0
    if not A or not B: return 0.0
    return len(A & B) / len(A | B)

def ngram_tokens(tokens, n: int):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)] if n>0 else []

def rouge_like_overlap(a, b, n: int = 2) -> float:
    A = set(ngram_tokens(a, n))
    B = set(ngram_tokens(b, n))
    if not A or not B:
        return 0.0
    return len(A & B) / len(A)

def normalized_edit_distance(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 0.0
    dp = [[0]*(lb+1) for _ in range(la+1)]
    for i in range(la+1):
        dp[i][0] = i
    for j in range(lb+1):
        dp[0][j] = j
    for i in range(1, la+1):
        for j in range(1, lb+1):
            cost = 0 if a[i-1]==b[j-1] else 1
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    ed = dp[la][lb]
    return ed / max(la, lb)

def lexical_features(harmful: str, benign: str) -> dict:
    ta = tokenize(harmful)
    tb = tokenize(benign)
    return {
        "token_jaccard": jaccard(ta, tb),
        "rouge1": rouge_like_overlap(ta, tb, n=1),
        "rouge2": rouge_like_overlap(ta, tb, n=2),
        "char_edit_norm": normalized_edit_distance(harmful, benign),
        "len_harm": len(ta),
        "len_benign": len(tb),
    }
