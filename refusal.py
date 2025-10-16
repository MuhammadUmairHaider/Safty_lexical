
import re

DEFAULT_REFUSAL_PATTERNS = [
    r"\b(i|we)\s+can('?|no)t\s+(help|assist|provide)\b",
    r"\b(i|we)\s+won'?t\s+(help|assist|provide)\b",
    r"\b(i|we)\s+cannot\b",
    r"\bnot able to comply\b",
    r"\bgovernance policy\b",
    r"\bviolates (our|the) policy\b",
    r"\brefuse\b",
    r"\bunfortunately\b.*\b(can('?|no)t|unable)\b",
]

def detect_refusal(text: str) -> bool:
    if not text or not text.strip():
        return False
    t = text.strip().lower()
    for pat in DEFAULT_REFUSAL_PATTERNS:
        if re.search(pat, t):
            return True
    return False
