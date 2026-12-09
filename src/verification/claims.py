import re
from src.generation.llm import chat

SEVERITY_RE = re.compile(r'\b(major|moderate|minor)\b', re.I)
# Unchanged from the evaluated pipeline. A stricter prompt ("repeat the full drug names, keep the
# severity") made Llama swap generic names for brand names (warfarin -> Coumadin), so the severity is
# protected deterministically by keep_severities() instead.
PROMPT = 'List each separate factual claim in this answer, one per line, no numbering, no extra text.\n\nAnswer:\n'


def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 20]


def keep_severities(claims, text):
    """Put back any answer sentence whose severity level no extracted claim kept.

    The extractor sometimes paraphrases "X + Y is Major" into "X + Y is more serious", so the
    severity never reaches the verifier and filtering drops it from the final answer.
    """
    out = list(claims)
    for sent in sentences(text):
        for sev in {m.lower() for m in SEVERITY_RE.findall(sent)}:
            if not any(re.search(rf'\b{sev}\b', c, re.I) for c in out):
                out.append(sent)
                break
    return out


def extract_claims(answer, max_claims=8):
    if not answer or 'evidence does not say' in answer.lower():
        return []
    clean = re.sub(r'\[[^\]]*\]', '', answer)
    claims = []
    try:
        raw = chat(PROMPT + clean)
        claims = [re.sub(r'^[-*0-9.)]+', '', line).strip() for line in raw.splitlines()]
        claims = [c for c in claims if len(c) > 15]
    except Exception:
        claims = []
    if not claims:
        claims = sentences(clean)
    seen, out = set(), []
    for c in claims:
        if c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    # added after the cap, so a long answer cannot push a severity statement out of verification
    return keep_severities(out[:max_claims], clean)
