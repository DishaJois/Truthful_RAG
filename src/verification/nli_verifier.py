"""Lightweight CPU NLI baseline for the verifier's label stage.

Each of the top passages is a premise and the claim is the hypothesis.
Passage-level argmax labels are aggregated as:
    any entailment    -> SUPPORTED
    else any contradiction -> CONTRADICTED
    else              -> INSUFFICIENT_EVIDENCE
The MiniLM gate (best similarity < tau -> UNSUPPORTED) is applied before this
stage by src.verification.verifier, exactly as for the LLM verifier.

Run `python -m src.verification.nli_verifier` to score it on the 40-claim gold
set; the report goes to results/verifier_nli_2026.txt.
"""
import os
import re

# Base model chosen over cross-encoder/nli-deberta-v3-small (5-fold CV alone: 0.750 vs 0.650).
NLI_MODEL = os.environ.get('TRUTHFULRAG_NLI_MODEL', 'MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli')
_KG_PREFIX_RE = re.compile(r'^KG fact:[^.]*\.\s*')
_model = None
_id2label = None


def _load():
    global _model, _id2label
    if _model is None:
        from sentence_transformers import CrossEncoder
        import torch
        # float32: the base checkpoint defaults to float16, which is very slow on CPU.
        # TRUTHFULRAG_NLI_DEVICE=cuda on a GPU machine; float32 is kept so scores match the CPU runs.
        _model = CrossEncoder(NLI_MODEL, device=os.environ.get('TRUTHFULRAG_NLI_DEVICE', 'cpu'), max_length=512,
                              model_kwargs={'dtype': torch.float32})
        # (int8 quantization was tested and rejected: hybrid CV fell from 0.875 to 0.750.)
        _id2label = {int(k): v.lower() for k, v in _model.config.id2label.items()}
    return _model, _id2label


def nli_probs(claim, top):
    model, id2label = _load()
    pairs = [(_KG_PREFIX_RE.sub('', e['text'])[:2000], claim) for e in top]
    probs = model.predict(pairs, apply_softmax=True, batch_size=8, show_progress_bar=False)
    return [{id2label[j]: float(p[j]) for j in range(len(p))} for p in probs]


def nli_label(claim, top):
    rows = nli_probs(claim, top)
    argmax = [max(r, key=r.get) for r in rows]
    if 'entailment' in argmax:
        i = argmax.index('entailment')
        return 'SUPPORTED', f"NLI entailment p={rows[i]['entailment']:.2f} on {top[i]['chunk_id']}"
    if 'contradiction' in argmax:
        i = argmax.index('contradiction')
        return 'CONTRADICTED', f"NLI contradiction p={rows[i]['contradiction']:.2f} on {top[i]['chunk_id']}"
    return 'INSUFFICIENT_EVIDENCE', 'NLI neutral on all top passages'


if __name__ == '__main__':
    from src.verification.cv_verifier import main as cv_main
    cv_main(['--backend', 'nli', '--out', 'results/verifier_nli_2026.txt'])
