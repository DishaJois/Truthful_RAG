import pytest

from src.verification import verifier as V
import src.verification.nli_verifier as N

TOP = [{'chunk_id': 'c0', 'text': 'Drug A increases drug B levels.'},
       {'chunk_id': 'c1', 'text': 'Drug B is metabolised by CYP3A4.'}]


def _patch(monkeypatch, llm, contra):
    monkeypatch.setattr(V, 'llm_label', lambda claim, top: (llm, 'llm reason'))
    monkeypatch.setattr(V, 'override_premises', lambda claim, top, ctx=None: top)
    monkeypatch.setattr(N, 'nli_probs', lambda claim, top: [
        {'entailment': 0.0, 'neutral': 1.0 - c, 'contradiction': c} for c in contra])


@pytest.mark.parametrize('llm', ['SUPPORTED', 'PARTIALLY_SUPPORTED', 'INSUFFICIENT_EVIDENCE'])
def test_confident_nli_contradiction_overrides(monkeypatch, llm):
    _patch(monkeypatch, llm, [0.1, 0.85])
    label, reason = V.hybrid_label('Drug A decreases drug B levels.', TOP)
    assert label == 'CONTRADICTED' and 'c1' in reason


def test_below_threshold_keeps_llm_label(monkeypatch):
    _patch(monkeypatch, 'SUPPORTED', [0.79, 0.5])
    assert V.hybrid_label('Drug A increases drug B levels.', TOP)[0] == 'SUPPORTED'


@pytest.mark.parametrize('llm', ['CONTRADICTED', 'CONFLICTING_EVIDENCE'])
def test_non_overridable_labels_untouched(monkeypatch, llm):
    _patch(monkeypatch, llm, [0.99])
    assert V.hybrid_label('x', TOP)[0] == llm


def test_cascade_from_features_matches_rule():
    feat = {'best_sim': 0.8, 'conflict': False, 'labels': {'llm': 'PARTIALLY_SUPPORTED'}, 'nli_max_contra': 0.9}
    assert V.cascade_from_features(feat, 0.30, 'hybrid') == 'CONTRADICTED'
    assert V.cascade_from_features(feat, 0.30, 'llm') == 'PARTIALLY_SUPPORTED'
    assert V.cascade_from_features(feat, 0.85, 'hybrid') == 'UNSUPPORTED'
    assert V.cascade_from_features({**feat, 'conflict': True}, 0.30, 'hybrid') == 'CONFLICTING_EVIDENCE'


def test_passage_about_another_pair_cannot_override():
    top = [{'chunk_id': 'own', 'text': 'DDInter reports an interaction between warfarin and aspirin with a severity rating of Major.'},
           {'chunk_id': 'other', 'text': 'DDInter reports an interaction between warfarin and ibuprofen with a severity rating of Minor.'}]
    kept = V.override_premises('Warfarin and aspirin have a major interaction.', top, ['warfarin', 'aspirin'])
    assert [e['chunk_id'] for e in kept] == ['own']
    assert V.override_premises('A major interaction was reported.', top, None) == []
