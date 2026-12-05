import pytest

from src.repair import repair as R

EV = [{'chunk_id': 'c1', 'text': 'Warfarin increases bleeding risk with aspirin.'}]


def cs(state, claim='Warfarin has no effect with aspirin.'):
    return {'claim': claim, 'state': state, 'evidence_ids': ['c1'], 'risk_level': 'low'}


def test_keep_supported():
    assert R.repair_claim(cs('SUPPORTED'), EV)['action'] == 'keep'


@pytest.mark.parametrize(
    'state',
    [
        'PARTIALLY_SUPPORTED',
        'CONTRADICTED',
        'CONFLICTING_EVIDENCE',
        'INSUFFICIENT_EVIDENCE',
        'UNSUPPORTED',
        'UNSAFE_TO_ANSWER',
    ],
)
def test_drop_claims_without_full_support(state):
    result = R.repair_claim(cs(state), EV)
    assert result['action'] == 'drop'
    assert result['repaired'] == ''


def test_must_abstain_on_high_risk():
    assert R.must_abstain([{'state': 'UNSAFE_TO_ANSWER', 'risk_level': 'high'}])
    assert not R.must_abstain([{'state': 'CONTRADICTED', 'risk_level': 'low'}])
