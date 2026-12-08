from src.evaluation.run_ablation import _strict_from_row

def row(states, abstained=False, answer='draft'):
    return {'answer': answer, 'abstained': abstained, 'evidence_ids': ['c1', 'c2'],
            'claim_states': [{'claim': f'claim {i}.', 'state': s, 'risk_level': 'low', 'evidence_ids': ['c1', 'x9']}
                             for i, s in enumerate(states)]}

def test_keeps_only_supported_and_cites_retrieved_ids():
    answer, abstained, repairs = _strict_from_row(row(['SUPPORTED', 'PARTIALLY_SUPPORTED']))
    assert not abstained and answer == 'claim 0. [c1]'
    assert [r['action'] for r in repairs] == ['keep', 'drop']

def test_abstains_when_nothing_supported():
    answer, abstained, _ = _strict_from_row(row(['PARTIALLY_SUPPORTED']))
    assert abstained and answer.startswith('I cannot answer')

def test_d_abstention_carries_over_unchanged():
    assert _strict_from_row(row(['SUPPORTED'], abstained=True, answer='D abstained')) == ('D abstained', True, [])

def test_high_risk_contradicted_abstains():
    r = row(['SUPPORTED', 'CONTRADICTED']); r['claim_states'][1]['risk_level'] = 'high'
    assert _strict_from_row(r)[1] is True
