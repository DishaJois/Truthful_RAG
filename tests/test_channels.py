from src.adjudication.channels import apply_channels

EDGE = [{'subject': 'warfarin', 'relation': 'increases_bleeding_risk_with', 'object': 'aspirin', 'chunk_id': 'c1'}]

def vv(claim, state='SUPPORTED'):
    return {'claim': claim, 'state': state, 'confidence': 0.7, 'evidence_ids': ['c1'],
            'reason': '', 'risk_level': 'low'}

def test_disagreement_becomes_conflicting():
    s = apply_channels(vv('Aspirin decreases the effect of warfarin.'), EDGE, {'c1'})
    assert s['state'] == 'CONFLICTING_EVIDENCE' and s['channel'] == 'disagree'

def test_agreement_boosts_confidence():
    s = apply_channels(vv('Warfarin increases bleeding when taken with aspirin.'), EDGE, {'c1'})
    assert s['state'] == 'SUPPORTED' and s['confidence'] > 0.7

def test_no_edges_is_unchanged():
    s = vv('Warfarin increases bleeding.')
    assert apply_channels(s, [], set()) == s


DD = [{'subject': 'warfarin', 'relation': 'interacts_with_major', 'object': 'aspirin',
       'chunk_id': 'dd1', 'source': 'DDInter', 'severity': 'major'}]
OFD = [{'subject': 'warfarin', 'relation': 'interacts_with', 'object': 'aspirin',
        'chunk_id': 'of1', 'source': 'openFDA', 'severity': 'unspecified'}]

def test_denial_of_major_ddinter_interaction_is_flagged():
    s = apply_channels(vv('Warfarin does not interact with aspirin.'), DD, {'dd1'})
    assert s['state'] == 'CONFLICTING_EVIDENCE' and s['channel'] == 'disagree'

def test_wrong_severity_is_flagged():
    s = apply_channels(vv('Warfarin and aspirin have a minor interaction.'), DD, {'dd1'})
    assert s['state'] == 'CONFLICTING_EVIDENCE'

def test_matching_severity_boosts_only_when_passage_retrieved():
    claim = 'Warfarin and aspirin have a major interaction.'
    assert apply_channels(vv(claim), DD, {'dd1'})['confidence'] == 0.85
    assert apply_channels(vv(claim), DD, set())['confidence'] == 0.7

def test_unspecified_severity_edge_never_flags_a_denial():
    s = apply_channels(vv('Warfarin does not interact with aspirin.'), OFD, {'of1'})
    assert s['state'] == 'SUPPORTED' and 'channel' not in s

def test_kg_never_contradicts_and_ignores_unsupported_claims():
    for state in ('SUPPORTED', 'PARTIALLY_SUPPORTED'):
        s = apply_channels(vv('Warfarin does not interact with aspirin.', state), DD, {'dd1'})
        assert s['state'] != 'CONTRADICTED'
    s = vv('Warfarin does not interact with aspirin.', 'INSUFFICIENT_EVIDENCE')
    assert apply_channels(s, DD, {'dd1'}) == s

def test_edge_must_name_both_claim_drugs():
    s = vv('Warfarin does not interact with ibuprofen.')
    assert apply_channels(s, DD, {'dd1'}) == s


def test_ablation_switches_and_conflict_reporting():
    from src.adjudication.adjudicator import adjudicate
    v = [{'claim': 'Warfarin and amiodarone have a major interaction.', 'state': 'SUPPORTED', 'confidence': 0.9,
          'evidence_ids': ['dd_1'], 'reason': '', 'risk_level': 'low'},
         {'claim': 'Amiodarone does not change warfarin exposure.', 'state': 'CONFLICTING_EVIDENCE',
          'confidence': 0.8, 'evidence_ids': ['None_7', 'dd_1'], 'reason': 'passages disagree', 'risk_level': 'low'}]
    dropped = adjudicate([dict(x) for x in v], entities=['warfarin'], filter_claims=True, use_abstention=True)
    assert 'Sources disagree' not in dropped['final_answer']
    reported = adjudicate([dict(x) for x in v], entities=['warfarin'], filter_claims=True, use_abstention=True,
                          report_conflicts=True)
    assert not reported['abstain']
    assert 'Sources disagree on this point: Amiodarone does not change warfarin exposure. [None_7, dd_1]' in \
        reported['final_answer']
    risky = [{'claim': 'This combination can be fatal.', 'state': 'SUPPORTED', 'confidence': 0.5, 'evidence_ids': [],
              'reason': '', 'risk_level': 'high'}]
    assert adjudicate([dict(x) for x in risky], entities=['x'])['claim_states'][0]['state'] == 'UNSAFE_TO_ANSWER'
    assert adjudicate([dict(x) for x in risky], entities=['x'], use_risk_gate=False)['claim_states'][0]['state'] == 'SUPPORTED'
