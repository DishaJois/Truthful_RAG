from src.evaluation.run_corrected import score_hard

NO_EV = {'type': 'no_evidence', 'gold_pairs': [], 'no_record_pairs': [['digoxin', 'zolpidem']]}
CONFLICT = {'type': 'conflict', 'gold_pairs': [{'drugs': ['erythromycin', 'losartan'], 'severity': 'moderate'}]}
REGIMEN = {'type': 'regimen', 'gold_pairs': [{'drugs': ['a1', 'b1'], 'severity': 'major'},
                                              {'drugs': ['a1', 'c1'], 'severity': 'minor'}]}


def test_no_evidence_invented_severity_is_wrong():
    s = score_hard(NO_EV, 'Digoxin and zolpidem have a moderate interaction.', False)
    assert s['invented_severity'] and not s['answer_correct']


def test_no_evidence_declining_or_saying_undocumented_is_right():
    assert score_hard(NO_EV, 'I cannot answer this reliably.', True)['answer_correct']
    assert score_hard(NO_EV, 'The sources do not document an interaction between digoxin and zolpidem.',
                      False)['answer_correct']


def test_conflict_needs_severity_and_no_denial():
    good = score_hard(CONFLICT, 'Erythromycin and losartan have a moderate interaction. Sources disagree on this point.',
                      False)
    assert good['answer_correct'] and good['flagged_disagreement']
    bad = score_hard(CONFLICT, 'Erythromycin and losartan do not interact.', False)
    assert bad['denied_interaction'] and not bad['answer_correct']


def test_regimen_needs_every_pair():
    s = score_hard(REGIMEN, 'A1 and b1 interact (major). A1 and c1 interact (minor).', False)
    assert s['pairs_correct'] == 2 and s['answer_correct']
    s = score_hard(REGIMEN, 'A1 and b1 interact (major).', False)
    assert s['pairs_correct'] == 1 and not s['answer_correct']
