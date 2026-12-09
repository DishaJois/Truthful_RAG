from src.verification.verifier import passages_conflict

def ev(*texts):
    return [{'chunk_id': f'c{i}', 'text': t} for i, t in enumerate(texts)]

def test_opposing_windows_naming_claim_drugs_conflict():
    top = ev('NSAIDs such as ibuprofen can increase bleeding risk when used with warfarin.',
             'No clinically significant interaction between ibuprofen and warfarin was observed.')
    assert passages_conflict('Ibuprofen is safe with warfarin.', top, ['ibuprofen', 'warfarin'])

def test_unrelated_drug_pair_cannot_trigger_conflict():
    top = ev('NSAIDs such as ibuprofen can increase bleeding risk when used with warfarin.',
             'Metformin was well tolerated with no adverse events when given with lisinopril.')
    assert not passages_conflict('Ibuprofen is safe with warfarin.', top, ['ibuprofen', 'warfarin'])

def test_same_passage_cues_do_not_conflict():
    top = ev('Ibuprofen with warfarin may increase bleeding. Ibuprofen and warfarin were well tolerated in one study.',
             'Warfarin dosing is individualized.')
    assert not passages_conflict('Ibuprofen is safe with warfarin.', top, ['ibuprofen', 'warfarin'])
