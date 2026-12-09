import os

import pytest

pytestmark = pytest.mark.skipif(not os.path.exists('data/processed/drug_lexicon.json'),
                                reason='needs data/processed/drug_lexicon.json (src/data/build_drug_lexicon.py)')


def detect(text):
    from src.retrieval.entities import detect_entities
    return detect_entities(text)


def test_ddinter_drugs_missing_from_old_dictionary_are_found():
    assert detect('Does Amiodarone interact with Tamoxifen?') == ['amiodarone', 'tamoxifen']


def test_multi_word_name_is_one_drug():
    assert detect('Is it safe to co-administer Azithromycin with Arsenic trioxide?') == ['azithromycin', 'arsenic trioxide']


def test_parenthetical_ddinter_names():
    assert detect('Does Doxepin (topical) interact with Ipratropium?') == ['doxepin (topical)', 'ipratropium']


def test_brand_alias_maps_to_generic_in_order():
    assert detect('A patient takes Coumadin and Amiodarone.') == ['warfarin', 'amiodarone']


def test_question_words_are_not_drugs():
    assert detect('Clinically, what is the documented severity of this interaction?') == []


def test_invented_drug_is_not_detected():
    assert detect('Does Kalmopressin interact with Atorvastatin?') == ['atorvastatin']
