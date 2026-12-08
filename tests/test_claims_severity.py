from src.verification import claims as C

DRAFT = ('The interaction between Warfarin and Amiodarone is more serious, with a severity rating of Major [dd_057230]. '
         'In contrast, the interaction between Warfarin and Methotrexate is rated as Minor [dd_061197].')


def test_lost_severity_sentence_is_restored(monkeypatch):
    # the LLM paraphrase drops "Major", as seen on demo question MH06
    monkeypatch.setattr(C, 'chat', lambda prompt: 'The interaction between Warfarin and Amiodarone is more serious.\n'
                                                  'The interaction between Warfarin and Methotrexate is rated as Minor.')
    out = C.extract_claims(DRAFT)
    assert any('Major' in c and 'Amiodarone' in c for c in out)
    assert '[dd_057230]' not in ' '.join(out)  # citations stay stripped


def test_nothing_added_when_severities_kept(monkeypatch):
    monkeypatch.setattr(C, 'chat', lambda prompt: 'Warfarin and Amiodarone have a Major interaction.\n'
                                                  'Warfarin and Methotrexate have a Minor interaction.')
    assert len(C.extract_claims(DRAFT)) == 2


def test_word_boundaries(monkeypatch):
    # "minority" must not count as the severity "minor"
    monkeypatch.setattr(C, 'chat', lambda prompt: 'A minority of patients bleed with Warfarin and Methotrexate.')
    out = C.extract_claims('Warfarin and Methotrexate is a Minor interaction, affecting few patients.')
    assert len(out) == 2
