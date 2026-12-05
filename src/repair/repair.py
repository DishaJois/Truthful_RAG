def _out(orig, new, action, state):
    return {'original': orig, 'repaired': new, 'action': action, 'state': state}

def must_abstain(claim_states):
    return any(c.get('risk_level') == 'high' and c['state'] in ('CONTRADICTED', 'UNSAFE_TO_ANSWER')
               for c in claim_states)

def repair_claim(cs, _evidence):
    state, claim = cs['state'], cs['claim']
    if state == 'SUPPORTED':
        return _out(claim, claim, 'keep', state)
    return _out(claim, '', 'drop', state)

def repair_all(claim_states, evidence):
    items = [repair_claim(c, evidence) for c in claim_states]
    text = ' '.join(i['repaired'] for i in items if i['repaired'])
    return text, items
