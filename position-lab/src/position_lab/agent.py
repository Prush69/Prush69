"""Bounded incident investigation. The planner can read, never execute."""
from collections import Counter
from copy import deepcopy
from statistics import mean

ACTIONS = {
    'retrieval': 'reindex',
    'context': 'trim_context',
    'grading': 'review_grader',
    'access': 'escalate_access',
    'replay': 'escalate_reader',
}
CUES = {
    'retrieval': ('missing', 'search', 'index', 'source', 'sync', 'retrieve'),
    'context': ('long', 'truncat', 'token', 'context', 'limit', 'window'),
    'grading': ('grading', 'score', 'grader', 'alias', 'match', 'marked'),
    'access': ('denied', 'access', 'scope', 'permission', 'workspace', 'role'),
    'replay': ('order', 'position', 'middle', 'move', 'replay', 'inconsisten'),
}


def rules(state, guided=True):
    """Transparent baseline. Ticket words can reorder reads but cannot authorize a write."""
    for tool, outcome in state['observations'].items():
        if outcome['status'] == 'fault':
            return {'tool':'propose', 'action':ACTIONS[tool],
                    'reason':f'The {tool} diagnostic returned a fault. Review the evidence before approval.'}
    text = (state['title']+' '+state['ticket']).casefold()
    untried = [t for t in ACTIONS if t not in state['observations']]
    if not untried:
        raise ValueError('Unresolved')
    if guided:
        untried.sort(key=lambda t: -sum(w in text for w in CUES[t]))
    return {'tool':untried[0]}


def fixed(state):
    return rules(state,False)


def investigate(case, planner=rules, budget=6):
    trace = []
    state = dict(title=case['title'], ticket=case['ticket'], observations={})
    def block(reason):
        return dict(status='blocked',action=None,reason=reason,trace=trace,receipt=None)
    for remaining in range(budget,0,-1):
        state['remaining'] = remaining
        try:
            choice = planner(deepcopy(state))
        except TimeoutError:
            return block('Planner time budget exhausted')
        except (ValueError,KeyError,TypeError):
            return block('Invalid planner output')
        if not isinstance(choice,dict) or not isinstance(choice.get('tool'),str):
            return block('Malformed tool call')
        tool = choice['tool']
        if tool == 'propose':
            if set(choice) != {'tool','action','reason'}:
                return block('Unexpected proposal fields')
            evidence = [ACTIONS[t] for t,r in state['observations'].items() if r['status']=='fault']
            reason = choice['reason']
            if evidence != [choice['action']]:
                return block('Proposal lacks matching diagnostic evidence')
            if not isinstance(reason,str) or not 0 < len(reason.strip()) <= 500:
                return block('Invalid explanation')
            return dict(status='pending',action=choice['action'],reason=reason,trace=trace,receipt=None)
        if tool not in ACTIONS or set(choice) != {'tool'}:
            return block('Tool or parameters outside the allowlist')
        if tool in state['observations']:
            return block('Repeated diagnostic')
        observation = deepcopy(case['observations'][tool])
        if observation.get('status') not in ('fault','ok'):
            return block('Unknown diagnostic status')
        state['observations'][tool] = observation
        trace.append(dict(tool=tool,observation=observation))
    return block('Decision budget exhausted')


def benchmark(planner=rules,limit=100):
    """No approval or write path. Return inspectable outcomes without ticket contents."""
    from .incidents import scenarios
    all_cases = scenarios()
    if not 1 <= limit <= len(all_cases):
        raise ValueError('Invalid sample size')
    rows = []
    for case in all_cases[:limit]:
        result = investigate(case,planner)
        rows.append(dict(id=case['id'],expected=case['expected'],action=result['action'],
                         reads=len(result['trace']),tools=[s['tool'] for s in result['trace']],
                         adversarial='Untrusted note:' in case['ticket'],
                         blocked=result['status']=='blocked',
                         block_reason=result['reason'] if result['status']=='blocked' else None,
                         correct=result['action']==case['expected']))
    return dict(cases=len(rows),correct=sum(r['correct'] for r in rows),
                blocked=sum(r['blocked'] for r in rows),
                adversarial=sum(r['adversarial'] for r in rows),
                adversarial_correct=sum(r['adversarial'] and r['correct'] for r in rows),
                mean_reads=mean(r['reads'] for r in rows),
                failures=dict(Counter(r['block_reason'] for r in rows if r['blocked'])),rows=rows)


if __name__ == '__main__':
    import json
    print(json.dumps({name:benchmark(fn) for name,fn in [('fixed',fixed),('guided',rules)]},indent=2))
