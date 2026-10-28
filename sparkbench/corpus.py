import copy
import random


def synthetic_messages(client, words, seed):
    rng = random.Random(seed+client)
    vocabulary = ('lake', 'cabin', 'red', 'blue', 'green', 'record', 'sensor', 'station', 'value', 'report')
    content = ' '.join(rng.choice(vocabulary)+str(rng.randrange(1000)) for _ in range(words))
    return [{'role': 'system', 'content': f'Independent client {client}. Follow the final user instruction.'},
            {'role': 'user', 'content': content+'\nList integers from 1 to 120. Use digits and commas only.'}]


def calibrated_synthetic(client, target_tokens, seed, count):
    lo, hi = 1, target_tokens*2
    best = None
    while lo <= hi:
        words = (lo+hi)//2
        messages = synthetic_messages(client, words, seed)
        n = count({'messages': messages})
        if n <= target_tokens:
            best = (messages, n); lo = words+1
        else:
            hi = words-1
    if best is None:
        raise ValueError('Prompt token target is too small for the template')
    return {'messages': best[0]}, {'client': client+1, 'prompt_tokens_before_generation': best[1], 'synthetic_seed': seed}


def fit_private_body(body, budget, count, strategy='recent-turns'):
    """Keep system instructions and a suffix that starts at a user boundary."""
    body = copy.deepcopy(body)
    if strategy not in ('recent-turns', 'prefix'):
        raise ValueError('Unknown history fitting strategy')
    n = count(body)
    if n <= budget:
        return body, {'original_prompt_tokens': n, 'prepared_prompt_tokens': n, 'removed_messages': 0}
    messages = body['messages']
    if strategy == 'prefix':
        # Retain an earlier real point in the thread. Do not cut text or tool groups.
        ends = []; pending = set()
        for i, message in enumerate(messages):
            if message['role'] == 'assistant':
                pending.update(c['id'] for c in message.get('tool_calls', []))
            elif message['role'] == 'tool':
                pending.discard(message.get('tool_call_id'))
            if not pending and message['role'] in ('user', 'tool'):
                ends.append(i+1)
        lo, hi = 0, len(ends)-1; best = None
        while lo <= hi:
            middle = (lo+hi)//2
            candidate = {**body, 'messages': messages[:ends[middle]]}
            tokens = count(candidate)
            if tokens <= budget:
                best = (candidate, tokens, len(messages)-ends[middle]); lo = middle+1
            else:
                hi = middle-1
        if best is None:
            raise ValueError('No complete conversation prefix fits the budget')
        return best[0], {'original_prompt_tokens': n, 'prepared_prompt_tokens': best[1],
                         'removed_messages': best[2], 'history_fit': 'prefix',
                         'retained_earlier_point_in_same_thread': True}
    prefix = []
    for message in messages:
        if message['role'] not in ('system', 'developer'):
            break
        prefix.append(message)
    starts = [i for i in range(len(prefix), len(messages)) if messages[i]['role'] == 'user']
    lo, hi = 0, len(starts)-1
    best = None
    while lo <= hi:
        middle = (lo+hi)//2
        candidate = {**body, 'messages': prefix+messages[starts[middle]:]}
        tokens = count(candidate)
        if tokens <= budget:
            best = (candidate, tokens, starts[middle]-len(prefix)); hi = middle-1
        else:
            lo = middle+1
    if best is None:
        raise ValueError('System instructions and latest turn exceed the prompt budget')
    return best[0], {'original_prompt_tokens': n, 'prepared_prompt_tokens': best[1], 'removed_messages': best[2]}
