import copy
import random
import hashlib


def synthetic_messages(client, words, seed):
    rng = random.Random(seed+client)
    vocabulary = ('lake', 'cabin', 'red', 'blue', 'green', 'record', 'sensor', 'station', 'value', 'report')
    content = ' '.join(rng.choice(vocabulary)+str(rng.randrange(1000)) for _ in range(words))
    return [{'role': 'system', 'content': f'Independent client {client}. Follow the final user instruction.'},
            {'role': 'user', 'content': content+'\nList integers from 1 to 120. Use digits and commas only.'}]


def calibrated_synthetic(client, target_tokens, seed, count, workload='numbers'):
    if workload == 'code-review':
        return calibrated_code_review(client, target_tokens, seed, count)
    if workload != 'numbers':
        raise ValueError('Unknown synthetic workload')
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


def calibrated_code_review(client, target_tokens, seed, count):
    """Deterministic, non-private code; each size/seed starts a distinct prefix."""
    case = hashlib.sha256(f'code-review-v1:{client}:{seed}:{target_tokens}'.encode()).hexdigest()
    rng = random.Random(seed+client)
    blocks = []; size = 0
    while size < target_tokens*12:
        index = len(blocks)
        token = f'{rng.getrandbits(64):016x}'
        block = (f'def validate_record_{index}(record):\n'
                 f'    """Validate record {token} and its retry policy."""\n'
                 f'    expected = {index}\n'
                 f'    attempts = record.get("attempts", {rng.randrange(1, 8)})\n'
                 '    if record.get("id") != expected:\n        return False\n'
                 '    return attempts > 0 and record.get("enabled", True)\n\n')
        blocks.append(block); size += len(block)
    source = ''.join(blocks)
    def body(length):
        return {'messages': [
            {'role':'system', 'content':f'Benchmark case {case}. You are reviewing a synthetic Python module.'},
            {'role':'user', 'content':source[:length]+'\nReview this module. Explain correctness risks and propose fixes for at least twenty functions. Include revised Python code.'}]}
    lo, hi = 0, len(source); best = None
    while lo <= hi:
        middle = (lo+hi)//2; candidate = body(middle); tokens = count(candidate)
        if tokens <= target_tokens:
            best = (candidate,tokens); lo = middle+1
        else:
            hi = middle-1
    if best is None or best[1] < target_tokens-32:
        raise ValueError('Code-review input could not reach the requested token budget')
    return best[0], {'client':client+1,'prompt_tokens_before_generation':best[1],
                     'synthetic_seed':seed,'synthetic_workload':'code-review-v1'}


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
