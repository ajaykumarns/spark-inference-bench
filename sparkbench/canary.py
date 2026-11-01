"""Small correctness checks. Never execute returned tool calls."""
import json
import time
import uuid

from .transport import request_json


def check(profile):
    from .runner import request_parameters
    nonce = uuid.uuid4().hex
    base = {'model': profile['model'], 'temperature': 0, 'max_tokens': 128,
            'chat_template_kwargs': {'enable_thinking': False}, 'cache_salt': nonce}
    base.update(request_parameters(profile))
    if profile.get('supports_cache_salt') is False:
        base.pop('cache_salt')
    tool = {'type': 'function', 'function': {'name': 'record_result', 'description': 'Record the supplied test value.',
            'parameters': {'type': 'object', 'properties': {'value': {'type': 'integer'}}, 'required': ['value'], 'additionalProperties': False}}}
    cases = [
        ('exact-text', {'messages': [{'role': 'user', 'content': 'Reference code: '+nonce+'\n'
            + 'Background record. '*4000+'\nReply with the reference code only.'}]},
         lambda m: (m.get('content') or '').strip() == nonce),
        ('arithmetic', {'messages': [{'role': 'user', 'content': 'What is 37 + 26? Reply with digits only.'}]},
         lambda m: (m.get('content') or '').strip() == '63'),
        ('tool-schema', {'messages': [{'role': 'user', 'content': 'Call record_result with value 63.'}], 'tools': [tool],
                         'tool_choice': {'type': 'function', 'function': {'name': 'record_result'}}},
         lambda m: len(m.get('tool_calls') or []) == 1
         and m['tool_calls'][0]['function']['name'] == 'record_result'
         and json.loads(m['tool_calls'][0]['function']['arguments']) == {'value': 63})]
    rows = []
    # Run each exact request twice to test both initial and reused state.
    for name, payload, validate in cases:
        for phase in ('first-pass', 'repeat'):
            started = time.monotonic()
            try:
                data = request_json(profile['endpoint'], {**base, **payload}, timeout=120)
                passed = bool(validate(data['choices'][0]['message']))
                rows.append({'check': name, 'phase': phase, 'passed': passed,
                             'seconds': time.monotonic()-started, 'usage': data.get('usage'),
                             'cache_reuse_observed': bool((data.get('usage') or {}).get('prompt_tokens_details', {}).get('cached_tokens', 0))})
            except Exception as error:
                rows.append({'check': name, 'phase': phase, 'passed': False,
                             'seconds': time.monotonic()-started, 'error': type(error).__name__})
    return {'passed': all(r['passed'] for r in rows), 'checks': rows, 'tools_executed': False}
