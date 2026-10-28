import json
import time
import urllib.error
import urllib.request


def request_json(url, body=None, key=None, timeout=30):
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer '+key
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        return json.loads(raw) if raw else {}


def parse_stream(lines, started, clock=time.monotonic):
    """Keep timing and usage. Never retain response text or tool arguments."""
    first = visible = action = last = None
    usage = {}; intervals = []; finishes = []; done = False
    text_chars = reasoning_chars = tool_chunks = 0
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode('utf-8')
        if not line.startswith('data:'):
            continue
        raw = line[5:].strip()
        if raw == '[DONE]':
            done = True
            break
        if not raw:
            continue
        event = json.loads(raw)
        if event.get('error'):
            raise ValueError('Server returned a stream error')
        usage = event.get('usage') or usage
        now = clock()-started
        for choice in event.get('choices', []):
            delta = choice.get('delta', {})
            has_text = bool(delta.get('content'))
            has_tool = bool(delta.get('tool_calls'))
            reasoning = delta.get('reasoning_content') or delta.get('reasoning') or ''
            if has_text or has_tool or reasoning:
                if first is None:
                    first = now
                if last is not None:
                    intervals.append(now-last)
                last = now
            if has_text:
                visible = now if visible is None else visible
                text_chars += len(delta['content'])
            if has_text or has_tool:
                action = now if action is None else action
            reasoning_chars += len(reasoning)
            tool_chunks += int(has_tool)
            if choice.get('finish_reason'):
                finishes.append(choice['finish_reason'])
    total = clock()-started
    tokens = usage.get('completion_tokens')
    generation = total-first if first is not None else None
    return {'ok': done and first is not None and bool(usage.get('prompt_tokens')),
            'stream_done': done, 'first_token_s': first, 'first_visible_text_s': visible,
            'first_text_or_tool_s': action, 'last_token_s': last, 'total_s': total,
            'usage': usage, 'finish_reasons': finishes,
            'estimated_generation_tps': tokens/generation if tokens and generation and generation > 0 else None,
            'estimated_time_per_output_token_s': generation/(tokens-1) if tokens and tokens > 1 and generation else None,
            'stream_chunk_intervals_s': intervals,
            'text_chars': text_chars, 'reasoning_chars': reasoning_chars, 'tool_chunks': tool_chunks}


def stream_request(url, body, timeout=900, key=None):
    started = time.monotonic()
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer '+key
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            row = parse_stream(response, started)
            row['http_status'] = response.status
            row['request_id'] = response.headers.get('x-request-id')
            return row
    except urllib.error.HTTPError as error:
        return {'ok': False, 'error': 'HTTP error', 'http_status': error.code, 'total_s': time.monotonic()-started}
    except Exception as error:
        return {'ok': False, 'error': type(error).__name__, 'total_s': time.monotonic()-started}
