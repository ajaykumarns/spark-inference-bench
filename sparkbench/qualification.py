"""Repeat the correctness, ramp, corpus identity, and capacity checks from the trials."""
import hashlib
import json
from pathlib import Path

from .canary import check
from .comparison import cache_capacity
from .corpus import fit_private_body
from .runner import backend_key, execute, token_counter, validate_live_runtime
from .telemetry import snapshot


def history_digest(body):
    return hashlib.sha256(json.dumps({'messages':body['messages'],'tools':body.get('tools')},
                                    sort_keys=True,separators=(',',':')).encode()).hexdigest()


def prepare(profile, bodies, clients, budget, output_tokens, require_unmodified=False, require_cache_fit=False):
    """Read/tokenize only. No generation, model restart, or cache deletion."""
    if not clients or any(type(n) is not int or not 1 <= n <= 128 for n in clients):
        raise ValueError('Client counts must be integers from 1 to 128')
    if budget < 1 or output_tokens < 1 or budget+output_tokens > profile['context_tokens']:
        raise ValueError('Invalid prompt/output budget')
    if len(bodies)<max(clients) or len({history_digest(b) for b in bodies[:max(clients)]})!=max(clients):
        raise ValueError('Supply a different history for each target client')
    key=backend_key(profile);before=snapshot(profile,key,full=True)
    actual=validate_live_runtime(profile,before,profile['context_tokens'])
    count=token_counter(profile,key);prepared=[];metadata=[]
    for b in bodies[:max(clients)]:
        fitted,meta=fit_private_body(b,budget,count,'prefix')
        unchanged=history_digest(b)==history_digest(fitted)
        if require_unmodified and not unchanged:
            raise ValueError('A history would change to fit the input budget')
        prepared.append(fitted);metadata.append({'prepared_prompt_tokens':meta['prepared_prompt_tokens'],
                                               'history_unchanged':unchanged})
    if len({history_digest(b) for b in prepared})!=len(prepared):
        raise ValueError('Fitting produced duplicate histories')
    capacity=cache_capacity(before.get('engine_metrics',{}))
    needed=sum(m['prepared_prompt_tokens'] for m in metadata)+max(clients)*output_tokens
    if require_cache_fit and (capacity is None or capacity<needed):
        raise ValueError('Measured cache capacity is missing or smaller than input plus output budget')
    return prepared,{'actual_runtime':actual,'clients':max(clients),'histories':metadata,
                     'prepared_input_tokens':needed-max(clients)*output_tokens,
                     'output_token_budget':max(clients)*output_tokens,'cache_capacity_tokens':capacity,
                     'fits_input_plus_output':None if capacity is None else capacity>=needed,
                     'cache_fit_required':require_cache_fit,'private_messages_saved':False}


def successful(data):
    return (bool(data.get('rounds')) and not data.get('stopped_for_memory_or_missing_telemetry')
            and not data.get('stopped_for_image_failure')
            and all(r['summary']['successes']==r['target_clients'] and r['summary']['failures']==0 for r in data['rounds']))


def qualify(profile, corpus, directory, clients=(1,2,4,8), prompt_tokens=120000, output_tokens=256,
            repeats=2, ramp_prompt_tokens=8192, ramp_output_tokens=128, require_cache_fit=False,
            require_unmodified=False, restart=False, cache_mode='fresh-namespace'):
    if not clients or clients[0]!=1 or list(clients)!=sorted(set(clients)):
        raise ValueError('Qualification ramp must start at one client and increase; use run for a direct target')
    if restart and not profile.get('restart_commands'):
        raise ValueError('Restart needs explicit profile restart_commands')
    if repeats<1 or ramp_prompt_tokens+ramp_output_tokens>profile['context_tokens']:
        raise ValueError('Invalid repeats or ramp token budget')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    outcome={'ok':False,'stage':'preflight','tools_executed':False,'engine_stop_performed':False}
    def save():
        (directory/'qualification.json').write_text(json.dumps(outcome,indent=2)+'\n')
    save()
    try:
        prepared,proof=prepare(profile,corpus,clients,prompt_tokens,output_tokens,require_unmodified,require_cache_fit)
        outcome['preflight']=proof;outcome['stage']='correctness';save()
        correctness=check(profile);(directory/'correctness.json').write_text(json.dumps(correctness,indent=2)+'\n')
        if not correctness['passed']:
            raise RuntimeError('Correctness check failed; no load test started')
        outcome['stage']='ramp';save()
        ramp=execute(profile,list(clients),profile['context_tokens'],ramp_prompt_tokens,ramp_output_tokens,
                     1,directory/'short-ramp')
        if not successful(ramp):
            raise RuntimeError('Ramp failed or memory floor crossed; no long test started')
        outcome['stage']='long';save()
        result=execute(profile,[max(clients)],profile['context_tokens'],prompt_tokens,output_tokens,
                       repeats,directory/'long',prepared,cache_mode,restart,history_fit='prefix')
        if not successful(result):
            raise RuntimeError('Long-history group failed or memory telemetry was unsafe')
        expected=1+repeats+int(restart)
        if len(result['rounds'])!=expected:
            raise RuntimeError('The requested rounds did not all complete')
        outcome.update(ok=True,stage='complete',rounds=expected)
    except Exception as error:
        outcome.update(error_type=type(error).__name__)
        # Do not put arbitrary exception text, URLs, or private bodies in the shareable summary.
    save()
    return outcome
