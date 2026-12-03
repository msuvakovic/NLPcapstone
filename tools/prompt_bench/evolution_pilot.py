"""One-seed Gemma4 optimizer comparison with a persistent 4,000-attempt cap."""
import argparse
import importlib.metadata
import json
import platform
import sqlite3
import subprocess
import time
from pathlib import Path

import numpy as np

from core import BASE, Client, Evaluator, fingerprint, save_json
from evolution_data import SIZES, prepare, validate
from evolution_methods import (EVALUATIONS, METHODS, PROPOSALS, PROPOSAL_TOKENS,
    SKYDISCOVER_COMMIT, SKYDISCOVER_ROOT, SearchEvaluator, run_search)
from fresh_data import ROOT, examples
from improvement_pilot import immutable, metrics, paired_interval, read
from round_sweep import artifact, predictions

DEFAULT_OUTPUT = ROOT/'output/evolution_pilot_2026-10-17'
MAX_REQUESTS = 4000
SEARCH_SEED = 0


def dependency_metadata():
    revision = subprocess.check_output(['git', '-c', f'safe.directory={SKYDISCOVER_ROOT.as_posix()}',
        '-C', str(SKYDISCOVER_ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != SKYDISCOVER_COMMIT:
        raise ValueError('AdaEvolve checkout differs from the pinned revision')
    import gepa
    gepa_root = Path(gepa.__file__).parent
    version = importlib.metadata.version('gepa')
    if version != '0.1.4':
        raise ValueError('This pilot requires gepa==0.1.4')
    def tree_hash(root, suffixes):
        return fingerprint({str(p.relative_to(root)).replace('\\','/'):fingerprint(p.read_bytes().hex())
                            for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in suffixes})
    return dict(gepa_version=version, gepa_code_hash=tree_hash(gepa_root, {'.py'}),
        skydiscover_commit=revision,
        skydiscover_code_and_templates_hash=tree_hash(SKYDISCOVER_ROOT/'skydiscover', {'.py','.txt','.yaml','.json'}))


def configuration(args, manifest):
    files = ['core.py', 'data.py', 'protocol.py', 'fresh_data.py', 'round_data.py',
             'round_sweep.py', 'adaptive_search.py', 'improvement_pilot.py', 'methods.py',
             'evolution_data.py', 'evolution_methods.py', 'evolution_pilot.py']
    source = {f'tools/prompt_bench/{name}':ROOT/'tools/prompt_bench'/name for name in files}
    for name in ('optimizers/base.py', 'optimizers/evoprompt.py', 'prompts.py'):
        key = 'prompt_opt_harness/prompt_opt_harness/prompt_opt_harness/'+name
        source[key] = ROOT/key
    return dict(version=1, experiment='gepa-evoprompt-adaevolve-pilot', model=args.model,
        endpoint=args.endpoint.rstrip('/'), workers=4, seed=SEARCH_SEED, methods=list(METHODS),
        max_persistent_attempts=MAX_REQUESTS, evaluation_cap=EVALUATIONS, proposal_cap=PROPOSALS,
        sizes=SIZES, split_hash=manifest['split_hash'], exclusion_hash=manifest['exclusion_hash'],
        classification=dict(temperature=0.0, seed=12345, max_tokens=16),
        proposal=dict(temperature=0.7, seed='1000*search_seed+proposal_number', max_tokens=PROPOSAL_TOKENS),
        selection='full source selection accuracy; ties prefer base, then shorter, then first',
        confirmation='diagnostic only; no changes to winners or defaults',
        data_access='source training/selection only during search; all winners frozen before heldout access',
        python=platform.python_version(), numpy=np.__version__, dependencies=dependency_metadata(),
        code={name:fingerprint(path.read_text(encoding='utf-8')) for name,path in source.items()})


def lock(output, config):
    output.mkdir(parents=True, exist_ok=True)
    if not (output/'protocol.json').exists() and any(p.name != 'splits.json' for p in output.iterdir()):
        raise ValueError('Unbound files in new experiment directory')
    immutable(output/'protocol.json', config)
    pid = fingerprint(config)
    for folder in ('searches', 'confirmation_predictions', 'final_predictions'):
        for path in (output/folder).glob('*.json'):
            artifact(path, pid)
    if (output/'final_freeze.json').exists():
        load_freeze(output, pid)
    return pid


def validate_search(record, method, val):
    candidates, vectors = record['candidates'], record['vectors']
    if record['method'] != method or record['seed'] != SEARCH_SEED or BASE not in candidates:
        raise ValueError('Search identity/base mismatch')
    if len(candidates) != len(vectors) or any(len(v) != len(val) or any(x not in (0,1) for x in v) for v in vectors):
        raise ValueError('Incomplete validation vectors')
    index = max(range(len(candidates)), key=lambda i:(sum(vectors[i]), candidates[i] == BASE, -len(candidates[i]), -i))
    if record['selected'] != candidates[index] or record['validation_accuracy'] != sum(vectors[index])/len(val):
        raise ValueError('Incorrect source-only selection')
    cost = record['resources']
    if cost['unique_example_evaluations'] > EVALUATIONS or cost['proposal_calls'] > PROPOSALS:
        raise ValueError('Logical search cap exceeded')


def searches(client, output, manifest, pid):
    train, val = examples(manifest,'train'), examples(manifest,'validation')
    records = {}
    for method in METHODS:
        path = output/'searches'/f'{method}.json'
        if path.exists():
            result = artifact(path,pid)
        else:
            print('START', method, flush=True)
            start = time.perf_counter()
            ev = SearchEvaluator(client,train+val,budget=EVALUATIONS,proposal_limit=PROPOSALS,seed=SEARCH_SEED)
            result = run_search(ev, train, val, method, SEARCH_SEED, output/method)
            result['wall_seconds'] = time.perf_counter()-start
            validate_search(result,method,val)
            artifact(path,pid,result)
            print('DONE', method, 'validation', result['validation_accuracy'], result['resources'],flush=True)
        validate_search(result,method,val)
        records[method] = result
    freeze = dict(selections={'base':BASE, **{k:r['selected'] for k,r in records.items()}},
        search_hashes={k:fingerprint(r) for k,r in records.items()})
    artifact(output/'final_freeze.json',pid,freeze)
    return freeze


def load_freeze(output,pid):
    freeze = artifact(output/'final_freeze.json',pid)
    if set(freeze['search_hashes']) != set(METHODS) or set(freeze['selections']) != {'base',*METHODS}:
        raise ValueError('Missing frozen method')
    if freeze['selections']['base'] != BASE:
        raise ValueError('Changed base')
    for method in METHODS:
        record = artifact(output/'searches'/f'{method}.json',pid)
        if fingerprint(record) != freeze['search_hashes'][method] or record['selected'] != freeze['selections'][method]:
            raise ValueError('Search changed after freezing')
    return freeze


def evaluate(client,output,manifest,pid):
    freeze = load_freeze(output,pid)
    for folder,names in [('confirmation_predictions',['confirmation']),
                         ('final_predictions',['source_test','amazon_test','tweets_test'])]:
        data = [e for name in names for e in examples(manifest,name)]
        for prompt in dict.fromkeys(freeze['selections'].values()):
            print('EVALUATE',folder,fingerprint(prompt)[:12],len(data),flush=True)
            predictions(client,output,folder,prompt,data,pid)


def report(output,manifest,pid):
    freeze = load_freeze(output,pid)
    final_data = [e for name in ('source_test','amazon_test','tweets_test') for e in examples(manifest,name)]
    # With saved files, this helper validates identities/scoring without making requests.
    all_rows = {p:predictions(None,output,'final_predictions',p,final_data,pid)
                for p in dict.fromkeys(freeze['selections'].values())}
    base = all_rows[BASE]
    summary = {}
    for method,prompt in freeze['selections'].items():
        rows = all_rows[prompt]
        confirmation = predictions(None,output,'confirmation_predictions',prompt,
                                   examples(manifest,'confirmation'),pid)
        record = dict(prompt_id=fingerprint(prompt), prompt_words=len(prompt.split()), **metrics(rows),
            confirmation_accuracy=sum(r['correct'] for r in confirmation)/len(confirmation),
            ood_delta_ci95=paired_interval(rows,base))
        record['ood_delta'] = record['ood_accuracy']-metrics(base)['ood_accuracy']
        if method != 'base':
            search = artifact(output/'searches'/f'{method}.json',pid)
            validate_search(search,method,examples(manifest,'validation'))
            record.update(validation_accuracy=search['validation_accuracy'], search_resources=search['resources'],
                candidates=len(search['candidates']), stop_reason=search['stop_reason'])
        summary[method] = record
    save_json(output/'summary.json',dict(protocol_hash=pid,methods=summary))
    lines = ['# Gemma4 optimizer comparison', '',
        'One search seed per method on the same fresh partition. GEPA is official 0.1.4; '
        'EvoPrompt is the repository EvoPrompt-lite, not reference GA/DE; AdaEvolve is a '
        'prompt adapter using pinned SkyDiscover search components and a custom budgeted loop.', '',
        'Each search allows 768 distinct prompt/example evaluations and 24 proposals, including '
        'any AdaEvolve meta-guidance. Every method pays for common base training and selection scores. '
        'Shared classification cap 16; proposal cap 2048. Matching request caps does not match token costs.', '',
        'Fresh source train/selection/confirmation/final sizes: 64/64/64/64. Final Amazon/tweets: '
        '96 each. Source examples come from the SST-2 training pool, with at least 12 words. '
        'Previously logged normalized texts and shared eight-word spans are excluded. '
        'This cannot guarantee semantic independence, sentence-family separation or absence from pretraining.', '',
        'All winners freeze before confirmation and final evaluation. Confirmation is diagnostic '
        'only; final targets never guide optimization. The base remains the default.', '',
        '| Method | Source selection | Source confirmation | Final source | Amazon | Tweets | Mean OOD | Invalid |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method,r in summary.items():
        selection = f"{r['validation_accuracy']:.2%}" if method != 'base' else 'baseline'
        lines.append(f"| {method} | {selection} | {r['confirmation_accuracy']:.2%} | {r['sst2']['accuracy']:.2%} | "
                     f"{r['amazon']['accuracy']:.2%} | {r['tweets']['accuracy']:.2%} | {r['ood_accuracy']:.2%} | {r['invalid']} |")
    lines += ['', '| Method | Complete candidates | Search evaluations | Proposals | Search tokens | OOD delta pp and paired 95% interval |',
              '| --- | ---: | ---: | ---: | ---: | --- |']
    for method in METHODS:
        r=summary[method]; cost=r['search_resources']; lo,hi=r['ood_delta_ci95']
        lines.append(f"| {method} | {r['candidates']} | {cost['unique_example_evaluations']} | {cost['proposal_calls']} | "
            f"{cost['logical_input_tokens']+cost['logical_output_tokens']} | {r['ood_delta']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] |")
    lines += ['', 'Intervals are exploratory, conditional on one seed, and not adjusted for multiple comparisons. '
        'Identical prompts share predictions, not independent replications. Macro-F1 is in summary.json. '
        'Do not compare these percentages directly with older pilots using different samples. '
        'Short searches may never reach AdaEvolve migration/spawning thresholds. '
        'Cache reuse, execution order and provider load prevent latency or dollar-cost conclusions.', '',
        '[AdaEvolve source](https://github.com/skydiscover-ai/skydiscover/tree/'+SKYDISCOVER_COMMIT+')', '']
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    return summary


class ReplayClient:
    workers=1
    def __init__(self,path,config):
        self.db=sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True,check_same_thread=False)
        self.model,self.endpoint=config['model'],config['endpoint']
    def snapshot(self):
        return dict(actual_calls=0)
    def complete(self,prompt,*,temperature=0.,seed=12345,max_tokens=16):
        payload=dict(model=self.model,messages=[dict(role='user',content=prompt)],temperature=temperature,
                     seed=seed,max_tokens=max_tokens,stream=False)
        key=fingerprint(dict(endpoint=self.endpoint,payload=payload))
        row=self.db.execute('SELECT value FROM responses WHERE key=?',(key,)).fetchone()
        if row is None:
            raise ValueError('Missing exact response; audit cannot contact a model: '+key)
        return json.loads(row[0])


def audit(output,manifest,pid,config):
    client=ReplayClient(output/'requests.sqlite',config)
    try:
        train,val=examples(manifest,'train'),examples(manifest,'validation')
        for method in METHODS:
            saved=artifact(output/'searches'/f'{method}.json',pid)
            ev=SearchEvaluator(client,train+val,budget=EVALUATIONS,proposal_limit=PROPOSALS,seed=SEARCH_SEED)
            rebuilt=run_search(ev,train,val,method,SEARCH_SEED,ROOT/'tmp/evolution_audit'/method)
            for key in ('selected','candidates','vectors','validation_accuracy','resources','audit','stop_reason'):
                if rebuilt[key] != saved[key]:
                    raise ValueError(f'{method} search replay mismatch: {key}')
        for folder,names in [('confirmation_predictions',['confirmation']),
                             ('final_predictions',['source_test','amazon_test','tweets_test'])]:
            data=[e for name in names for e in examples(manifest,name)]
            for path in (output/folder).glob('*.json'):
                saved=artifact(path,pid)
                ev=Evaluator(client,data,budget=len(data))
                rows=ev.evaluate(saved['instruction'],data)
                if rows != [{k:r[k] for k in ('prediction','raw','correct','usage')} for r in saved['predictions']]:
                    raise ValueError('Held-out prediction replay mismatch')
        report(output,manifest,pid)
        count=client.db.execute('SELECT COUNT(*) FROM request_attempts').fetchone()[0]
        if count > MAX_REQUESTS:
            raise ValueError('Persistent request cap exceeded')
        cached=[json.loads(r[0]) for r in client.db.execute('SELECT value FROM responses')]
        result=dict(passed=True,protocol_hash=pid,model_calls=0,attempted_requests=count,cached_responses=len(cached),
            input_tokens=sum(r['usage'].get('prompt_tokens',0) for r in cached),
            output_tokens=sum(r['usage'].get('completion_tokens',0) for r in cached),
            returned_models=sorted({r['model'] for r in cached}),
            checks='all three searches and held-out predictions replayed; frozen selections, report and cap validated')
        save_json(output/'verification.json',result)
        return result
    finally:
        client.db.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--model',default='gemma4:31b-cloud')
    parser.add_argument('--endpoint',default='http://localhost:11434/v1')
    parser.add_argument('--stage',choices=['prepare','search','evaluate','report','audit','all'],default='prepare')
    args=parser.parse_args()
    if args.stage in ('evaluate','report','audit') and not (args.output/'protocol.json').exists():
        raise ValueError('Missing frozen protocol')
    if (args.output/'protocol.json').exists() and not (args.output/'splits.json').exists():
        raise ValueError('Missing frozen splits')
    manifest=prepare(args.output)
    config=configuration(args,manifest)
    pid=lock(args.output,config)
    if args.stage=='prepare':
        print('Prepared',pid,'sizes',SIZES,'maximum planned successful requests',3*(EVALUATIONS+PROPOSALS)+4*320)
        return
    if args.stage=='report':
        print(json.dumps(report(args.output,manifest,pid),indent=2)); return
    if args.stage=='audit':
        print(json.dumps(audit(args.output,manifest,pid,config),indent=2)); return
    client=Client(args.output/'requests.sqlite',model=args.model,endpoint=args.endpoint,workers=4,
                  max_actual_calls=MAX_REQUESTS,persist_attempts=True)
    try:
        if args.stage in ('search','all'): searches(client,args.output,manifest,pid)
        if args.stage in ('evaluate','all'): evaluate(client,args.output,manifest,pid)
        if args.stage=='all': report(args.output,manifest,pid)
    finally:
        save_json(args.output/'execution.json',dict(protocol_hash=pid,attempted_requests=client.attempted_requests(),
            cap=MAX_REQUESTS,last_session=client.snapshot()))
        client.db.close()


if __name__=='__main__':
    main()
