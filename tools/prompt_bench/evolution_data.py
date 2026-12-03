"""Fresh, balanced data for the three-optimizer pilot; no model-based filtering."""
import random
from dataclasses import asdict
from pathlib import Path

from core import Example, fingerprint, save_json
from data import read_arrow
from fresh_data import ROOT, collect_exclusions, normalized
from improvement_pilot import read
from protocol import validate_splits_manifest
from round_data import spans

SIZES = dict(train=64, validation=64, confirmation=64, source_test=64,
             amazon_test=96, tweets_test=96)
SEED = 10172026


def validate(manifest):
    validate_splits_manifest(manifest)
    if manifest['sizes'] != SIZES or manifest['seed'] != SEED:
        raise ValueError('Evolution pilot split configuration changed')
    if fingerprint(manifest['excluded_texts']) != manifest['exclusion_hash']:
        raise ValueError('Changed exclusions')
    if set(manifest['splits']) != set(SIZES):
        raise ValueError('Wrong split names')
    seen = set(manifest['excluded_texts'])
    used_spans = set().union(*(spans(text) for text in seen))
    for name, rows in manifest['splits'].items():
        domain = name.split('_')[0] if name in ('amazon_test', 'tweets_test') else 'sst2'
        if len(rows) != SIZES[name] or sum(r['label'] == 'Positive' for r in rows) != len(rows)//2:
            raise ValueError('Incorrect size or label balance')
        for row in rows:
            text = normalized(row['text'])
            if row['domain'] != domain or row['split'] != name:
                raise ValueError('Incorrect domain/split')
            if domain == 'sst2' and len(text.split()) < 12:
                raise ValueError('Short source fragment')
            if text in seen or spans(text) & used_spans:
                raise ValueError('Previously exposed or overlapping text/span')
            seen.add(text)
            used_spans.update(spans(text))


def prepare(output):
    path = Path(output)/'splits.json'
    if path.exists():
        manifest = read(path)
        validate(manifest)
        return manifest
    paths = [p for p in (ROOT/'output').glob('*/splits.json') if p.resolve() != path.resolve()]
    for folder in ('prompt_opt_harness/logs', 'prompt_opt_harness/prompt_opt_harness/logs',
                   'prompt_opt_harness/prompt_opt_harness/prompt_opt_harness/logs'):
        paths.extend((ROOT/folder).glob('*.json'))
    excluded, provenance = collect_exclusions(paths)
    frozen = sorted(excluded)
    used_spans = set().union(*(spans(text) for text in excluded))
    cache = Path.home()/'.cache/huggingface/datasets'
    def locate(folder, filename, config=None):
        found = [p for p in (cache/folder).rglob(filename) if config is None or config in p.parts]
        if len(found) != 1:
            raise ValueError('Missing or ambiguous cached dataset: ' + folder)
        return found[0]
    sources = dict(sst2=locate('nyu-mll___glue', 'glue-train.arrow', 'sst2'),
                   amazon=locate('fancyzhx___amazon_polarity', 'amazon_polarity-test.arrow'),
                   tweets=locate('cardiffnlp___tweet_eval', 'tweet_eval-test.arrow', 'sentiment'))
    tables = {key: read_arrow(value) for key, value in sources.items()}
    splits = {}
    for offset, (name, size) in enumerate(SIZES.items()):
        domain = name.split('_')[0] if name in ('amazon_test', 'tweets_test') else 'sst2'
        table = tables[domain]
        indices = list(range(table.num_rows))
        random.Random(SEED+offset).shuffle(indices)
        quotas = dict(Positive=size//2, Negative=size//2)
        rows = []
        for index in indices:
            labels = {0:'Negative', 2:'Positive'} if domain == 'tweets' else {0:'Negative', 1:'Positive'}
            label = labels.get(table['label'][index].as_py())
            if not quotas.get(label):
                continue
            field = dict(sst2='sentence', amazon='content', tweets='text')[domain]
            text = table[field][index].as_py().strip()
            if domain == 'amazon':
                text = text[:500]
            norm, shared = normalized(text), spans(text)
            if not norm or (domain == 'sst2' and len(norm.split()) < 12):
                continue
            if norm in excluded or shared & used_spans:
                continue
            excluded.add(norm)
            used_spans.update(shared)
            rows.append(asdict(Example(f'{domain}:evolution:{name}:{index}', text, label, domain, name)))
            quotas[label] -= 1
            if not any(quotas.values()):
                break
        if any(quotas.values()):
            raise ValueError('Insufficient fresh examples: ' + name)
        splits[name] = rows
    manifest = dict(seed=SEED, sizes=SIZES, splits=splits, split_hash=fingerprint(splits),
        excluded_texts=frozen, exclusion_hash=fingerprint(frozen), exclusion_sources=provenance,
        source_files={k:str(v) for k,v in sources.items()},
        source_sampling='SST-2 official training pool, minimum 12 words; not official validation',
        overlap_rule='normalized exact text or any shared contiguous eight-word span')
    validate(manifest)
    save_json(path, manifest)
    return manifest
