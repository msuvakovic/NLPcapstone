"""Offline guards and actual-library smoke tests for the optimizer comparison."""
import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core import BASE, BudgetExceeded, Example, fingerprint
from evolution_data import SIZES, SEED, validate
from evolution_methods import METHODS, SearchEvaluator, run_search
from evolution_pilot import (ReplayClient, artifact, evaluate, load_freeze, lock,
                             report, searches, validate_search)


class FakeClient:
    workers=1
    def __init__(self):
        self.requests=[]
        self.proposals=0
    def snapshot(self):
        return dict(actual_calls=0)
    def complete(self,prompt,**options):
        self.requests.append((prompt,options))
        if '\n\nText:' in prompt and prompt.endswith('Answer with exactly one word: Positive or Negative.'):
            text=prompt.rsplit('\n\nText:',1)[1]
            answer='Negative' if 'negative example' in text else 'Positive'
        else:
            self.proposals+=1
            if '"ideas"' in prompt:
                answer=json.dumps({'ideas':[dict(idea='Read the overall sentiment',description='Consider negation.',
                    what_to_optimize='accuracy',cautions='No memorization',approach_type='prompt')]})
            else:
                answer=f'```text\nClassify sentiment carefully. Candidate {self.proposals}.\n```'
        return dict(text=answer,usage=dict(prompt_tokens=10,completion_tokens=5),finish_reason='stop',model='fake')


def rows(split,n=4,domain='sst2'):
    return [Example(f'{split}:{i}',f'{"negative" if i%2 else "positive"} example {split} {i}',
                    'Negative' if i%2 else 'Positive',domain,split) for i in range(n)]


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch('urllib.request.urlopen',side_effect=AssertionError('Network forbidden')).start()
        patch('socket.socket.connect',side_effect=AssertionError('Network forbidden')).start()
        self.train,self.val=rows('train'),rows('validation')

    def test_actual_algorithms_are_repeatable_and_bounded(self):
        for method in METHODS:
            results=[]
            for _ in range(2):
                with tempfile.TemporaryDirectory() as folder:
                    client=FakeClient()
                    ev=SearchEvaluator(client,self.train+self.val,budget=100,proposal_limit=18,seed=0)
                    result=run_search(ev,self.train,self.val,method,0,Path(folder))
                    self.assertLessEqual(ev.eval_count,100)
                    self.assertLessEqual(ev.proposal_count,18)
                    self.assertEqual(result['selected'],BASE)
                    self.assertTrue(all(o['max_tokens']==2048 for p,o in client.requests if 'temperature' in o))
                    results.append({k:result[k] for k in ('candidates','vectors','selected','resources','audit')})
                    if method=='adaevolve':
                        self.assertTrue(result['detail']['events'])
                        self.assertTrue(any(e['kind']=='meta_guidance' for e in result['detail']['events']))
            self.assertEqual(results[0],results[1],method)

    def test_target_rows_rejected_before_requests(self):
        for method in METHODS:
            client=FakeClient()
            target=rows('validation',domain='amazon')
            ev=SearchEvaluator(client,self.train+target,budget=100)
            with self.assertRaises(ValueError):
                run_search(ev,self.train,target,method,0,Path('.'))
            self.assertEqual(client.requests,[])

    def test_each_algorithm_can_select_a_real_improvement(self):
        class ImprovingClient(FakeClient):
            def complete(self,prompt,**options):
                result=super().complete(prompt,**options)
                if prompt.startswith(BASE+'\n\nText:'):
                    result['text']='Negative' if result['text']=='Positive' else 'Positive'
                return result
        for method in METHODS:
            with tempfile.TemporaryDirectory() as folder:
                ev=SearchEvaluator(ImprovingClient(),self.train+self.val,budget=100,proposal_limit=10,seed=0)
                result=run_search(ev,self.train,self.val,method,0,Path(folder))
                self.assertNotEqual(result['selected'],BASE,method)
                self.assertEqual(result['validation_accuracy'],1,method)

    def test_fresh_manifest_rejects_prior_and_cross_split_overlap(self):
        splits={}
        for name,size in SIZES.items():
            domain=name.split('_')[0] if name in ('amazon_test','tweets_test') else 'sst2'
            splits[name]=[dict(id=f'{name}:{i}',text=' '.join([f'{name}-unique-{i}']*12),
                label='Positive' if i%2==0 else 'Negative',domain=domain,split=name) for i in range(size)]
        manifest=dict(splits=splits,split_hash=fingerprint(splits),seed=SEED,sizes=SIZES,
                      excluded_texts=[],exclusion_hash=fingerprint([]))
        validate(manifest)
        for prior in (False,True):
            changed=copy.deepcopy(manifest)
            text=changed['splits']['train'][0]['text']
            if prior:
                changed['excluded_texts']=[text]
                changed['exclusion_hash']=fingerprint([text])
            else:
                changed['splits']['validation'][0]['text']=text
                changed['split_hash']=fingerprint(changed['splits'])
            with self.assertRaises(ValueError): validate(changed)
        changed=copy.deepcopy(manifest)
        changed['splits']['validation'][0]['text']='prefix '+splits['train'][0]['text']+' suffix'
        changed['split_hash']=fingerprint(changed['splits'])
        with self.assertRaises(ValueError): validate(changed)

    def test_audit_cache_miss_cannot_contact_model(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'requests.sqlite'
            db=sqlite3.connect(path)
            db.execute('CREATE TABLE responses (key TEXT PRIMARY KEY,value TEXT)')
            db.close()
            client=ReplayClient(path,dict(model='fake',endpoint='http://unused'))
            try:
                with self.assertRaisesRegex(ValueError,'Missing exact response'):
                    client.complete('uncached')
            finally:
                client.db.close()

    def test_complete_batch_reservation(self):
        client=FakeClient()
        ev=SearchEvaluator(client,self.train+self.val,budget=7,proposal_limit=2)
        with self.assertRaises(BudgetExceeded):
            run_search(ev,self.train,self.val,'evoprompt',0,Path('.'))
        self.assertEqual(len(client.requests),4)

    def test_partial_candidates_cannot_win(self):
        record=dict(method='gepa',seed=0,candidates=[BASE,'partial'],vectors=[[1]*4,[1]*3],
            selected='partial',validation_accuracy=1,resources=dict(unique_example_evaluations=7,proposal_calls=1))
        with self.assertRaises(ValueError): validate_search(record,'gepa',self.val)

    def test_wrong_selection_or_exceeded_cap_rejected(self):
        record=dict(method='gepa',seed=0,candidates=[BASE,'other'],vectors=[[1]*4,[1]*4],
            selected='other',validation_accuracy=1,resources=dict(unique_example_evaluations=8,proposal_calls=1))
        with self.assertRaises(ValueError): validate_search(record,'gepa',self.val)
        record['selected']=BASE
        record['resources']['proposal_calls']=25
        with self.assertRaises(ValueError): validate_search(record,'gepa',self.val)

    def test_protocol_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)
            lock(output,{'model':'fake'})
            with self.assertRaises(ValueError): lock(output,{'model':'changed'})

    def test_missing_freeze_makes_no_heldout_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            client=FakeClient()
            with self.assertRaises(FileNotFoundError): evaluate(client,Path(folder),{},'test')
            self.assertEqual(client.requests,[])

    def test_search_freeze_tampering_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder); pid='test'
            results={}
            for method in METHODS:
                results[method]=dict(selected=BASE)
                artifact(output/'searches'/f'{method}.json',pid,results[method])
            freeze=dict(selections={'base':BASE,**{k:BASE for k in METHODS}},
                        search_hashes={k:fingerprint(v) for k,v in results.items()})
            artifact(output/'final_freeze.json',pid,freeze)
            self.assertEqual(load_freeze(output,pid),freeze)
            changed=dict(selected='tampered')
            (output/'searches/gepa.json').write_text(json.dumps(dict(protocol_hash=pid,
                data_hash=fingerprint(changed),data=changed)))
            with self.assertRaises(ValueError): load_freeze(output,pid)

    def test_full_fake_pipeline_and_resume(self):
        manifest={'splits':{name:[vars(e) for e in rows(name,4,
            name.split('_')[0] if name in ('amazon_test','tweets_test') else 'sst2')] for name in SIZES}}
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder); pid='test'; client=FakeClient()
            searches(client,output,manifest,pid)
            evaluate(client,output,manifest,pid)
            summary=report(output,manifest,pid)
            self.assertEqual(set(summary),{'base',*METHODS})
            self.assertTrue(all(r['ood_accuracy']==1 for r in summary.values()))
            count=len(client.requests)
            searches(client,output,manifest,pid)
            evaluate(client,output,manifest,pid)
            self.assertEqual(len(client.requests),count)


if __name__=='__main__':
    unittest.main()
