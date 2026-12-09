import ast
import copy
import json
import tempfile
import unittest
from pathlib import Path
from latent_two.protocol import ROOT, read_json, configuration, order_for, lr_scale, validate_state
from latent_two.analyze import summarize, ARMS


class ProtocolTests(unittest.TestCase):
    def test_only_steps_change_and_full_sample_order(self):
        b1=read_json(ROOT/'baseline_next/frozen_b1.json')['training_contract']['config']
        cfg=configuration(b1)
        self.assertEqual({k for k in cfg if cfg[k]!=b1[k]},{'latent_steps'})
        for key,value in [('learning_rate',1e-3),('latent_steps',3),('epochs',2),('explain_loss_factor',0)]:
            with self.assertRaises(ValueError): configuration(b1,dict(cfg,**{key:value}))
        self.assertEqual(order_for(cfg),order_for(b1))
        order=order_for(cfg)
        self.assertEqual(len(order),750)
        for start in (0,250,500):
            self.assertEqual(sorted(i for g in order[start:start+250] for i in g),list(range(2000)))

    def test_resume_and_final_budget_reject_wrong_states(self):
        cfg=configuration(read_json(ROOT/'baseline_next/frozen_b1.json')['training_contract']['config'])
        contract=dict(config=cfg,initialization_sha256='original',pilot_updates=0,updates=750)
        def state(n):
            return dict(config=cfg,contract=contract,init_sha256='original',updates=n,
                scheduler={'last_epoch':n},optimizer={'param_groups':[dict(lr=cfg['learning_rate']*lr_scale(n),
                    weight_decay=.01,betas=(.9,.999),eps=1e-8)]})
        validate_state(state(750),contract,formal=True)
        for n in (2,50,250,749):
            validate_state(state(n),contract)
            with self.assertRaises(ValueError): validate_state(state(n),contract,formal=True)
        bad=state(2);bad['init_sha256']='trained_b1'
        with self.assertRaises(ValueError): validate_state(bad,contract)
        bad=state(2);bad['scheduler']['last_epoch']=0
        with self.assertRaises(ValueError): validate_state(bad,contract)

    def test_paired_churn_and_time_calculation(self):
        rows=[]
        for i,(b,e,t) in enumerate([(True,False,False),(False,True,True),(True,False,True)]):
            out={a:dict(correct=c,seconds=[x*3,x,x*2],answer_tokens=5,prediction='1',stop_reason='eos')
                 for a,c,x in zip(ARMS,(b,e,t),(.2,.1,.1))}
            rows.append(dict(id=str(i),outputs=out))
        s=summarize(rows)
        self.assertEqual(s['arms']['two_2']['correct'],2)
        self.assertEqual(s['arms']['two_2']['lost_ids'],['0'])
        self.assertEqual(s['arms']['two_2']['gained_ids'],['1'])
        self.assertEqual(s['arms']['two_2']['median_paired_speedup'],2)
        self.assertEqual(s['trained_vs_early_exit']['gained_ids'],['2'])

    def test_syntax_and_reused_update(self):
        for path in (ROOT/'latent_two').glob('*.py'): ast.parse(path.read_text(encoding='utf8'))
        tree=ast.parse((ROOT/'latent_two/train.py').read_text(encoding='utf8'))
        names={alias.name for node in tree.body if isinstance(node,ast.ImportFrom) and node.module=='baseline_tuning.train' for alias in node.names}
        self.assertTrue({'update','make_optimizer','validate','save','restore_rng'}.issubset(names))
        self.assertFalse(any(isinstance(n,ast.FunctionDef) and n.name=='update' for n in tree.body))

    def test_report_roundtrip_and_tamper_rejection(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from latent_two.analyze import analyze
        from latent_two.protocol import write_json,sha
        rows=[]
        for i in range(200):
            outputs={}
            for arm,n in zip(ARMS,(12,6,8)):
                prediction='1' if i<n else '2'
                outputs[arm]=dict(raw_output='The answer is: '+prediction,prediction=prediction,
                    correct=i<n,seconds=[.1,.2,.3],answer_tokens=5,stop_reason='eos')
            rows.append(dict(id=str(i),answer='1',outputs=outputs))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            write_json(path/'config.json',dict(sample_ids=[r['id'] for r in rows]))
            (path/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
            write_json(path/'complete.json',dict(status='complete',files={n:sha(path/n) for n in ('config.json','predictions.jsonl')}))
            with redirect_stdout(StringIO()): result=analyze(path)
            self.assertEqual(result['arms']['two_2']['correct'],8)
            self.assertEqual(len((path/'paired.csv').read_text().splitlines()),601)
            self.assertIn('does not establish',(path/'REPORT.md').read_text())
            with (path/'predictions.jsonl').open('a') as stream: stream.write('\n')
            with self.assertRaisesRegex(ValueError,'Raw file changed'): analyze(path)


if __name__=='__main__': unittest.main(verbosity=2)
