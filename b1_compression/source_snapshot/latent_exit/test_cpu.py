import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import ROOT, preflight, read_json, read_rows, sha, write_json
from latent_exit.analyze import summarize, analyze


class ExitTests(unittest.TestCase):
    def test_selection_and_paired_churn(self):
        preflight()
        rows=[]
        for i,(a,b) in enumerate(((True,False),(False,True),(True,True))):
            outputs={}
            for k,c in (('4',a),('3',a),('2',b)):
                outputs[k]=dict(correct=c,seconds=[.1,.2,.3],answer_nll=1 if k=='4' else 2,
                    answer_tokens=5,prediction='1',stop_reason='eos')
            rows.append(dict(id=str(i),outputs=outputs))
        s=summarize(rows)
        self.assertEqual(s['2']['correct'],s['4']['correct'])
        self.assertEqual(s['2']['retained_ids'],['2'])
        self.assertEqual(s['2']['lost_ids'],['0'])
        self.assertEqual(s['2']['gained_ids'],['1'])
        self.assertEqual(s['2']['retention'],.5)
        self.assertEqual(s['2']['mean_nll_delta_vs4'],1)

    def test_report_roundtrip_and_tamper_rejection(self):
        rows=[]
        for i in range(6):
            outputs={k:dict(correct=i==0,seconds=[.1,.2,.3],answer_nll=1,
                answer_tokens=5,prediction='1',stop_reason='eos') for k in ('4','3','2')}
            rows.append(dict(id=str(i),answer='1',outputs=outputs))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            write_json(path/'config.json',dict(smoke=True,sample_ids=[r['id'] for r in rows]))
            (path/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
            write_json(path/'complete.json',dict(files={n:sha(path/n) for n in ('config.json','predictions.jsonl')}))
            self.assertEqual(analyze(path)['4']['correct'],1)
            self.assertTrue((path/'paired.csv').exists())
            with (path/'predictions.jsonl').open('a') as f: f.write('\n')
            with self.assertRaisesRegex(ValueError,'Raw export changed'): analyze(path)

    def test_tiny_model_exit_depth_nll_parity_and_no_updates(self):
        import torch
        sys.path.insert(0,str(ROOT/'e3'))
        import common
        from e5.p0_diagnose import reasoner_intervention
        from transformers import GPT2Config,GPT2LMHeadModel
        torch.set_num_threads(2); torch.manual_seed(11)
        cfg=read_json(ROOT/'e3/config.json'); cfg.update(projection_dim=16,lora_r=2)
        original=common.TrainingArguments
        def cpu_args(**kw): return original(**dict(kw,bf16=False,use_cpu=True))
        def tiny(*a,**kw):
            return GPT2LMHeadModel(GPT2Config(vocab_size=50257,n_embd=16,n_layer=1,n_head=2,n_positions=1024))
        with patch.object(common,'TrainingArguments',cpu_args),patch('src.model.AutoModelForCausalLM.from_pretrained',tiny):
            model=common.build(cfg).eval()
        before=copy.deepcopy(model.state_dict())
        row=read_rows(ROOT/'e3/data/validation.jsonl')[0]
        nll=[]
        with torch.inference_mode():
            for k in (4,3,2):
                inputs=[]
                def hook(module,args,kwargs): inputs.append(kwargs)
                handle=model.codi.register_forward_pre_hook(hook,with_kwargs=True)
                o=common.generate(model,row['question'],k,3)
                handle.remove()
                self.assertEqual(sum('inputs_embeds' in x for x in inputs),k)
                # Answer boundary moves with the actual latent budget.
                self.assertEqual(len(inputs),1+k+len(o['token_ids']))
                score=reasoner_intervention(model,row,k,3)
                self.assertEqual(o['token_ids'],score['token_ids'])
                self.assertTrue(__import__('math').isfinite(score['answer_nll']))
                nll.append(score['answer_nll'])
        self.assertGreater(len(set(nll)),1)
        self.assertTrue(all(torch.equal(t,before[n]) for n,t in model.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

if __name__=='__main__': unittest.main()
