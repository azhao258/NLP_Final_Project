"""Small-model behavioral checks; no GPU training or official result overwrites."""
import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import ROOT, configuration, read_json, lr_scale, order_for, validate_state
from baseline_tuning.analyze import collect, paired
from baseline_tuning.train import make_optimizer, update, reconcile_log, save, rng_state, restore_rng
import torch
import common
from transformers import GPT2Config, GPT2LMHeadModel


def equal(a,b):
    if torch.is_tensor(a):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys() == b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a) == len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a == b


class ProtocolTests(unittest.TestCase):
    def test_configuration_and_order(self):
        baseline = read_json(ROOT / "e3/config.json")
        old_order = read_json(ROOT / "e3_runs/control_v2/sample_order.json")
        for variant in ("b1","b2"):
            cfg = configuration(variant, baseline)
            self.assertEqual([k for k in cfg if cfg[k] != baseline[k]], ["learning_rate"])
            self.assertEqual(order_for(cfg), old_order)
            for key, value in (("latent_steps",6),("weight_decay",.1),("epochs",4),("warmup_steps",3)):
                with self.assertRaises(ValueError):
                    configuration(variant, baseline, dict(cfg, **{key:value}))
        self.assertEqual(lr_scale(37),1)
        self.assertEqual(lr_scale(38),1)
        self.assertGreater(lr_scale(59),.9)
        self.assertEqual(lr_scale(750),0)

    def test_crash_tail_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"train_log.jsonl"
            p.write_text('{"update":1}\n{"update":2}\n{"update":',encoding="utf8")
            reconcile_log(p,1)
            self.assertEqual(p.read_text(),'{"update":1}\n')
            self.assertEqual(len(list(Path(tmp).glob('uncommitted*'))),1)
            with self.assertRaises(ValueError):
                reconcile_log(p,2)

    def test_historical_metrics_and_alignment(self):
        predictions = {}
        for name,directory,correct,strict in (("v1","control_diagnostics",6,6),("v2","control_v2_validation",7,2),("v3","control_v3_validation",5,5)):
            s,preds,_ = collect(ROOT / "e3_runs" / directory,name)
            self.assertEqual((s['correct'],s['strict_match'],s['valid_slots'],s['all_slots']),(correct,strict,478,1000))
            predictions[name] = preds
        pair = paired(predictions['v1'],predictions['v2'])
        self.assertEqual((len(pair['shared_correct']),len(pair['gained']),len(pair['lost'])),(3,4,3))
        with self.assertRaises(ValueError):
            paired(predictions['v1'],list(reversed(predictions['v2'])))

    def test_checkpoint_validation(self):
        cfg = configuration('b1',read_json(ROOT/'e3/config.json'))
        c = dict(config=cfg, initialization_sha256='abc', updates=60, pilot_updates=60)
        s = dict(config=cfg,contract=c,init_sha256='abc',updates=50,scheduler={'last_epoch':50},
                 optimizer={'param_groups':[dict(lr=cfg['learning_rate']*lr_scale(50),weight_decay=.01,betas=(.9,.999),eps=1e-8)]})
        validate_state(s,c)
        with self.assertRaises(ValueError): validate_state(s,c,formal=True)
        with self.assertRaises(ValueError): validate_state(s,dict(c,updates=750,pilot_updates=0))
        with self.assertRaises(ValueError): validate_state(dict(s,init_sha256='wrong'),c)
        with self.assertRaises(ValueError): validate_state(dict(s,scheduler={'last_epoch':49}),c)

    def test_tiny_v1_equivalence_and_exact_resume(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        cfg = configuration('b1',read_json(ROOT / 'e3/config.json'))
        cfg.update(projection_dim=16,lora_r=2)
        original = common.TrainingArguments
        def cpu_args(**kw):
            return original(**dict(kw,bf16=False,use_cpu=True))
        def tiny(*a,**kw):
            return GPT2LMHeadModel(GPT2Config(vocab_size=50257,n_embd=16,n_layer=1,n_head=2,n_positions=1024))
        with patch.object(common,'TrainingArguments',cpu_args), patch('src.model.AutoModelForCausalLM.from_pretrained',tiny):
            model = common.build(cfg).train()
            control = copy.deepcopy(model)
            opt,groups = make_optimizer(model,cfg)
            sched = torch.optim.lr_scheduler.LambdaLR(opt,lr_scale)
            old_opt = torch.optim.AdamW([p for p in control.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=.01)
            old_sched = torch.optim.lr_scheduler.LambdaLR(old_opt,lr_scale)
            self.assertEqual(len(groups),1)
            rows = common.read_rows(ROOT / 'e3/data/train.jsonl')
            before = {n:p.detach().clone() for n,p in model.named_parameters()}
            rng = rng_state()
            record = update(model,rows,[0,1],0,opt,sched,device='cpu')
            restore_rng(rng)
            # Independent literal v1 loop with same forward/RNG/accumulation.
            old_opt.zero_grad(set_to_none=True)
            losses = {}
            for i in [0,1]:
                out = control(**common.tensor_batch(rows[i],control,'cpu'),step=0,step_ratio=0.)
                (out['loss']/2).backward()
                for k in record['losses']: losses[k]=losses.get(k,0.)+float(out[k].detach())/2
            torch.nn.utils.clip_grad_norm_([p for p in control.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
            old_opt.step(); old_sched.step()
            self.assertEqual(record['losses'],losses)
            self.assertTrue(equal(model.state_dict(),control.state_dict()))
            self.assertTrue(equal(opt.state_dict(),old_opt.state_dict()))
            for prefix in ('codi.','prj.','decoder.'):
                self.assertTrue(any(not torch.equal(before[n],p) for n,p in model.named_parameters() if p.requires_grad and n.startswith(prefix)))
            self.assertTrue(all(torch.equal(before[n],p) for n,p in model.named_parameters() if not p.requires_grad))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'last.pt'
                save(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rng_state()))
                expected = update(model,rows,[2,3],1,opt,sched,device='cpu')
                expected_rng = torch.get_rng_state()
                restored = common.build(cfg).train()
                ropt,_ = make_optimizer(restored,cfg)
                rsched = torch.optim.lr_scheduler.LambdaLR(ropt,lr_scale)
                state = torch.load(path,map_location='cpu',weights_only=False)
                restored.load_state_dict(state['model'],strict=True)
                ropt.load_state_dict(state['optimizer']); rsched.load_state_dict(state['scheduler'])
                restore_rng(state['rng'])
                actual = update(restored,rows,[2,3],1,ropt,rsched,device='cpu')
                self.assertEqual(actual,expected)
                self.assertTrue(equal(model.state_dict(),restored.state_dict()))
                self.assertTrue(equal(opt.state_dict(),ropt.state_dict()))
                self.assertTrue(equal(sched.state_dict(),rsched.state_dict()))
                self.assertTrue(torch.equal(expected_rng,torch.get_rng_state()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
