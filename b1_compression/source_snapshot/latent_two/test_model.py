"""Required server check: real upstream forward on tiny CPU GPT-2, no dataset training run."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from latent_two.protocol import ROOT, read_json, read_rows, configuration, lr_scale


def equal(a,b):
    import torch
    if torch.is_tensor(a): return torch.equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


class ModelTests(unittest.TestCase):
    def test_two_step_forward_strict_init_gradients_and_resume(self):
        import torch
        from transformers import GPT2Config,GPT2LMHeadModel
        from latent_two.train import make_optimizer,update,save,rng_state,restore_rng
        import common
        torch.set_num_threads(2);torch.manual_seed(11)
        b1=read_json(ROOT/'baseline_next/frozen_b1.json')['training_contract']['config']
        cfg=configuration(b1);cfg.update(projection_dim=16,lora_r=2)
        cfg4=dict(cfg,latent_steps=4)
        original=common.TrainingArguments
        def cpu_args(**kw): return original(**dict(kw,bf16=False,use_cpu=True))
        def tiny(*a,**kw): return GPT2LMHeadModel(GPT2Config(vocab_size=50257,n_embd=16,n_layer=1,n_head=2,n_positions=1024))
        with patch.object(common,'TrainingArguments',cpu_args),patch('src.model.AutoModelForCausalLM.from_pretrained',tiny):
            four=common.build(cfg4)
            model=common.build(cfg).train()
            model.load_state_dict(four.state_dict(),strict=True)
            self.assertTrue(equal(model.state_dict(),four.state_dict()))
            del four
            rows=read_rows(ROOT/'e3/data/train.jsonl')
            inputs=[]
            handle=model.codi.register_forward_pre_hook(lambda m,args,kw:inputs.append(kw),with_kwargs=True)
            result=model(**common.tensor_batch(rows[0],model,'cpu'),step=0,step_ratio=0)
            handle.remove()
            # Two one-token latent calls; answer embeddings have length >1.
            self.assertEqual(sum('inputs_embeds' in kw and kw['inputs_embeds'].shape[1]==1 for kw in inputs),2)
            self.assertEqual(len(common.targets(rows[0],model.tokenizer,2)),3)
            self.assertTrue(torch.isfinite(result['loss']).all())
            del result,inputs
            opt,_=make_optimizer(model,cfg);sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_scale)
            before={n:p.detach().clone() for n,p in model.named_parameters()}
            update(model,rows,list(range(8)),0,opt,sched,device='cpu')
            for prefix in ('codi.','prj.','decoder.'):
                self.assertTrue(any(not torch.equal(before[n],p) for n,p in model.named_parameters() if p.requires_grad and n.startswith(prefix)))
            self.assertTrue(all(torch.equal(before[n],p) for n,p in model.named_parameters() if not p.requires_grad))
            del before
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'last.pt'
                save(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rng_state()))
                expected=update(model,rows,list(range(8,16)),1,opt,sched,device='cpu')
                expected_rng=torch.get_rng_state()
                restored=common.build(cfg).train()
                ropt,_=make_optimizer(restored,cfg);rsched=torch.optim.lr_scheduler.LambdaLR(ropt,lr_scale)
                state=torch.load(path,map_location='cpu',weights_only=False)
                restored.load_state_dict(state['model'],strict=True)
                ropt.load_state_dict(state['optimizer']);rsched.load_state_dict(state['scheduler']);restore_rng(state['rng'])
                actual=update(restored,rows,list(range(8,16)),1,ropt,rsched,device='cpu')
                self.assertEqual(actual,expected)
                self.assertTrue(equal(model.state_dict(),restored.state_dict()))
                self.assertTrue(equal(opt.state_dict(),ropt.state_dict()))
                self.assertTrue(equal(sched.state_dict(),rsched.state_dict()))
                self.assertTrue(torch.equal(expected_rng,torch.get_rng_state()))


if __name__=='__main__': unittest.main(verbosity=2)
