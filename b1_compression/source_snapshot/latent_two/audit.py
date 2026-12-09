"""Audit the real tokenizer and unchanged upstream target grouping without peft."""
import ast
import collections
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from latent_two.protocol import ROOT, read_rows, write_json, require


def audit():
    import torch
    from transformers import AutoTokenizer
    tree=ast.parse((ROOT/'SIM-CoT/CODI/src/model.py').read_text(encoding='utf8'))
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_steps')
    namespace={'torch':torch}
    exec('from __future__ import annotations\n'+ast.unparse(function),namespace)
    get_steps=namespace['get_steps']
    tok=AutoTokenizer.from_pretrained(str(ROOT/'assets/gpt2'),local_files_only=True,use_fast=False)
    pad=50257; eos=tok.eos_token_id
    result={}
    for split in ('train','validation'):
        rows=read_rows(ROOT/f'e3/data/{split}.jsonl')
        counts=collections.Counter(); changed=0; max_last=0
        for r in rows:
            ref=tok.encode(r['question'].strip())+tok.encode(r['cot'].strip())+tok.encode('The answer is: '+str(r['answer']).strip())+[eos]
            kw=dict(start_ids=(16791,9959),end_id=4211,eot_id=eos,pad_id=pad,stop_ids=(eos,pad))
            four=get_steps([ref],5,**kw)[0]; two=get_steps([ref],3,**kw)[0]
            raw=get_steps([ref],len(ref)+1,**kw)[0]
            counts[sum(s!=[pad] for s in raw)]+=1
            flatten=lambda slots:[v for s in slots if s!=[pad] for v in s if v!=eos]
            require(flatten(two)==flatten(four)==flatten(raw),'Equation content lost by grouping')
            require(len(two)==3 and len(four)==5,'Wrong number of target slots')
            changed += two!=four[:3]
            max_last=max(max_last,len(two[-1]))
        result[split]=dict(n=len(rows),reference_equation_count_histogram=dict(sorted(counts.items())),
            changed_grouping_rows=changed,all_equation_content_preserved=True,max_two_step_last_slot_tokens=max_last)
    return result


if __name__=='__main__':
    result=audit()
    write_json(ROOT/'latent_two/target_audit.json',result)
    print(result)
