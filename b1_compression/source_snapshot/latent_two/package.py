"""Package only the new experiment; never overwrite frozen B1 dependencies."""
import sys
import tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import ROOT,preflight,read_json,write_json,sha,require


if __name__=='__main__':
    preflight('b1')
    deps=dict(read_json(ROOT/'baseline_tuning/lock.json')['protected_files'])
    deps.update(read_json(ROOT/'baseline_next/frozen_b1.json')['training_contract']['source_sha256'])
    deps['baseline_next/frozen_b1.json']=sha(ROOT/'baseline_next/frozen_b1.json')
    files=[p for p in sorted((ROOT/'latent_two').iterdir()) if p.is_file() and p.suffix in ('.py','.md','.json','.sh')
           and p.name not in ('lock.json','local_checks.json','target_audit.json')]
    for p in files: deps[p.relative_to(ROOT).as_posix()]=sha(p)
    reference=ROOT/'server_backup_latent_exit_20261124/latent_exit_runs/validation200'
    if not reference.exists(): reference=ROOT/'latent_exit_runs/validation200'
    write_json(ROOT/'latent_two/lock.json',dict(files=deps,
        early_exit_sha256={name:sha(reference/name) for name in ('config.json','predictions.jsonl')}))
    archive=ROOT/'latent_two_upload.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted((ROOT/'latent_two').iterdir()):
            if p.is_file() and p.suffix in ('.py','.md','.json','.sh'):
                tar.add(p,arcname=p.relative_to(ROOT).as_posix())
    digest=sha(archive)
    archive.with_name(archive.name+'.sha256').write_text(f'{digest}  {archive.name}\n',encoding='ascii')
    print(digest,archive)
