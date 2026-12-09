import sys
import tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import ROOT, require, sha
from latent_exit.analyze import analyze

if __name__=='__main__':
    for name in ('smoke','validation200'): analyze(ROOT/'latent_exit_runs'/name)
    out=ROOT/'latent_exit_results.tar.gz'
    require(not out.exists(),'Preserve existing export')
    with tarfile.open(out,'w:gz') as tar:
        for folder in ('latent_exit','latent_exit_runs'):
            for p in sorted((ROOT/folder).rglob('*')):
                if p.is_file() and p.suffix in ('.py','.md','.json','.jsonl','.csv','.sh'):
                    tar.add(p,arcname=p.relative_to(ROOT).as_posix())
    digest=sha(out)
    out.with_name(out.name+'.sha256').write_text(f'{digest}  {out.name}\n',encoding='ascii')
    print(digest,out)
    print('No weights included. Preserve B1 and shared_init on the server.')
