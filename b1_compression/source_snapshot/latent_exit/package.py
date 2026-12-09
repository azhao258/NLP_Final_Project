"""Package this new directory only; preserve all historical scripts and locks."""
from pathlib import Path
import sys
import tarfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import ROOT, preflight, read_json, sha, write_json

if __name__=='__main__':
    preflight()
    deps=dict(read_json(ROOT/'baseline_next/diagnostic_lock.json')['files'])
    for p in (ROOT/'latent_exit').glob('*.py'): deps[p.relative_to(ROOT).as_posix()]=sha(p)
    deps['baseline_next/diagnostic_lock.json']=sha(ROOT/'baseline_next/diagnostic_lock.json')
    write_json(ROOT/'latent_exit/lock.json',dict(files=deps))
    archive=ROOT/'latent_exit_upload.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted((ROOT/'latent_exit').iterdir()):
            if p.is_file() and p.suffix in ('.py','.md','.json','.sh'):
                tar.add(p,arcname=p.relative_to(ROOT).as_posix())
    digest=sha(archive)
    archive.with_name(archive.name+'.sha256').write_text(f'{digest}  {archive.name}\n',encoding='ascii')
    print(digest,archive)
