"""Export completed training metadata and validation; no weights or optimizer states."""
import sys
import tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from latent_two.protocol import ROOT,read_json,read_rows,require,sha,write_json
from latent_two.analyze import analyze


if __name__=='__main__':
    run=ROOT/'latent_two_runs'
    done=read_json(run/'two/complete.json')
    require(done['status']=='complete' and done['updates']==750,'Training incomplete')
    records=read_rows(run/'two/train_log.jsonl')
    require([r['update'] for r in records]==list(range(1,751)),'Training log incomplete')
    analyze(run/'validation200')
    archive=ROOT/'latent_two_results.tar.gz'
    require(not archive.exists(),'Preserve previous export')
    files=[]
    for folder in (ROOT/'latent_two',run):
        files.extend(p for p in sorted(folder.rglob('*')) if p.is_file() and
                     p.suffix in ('.py','.md','.json','.jsonl','.csv','.sh','.txt'))
    write_json(run/'export_manifest.json',dict(files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        checkpoint_sha256=sha(run/'two/last.pt'),weights_included=False))
    with tarfile.open(archive,'w:gz') as tar:
        for p in files+[run/'export_manifest.json']:
            tar.add(p,arcname=p.relative_to(ROOT).as_posix())
    digest=sha(archive)
    archive.with_name(archive.name+'.sha256').write_text(f'{digest}  {archive.name}\n',encoding='ascii')
    print(digest,archive)
    print('No weights included. Preserve original shared_init, B1, and latent_two_runs/two/last.pt on server.')
