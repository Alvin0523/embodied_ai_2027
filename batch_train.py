import sys,json,tempfile
from pathlib import Path
from pilot_data import candidates, REPO, validate
base=Path("pilot/data").resolve()
dest=Path("pilot/batch1_16").resolve()

def fetch():
    from huggingface_hub import HfApi,snapshot_download
    rev=Path("pilot/revision").read_text().strip()
    files=HfApi().list_repo_files(REPO,revision=rev,repo_type="dataset")
    roots=sorted(p for p in candidates(files) if "/batch1/" in p)[:16]
    if len(roots)!=16:
        raise ValueError("Expected 16 episode directories")
    snapshot_download(repo_id=REPO,revision=rev,repo_type="dataset",local_dir=base,
                      allow_patterns=[p+"/*" for p in roots],max_workers=4)
    Path("pilot/selection").write_text("\n".join(roots))

def merge(roots,target):
    from lerobot.datasets.aggregate import aggregate_datasets
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out=Path(tmp)/"merged"
        aggregate_datasets([f"local/demo{i}" for i in range(len(roots))],"local/ecm27",roots,out,
                           concatenate_videos=False,concatenate_data=False)
        info=json.loads((out/"meta/info.json").read_text())
        print(info["total_episodes"],info["total_frames"])
        if info["total_episodes"]!=len(roots):
            raise ValueError("Episode count mismatch")
        validate(out)
        out.rename(target)

if __name__=="__main__":
    if sys.argv[1]=="fetch":
        fetch()
    elif not dest.exists():
        roots=[base/r for r in Path("pilot/selection").read_text().splitlines()]
        for r in roots:
            validate(r)
        merge(roots,dest)
