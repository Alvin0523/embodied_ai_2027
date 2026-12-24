"""Discover one bounded LeRobot v3 dataset in the competition repository."""
import json, re, sys
from pathlib import Path

REPO = "sgeaichallenge/ecm2027_sim_data"

def candidates(paths):
    for path in paths:
        if not path.endswith("/meta/info.json"):
            continue
        root = path[:-len("/meta/info.json")]
        batches = re.findall(r"batch[ _-]*0*(\d+)(?!\d)", root.lower())
        if batches and set(batches) <= {"1","3","4"}:
            yield root

def schema(info):
    f = info["features"]
    return (str(info.get("codebase_version","")).startswith("v3")
            and info.get("fps")==30 and f.get("action",{}).get("shape")==[20]
            and f.get("observation.state",{}).get("shape")==[77]
            and sum(v["dtype"]=="video" for v in f.values())==3)

def fetch():
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    repo = HfApi().dataset_info(REPO, files_metadata=True)
    files = {f.rfilename:f.size for f in repo.siblings}
    opts = dict(repo_id=REPO, repo_type="dataset", revision=repo.sha, local_dir="pilot/data")
    roots = sorted(candidates(files))
    print("Revision",repo.sha,"candidate roots",roots[:10])
    for root in roots:
        names = [p for p in files if p.startswith(root+"/")]
        if any(files[p] is None for p in names) or sum(files[p] for p in names)>50*10**9:
            continue
        info = json.loads(Path(hf_hub_download(filename=root+"/meta/info.json",**opts)).read_text())
        if not schema(info):
            print("Unexpected schema",root,info.get("fps"),list(info.get("features",{})))
            continue
        print("Downloading",root,sum(files[p] for p in names)/1e9,"GB")
        snapshot_download(allow_patterns=names,max_workers=4,**opts)
        Path("pilot/root").write_text(str(Path("pilot/data",root).resolve()))
        Path("pilot/revision").write_text(repo.sha)
        return
    raise SystemExit("No matching batch 1/3/4 under 50 GB. Metadata paths: "+str([p for p in files if p.endswith("info.json")][:12]))

def validate(root):
    import numpy as np
    import pyarrow.parquet as pq
    import av
    root=Path(root)
    if not schema(json.loads((root/"meta/info.json").read_text())):
        raise ValueError("Incompatible schema")
    table=pq.ParquetFile(next((root/"data").rglob("*.parquet")))
    sample=next(table.iter_batches(batch_size=2048,columns=["observation.state","action"]))
    for key,width in [("observation.state",77),("action",20)]:
        x=np.asarray(sample.column(sample.schema.get_field_index(key)).to_pylist(),dtype=float)
        if x.shape!=(len(sample),width) or not np.isfinite(x).all() or np.ptp(x,axis=0).max()<1e-6:
            raise ValueError("Invalid or frozen "+key)
    cameras=sorted(p for p in (root/"videos").iterdir() if p.is_dir())
    if len(cameras)!=3:
        raise ValueError("Expected three camera folders")
    for camera in cameras:
        with av.open(str(next(camera.rglob("*.mp4")))) as video:
            frame=next(video.decode(video=0))
            print(camera.name,frame.width,frame.height)
    print("Sample passed",len(sample),"rows")

if __name__=="__main__":
    if len(sys.argv)==1:
        fetch()
    else:
        validate(sys.argv[1])
