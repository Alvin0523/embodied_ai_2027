"""Private, CPU-only GalBot reports. Never submit jobs or change the training deadline."""
import datetime as dt
import fcntl
import json
from pathlib import Path
import time
import traceback
import hourly_status as h

h.BASE = "GalBot-verified"
STEM = h.O / h.BASE
HISTORY = h.O / "verified-hours"
END = dt.datetime(2026,12,31,tzinfo=h.zone).timestamp()
REVIEW = Path("out/recheck/packing-loop/REVIEW")
PREFIXES = ("pack-", "ct-check-guardedC", "ct-shared-start", "wipe-", "tray-",
            "aim-train", "carry-fit", "galbot-", "ecm-phase-", "ecm-full-")

def update():
    data = h.load_rows()
    queue = h.queue()
    now = time.time()
    d = dt.datetime.fromtimestamp(now,h.zone)
    jobs = [j for j in queue if j[1].startswith(PREFIXES)]
    running = sum(j[-1] for j in jobs if j[2]=="RUNNING")
    waiting = sum(j[2]=="PENDING" and "JobHeldUser" not in j[4] for j in jobs)
    account = sum(j[-1] for j in queue if j[2]=="RUNNING")
    previews = [v for v in data if not v["complete"] and v["batch"] >= "C14"]
    last = max(previews, key=lambda v:v["ts"])
    batch = last["batch"]
    recent = [v for v in previews if now-3600 < v["ts"] <= now]
    rows = [["Autonomous","Trials","Lid","Carry","Lost","Release","Packed","Hold?"],
            ["Last 60 minutes", *h.stats(recent)],
            [batch + " results", *h.stats([v for v in previews if v["batch"]==batch])],
            ["Since C14", *h.stats(previews)]]
    status = f"{running} tracked GPUs, {waiting} queued, {account} account GPUs"
    if REVIEW.exists():
        status += "  /  C-series paused for review"
    elif not jobs:
        status += "  /  No tracked jobs"
    when = lambda t: dt.datetime.fromtimestamp(t,h.zone).strftime("%d %b %H:%M SGT")
    candidates = sorted([v for v in previews if h.packed(v) and not v.get("premature_sponge")],key=lambda v:v["ts"],reverse=True)
    clip = None
    caption = "No confirmed placement video available"
    for v in candidates:
        clipfile = h.O / f"GalBot-{v['stage']}-{v['k']}.mp4"
        if clipfile.is_file() and clipfile.stat().st_size:
            clip = clipfile.name
            caption = f"{v['batch']}-{v['k']}  /  packed  /  {when(v['ts'])}  /  " + ("past hour" if v in recent else "earlier footage")
            break
    h.render(rows, when(now), status, caption)
    text = ["# GalBot autonomous previews","",when(now)+" · "+status,"",
            "Latest completed preview at "+when(last["ts"])+". Each row is a separate view of the same results.",""]
    for i,row in enumerate(rows):
        text.append("| "+" | ".join(map(str,row))+" |")
        if i==0:text.append("|---|---|---|---|---|---|---|---|")
    text += ["", "Packing requires a point after release. Hold counts sustained sponge-grip candidates. Assisted trials and full benchmarks are excluded.",
             "", f"Early permissions in the last hour: {sum(bool(v.get('premature') or v.get('premature_sponge')) for v in recent)}.",
             "", f"[{caption}]({clip})" if clip else caption, "",
             "[Dec 30 plan](GalBot-Dec30-architecture.md) · [Decision log](../log.md) · [Hourly snapshots](verified-hours/)"]
    summary = dict(updated=when(now), unix_time=now, activity=status, table=rows, latest=when(last["ts"]), source=clip, clip=caption,
                   tracked_jobs=jobs, account_running=account, unclassified_jobs=[j[0] for j in queue if j not in jobs and j[2]=="RUNNING"])
    h.atomic(STEM.with_suffix(".json"),json.dumps(summary,indent=2))
    h.atomic(STEM.with_suffix(".md"),"\n".join(text)+"\n")
    if d.minute == 30:
        k = d.strftime("%Y%m%d-%H")
        for suffix in (".json",".png"):
            h.atomic(HISTORY/(k+suffix),STEM.with_suffix(suffix).read_bytes())
    print(when(now),status,rows[1],caption,flush=True)

if __name__ == "__main__":
    HISTORY.mkdir(exist_ok=True)
    with open(h.F/"verified-reports.lock","a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()<END and not (h.F/"STOP-VERIFIED-REPORTS").exists():
            try:
                update()
            except Exception:
                traceback.print_exc()
            time.sleep(max(3, 61-time.time()%60))
