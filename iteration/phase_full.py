"""Single full-horizon engineering check of an existing policy, outside selection."""
import json, os, time
from pathlib import Path
from approach_confirm import build_policy,run,np
from heading_trace import Record
from live_model import atomic
from confirm_watch import stopped,deadline

ROOT=Path("out/recheck/phase-full")
def run_full():
    if not __debug__: raise RuntimeError("Safety checks require Python assertions")
    config=json.loads((ROOT/"plan.json").read_text())
    assert config["ticks"]==45000 and config["prefix"]==4 and config["rate"]==50
    assert config["stage"]=="guardedC68" and config["reference"]["approach"]=="fusion2"
    assert not stopped() and not (ROOT/"STOP").exists()
    assert time.time()<deadline
    dst=ROOT/os.environ["SLURM_JOB_ID"]
    dst.mkdir()
    atomic(dst/"plan.json",config)
    spec=config["reference"].copy()
    assert "scene_seed" not in spec
    m,step=build_policy(config["stage"],0,[spec])
    print("Loaded weights at",step,"steps. Starting full episode",flush=True)
    wrapped=Record(m)
    result=run(wrapped,dst/"run",4,45000,rate=50,local_scene_seed=config["scene_seed"])
    wrapped.save(dst/"robot.npz",4)
    cmd=np.concatenate([v[0] for v in m.trace])[:result["steps"]]
    np.savez(dst/"trace.npz",cmd=cmd,pose=np.stack([v[2] for v in m.trace]))
    events=next((dst/"run").glob("episodes/*/env_0000/episode_000000/events.jsonl"))
    score_file=events.with_name("score.json")
    if not score_file.exists():
        atomic(dst/"invalid.json",dict(reason="missing terminal episode score",result=result))
        raise RuntimeError("No terminal score")
    score=json.loads(score_file.read_text())
    assert len(cmd)==result["steps"]==score["episode_steps"]
    assert result['score']==score['process_score']
    hits={}; i=0
    with events.open() as stream:
        for line in stream:
            v=json.loads(line)
            if v.get("type")=="score_point": hits[v["point"]]=v["sim_time_s"]
            if v.get("type")=="action":
                assert np.allclose(cmd[i],v["values"],rtol=1e-5,atol=1e-5)
                i+=1
    assert i==len(cmd)
    reason=score.get("end_reason")
    terminal_success=reason in ("terminated","terminated_and_truncated") and result['terminated'] and result['score']==13
    full_budget=reason in ('truncated','terminated_and_truncated') and result['truncated'] and result['steps']==45000
    status="all points" if terminal_success else "time budget" if full_budget else "incomplete"
    info=dict(**result,end_reason=reason,status=status,valid=bool(terminal_success or full_budget),seed=config["scene_seed"],
              checkpoint_step=step,scores=hits,carry=m.carry_tick,release=m.release_tick,
              sponge_permit=m.finish.allow_tick,sponge_close=m.finish.close_tick,
              purpose="single engineering check, excluded from model selection",command_rows_checked=i)
    atomic(dst/"summary.json",info)
    print(info,flush=True)
    if not info["valid"]:raise RuntimeError("No verified time budget or successful termination")
if __name__=="__main__":run_full()
