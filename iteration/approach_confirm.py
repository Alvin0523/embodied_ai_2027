"""Confirm on new resets, leaving both training examples and scoring signals out of policy inputs."""
from approach_tracking import Tracking,Path,os,np,sys,json,atomic,torch,run,R,summarize
S=R/'confirm'
def build_policy(stage,k,specs):
    """Load the selected controller without setting a scene or starting a run."""
    spec=specs[k]
    model=spec['model']
    if spec.get('fit'):
        path=Path(spec['fit'])
        assert path.parent in (S/'fit',S/'hfit') and spec['hide']
    else:path=Path('out/transfer/models')/str(model)
    step=json.loads((path/'ready.json').read_text())['step']
    if stage.startswith('guarded'):
        if 'carry_pair' in spec:
            if 'pack_mode' in spec:
                from packing_live import TestedPlacement as Guarded
            else:
                from carry_policy import Placement as Guarded
        else:from guarded_pickup import Guarded
        m=Guarded(0,step,checkpoint_dir=path)
    elif stage in ('lidonly','lidmean','lidhold'):
        from opening_trial import OpeningTrial
        m=OpeningTrial(0,step,checkpoint_dir=path)
    elif stage=='inside':
        from inside_eval import InsidePolicy
        m=InsidePolicy(0,step,checkpoint_dir=path)
    elif stage in ('front','handoff'):
        from front_eval import FrontPolicy
        m=FrontPolicy(0,step,checkpoint_dir=path)
    elif path.parent==S/'hfit':
        from history_eval import HistoryPolicy
        assert spec.get('stride',4)==4
        m=HistoryPolicy(0,step,checkpoint_dir=path)
    else:m=Tracking(0,step,checkpoint_dir=path)
    if stage in ('lidmean','lidhold'):m.average_transition=True
    m.check()
    m.hide=spec['hide']
    if stage in ('front','inside','handoff','lidonly','lidmean','lidhold'):m.enable(spec['approach'])
    if stage.startswith('guarded'):
        assert spec.get('stride',4)==4
        m.enable(spec['approach'],spec['pickup'],spec.get('settled',False))
        if 'aim' in spec:
            if spec['aim'] in ('mv-direct','mv-paired'):
                # The full reset trial has no prefix or fixture. The live lid and
                # wrist interlocks stay in control of phase entry and closure.
                from mv_pick import pickup
                assert spec.get('settled') and spec.get('extra_lid')
                if spec.get('enable_next'):
                    if 'pack_mode' in spec:
                        assert stage.startswith('guardedC') and 57<=int(stage[8:])<=88
                        assert spec['pack_mode'] in ('original','settle','center','fine')
                        assert spec['approach'] in ('fusion2','motion0') and spec['aim']=='mv-direct'
                        if 'track_rule' in spec:
                            assert 66<=int(stage[8:])<=88 and spec['track_rule'] in ('continuous','observe')
                            assert spec['limit']==3800 and spec['pack_mode']=='original'
                            assert spec['sponge_followup'] in ('standard','confirm','servo')
                        else:assert spec['limit']==2900
                        assert spec['use_descent'] and spec['center_drive']
                        assert not spec['pickup_correction'] and spec['quiet_views']>=10
                        assert all(v['enable_next'] and v['settled'] and v['extra_lid'] for v in specs)
                        m.pack_mode=spec['pack_mode']
                    elif stage in ('guardedC55','guardedC56'):
                        assert len(specs)==16 and spec['approach']=='motion0'
                        assert spec['aim']==('mv-direct' if k<8 else 'mv-paired')
                        assert dict(specs[k%8],aim='mv-paired')==specs[k%8+8]
                    elif stage=='guardedC54':
                        # New scenes with the C53 direct pickup. Only the opener differs.
                        assert len(specs)==16 and spec['aim']=='mv-direct'
                        assert spec['approach']==('fusion2' if k<8 else 'motion0')
                        assert dict(specs[k%8],approach='motion0')==specs[k%8+8]
                    elif stage=='guardedC53':
                        # Only the pickup training condition varies within each pair.
                        assert len(specs)==16 and spec['approach']=='fusion2'
                        assert spec['aim']==('mv-direct' if k<8 else 'mv-paired')
                        assert dict(specs[k%8],aim='mv-paired')==specs[k%8+8]
                    else:
                        assert stage in ('guardedC42','guardedC51') and spec['aim']=='mv-paired'
                    if stage in ('guardedC51','guardedC53','guardedC54','guardedC55','guardedC56'):
                        assert spec['approach'] in ('fusion2','motion0') and spec['limit']==2900
                        assert spec['use_descent'] and spec['center_drive'] and not spec['pickup_correction']
                    assert spec.get('sponge_validated') is True and spec.get('sponge_method')=='aligned-central'
                    assert spec.get('rim_control') and spec.get('finish_pair')==3 and spec.get('drop_guard')
                m.wrist=pickup(spec['aim'].split('-')[1])
            else:
                from aim_policy import Focused
                m.wrist=Focused(m.wrist,spec['aim'])
        if spec.get('pickup_correction'):
            from aim_policy import PickupCorrection
            assert spec['aim']=='veto'
            m.wrist.feedback=PickupCorrection()
        if spec.get('extra_lid'):
            from additional_lid import MoreViews
            assert spec['settled'] and spec['quiet_views']>=10
            m.guard=MoreViews()
        if 'quiet_views' in spec:
            assert spec['settled'] and spec['quiet_views']>=10
            m.guard.min_quiet=spec['quiet_views']
            m.guard.min_mean=spec.get('min_mean',0.)
            spec['terminal_motion_cap']=m.guard.motion_cap
        if 'carry_pair' in spec:
            # Preserve the original gate for repeat runs of the initial comparisons.
            legacy=stage in ('guardedC01','guardedC02','guardedC03')
            spec.setdefault('max_closure',1.72 if legacy else 1.66)
            spec.setdefault('min_rise',.105 if legacy else .080)
            m.configure(spec['carry_pair'],spec['max_closure'],spec['min_rise'],spec.get('event_study',False))
        if spec.get('drop_guard'):
            from pack_gate import Release
            m.drop_gate=Release()
        if 'finish_pair' in spec:
            assert spec.get('drop_guard')
            from finish_policy import Specialist
            m.finish=Specialist(spec['finish_pair'])
            m.finish.enable_next=spec['enable_next']
            m.use_descent=spec['use_descent']
        if spec.get('rim_control'):
            from rim_follow import VisualFinish,RimRelease
            assert spec['drop_guard'] and spec['finish_pair']==3
            if spec['enable_next']:
                assert spec.get('sponge_method') in ('aligned-central','aligned-wide','mean-central','mean-wide')
                assert spec.get('sponge_validated') is True
                from sponge_follow import Sponge
                from seat_guard import Seated
                align,drive=spec['sponge_method'].split('-')
                m.finish.seat=Seated()
                m.finish.sponge=Sponge(align=='aligned',drive=='central')
                if 'track_rule' in spec:
                    from packing_continuity import ContinuousSeat
                    m.finish.seat=ContinuousSeat(spec['track_rule']=='observe')
                    m.finish.sponge.confirm_wrist=spec['sponge_followup'] in ('confirm','servo')
                    if spec['sponge_followup']=='servo':
                        m.finish.sponge.servo=np.load('out/finish/sponge-servo.npz')['fit']
                        m.finish.sponge.corrections=[]
            m.drop_gate=RimRelease()
            m.rim=VisualFinish(spec['center_drive'],spec['upper_drop'])
    return m,step

def main(stage,k):
    if any((Path(r)/'STOP').exists() for r in [R,'out/joint-pilot','out/joint-drive','out/transfer']):return
    specs=json.loads((S/(stage+'.json')).read_text())
    spec=specs[k]
    m,step=build_policy(stage,k,specs)
    dest=S/stage/f"{k}-{os.environ['SLURM_JOB_ID']}"
    if dest.exists() and int(os.environ.get('SLURM_RESTART_COUNT',0))>0:
        assert not (dest/'summary.json').exists()
        dest=dest.with_name(dest.name+'-restart'+os.environ['SLURM_RESTART_COUNT'])
    dest.mkdir()
    limit=spec['limit']
    stride=spec.get('stride',4)
    if stride!=4:
        assert stride in (2,8)
        class Capture:
            blocks=[]
            def predict(self,obs):
                out=m.predict(obs)
                self.blocks.append(out[:stride].copy())
                return out
        policy=Capture()
    else:policy=m
    from heading_trace import Record
    observed=Record(policy)
    res=run(observed,dest/'run',stride,limit,rate=50,local_scene_seed=spec.get('scene_seed'))
    observed.save(dest/'robot.npz',stride)
    cmd=np.concatenate([v[0] for v in m.trace] if stride==4 else policy.blocks)[:res['steps']]
    assert len(cmd)==res['steps'] and (len(cmd)==limit or res['complete'])
    np.savez(dest/'trace.npz',cmd=cmd,pose=np.stack([v[2] for v in m.trace]))
    e=next(dest.rglob('episode_000000/events.jsonl'))
    hits={x['point']:x['sim_time_s'] for x in map(json.loads,e.open()) if x.get('type')=='score_point'}
    close=cmd[:,15]<0
    info=dict(**spec,stage=stage,step=step,k=k,steps=len(cmd),complete=res['complete'],score=res['score'],first_close=int(np.flatnonzero(close)[0]) if close.any() else None,early_closed=int(close[:350].sum()),scores=hits,issued=summarize(cmd[:60]))
    if stage=='inside':np.save(dest/'phase.npy',np.array(m.phase_log))
    if stage.startswith('guarded') or stage in ('front','inside','handoff','lidonly','lidmean','lidhold'):
        from heading_audit import measure
        info.update(transfer=m.transfer,heading=measure(dest),max_readiness=max(m.probs))
    if stage in ('lidonly','lidmean','lidhold'):
        assert not close.any()
        info.update(right_close_blocked=m.veto_count,lid_training=m.spec['info'])
        np.save(dest/'transition.npy',np.asarray(m.transition))
    if stage.startswith('guarded'):
        np.save(dest/'transition.npy',np.asarray(m.transition))
        if m.alignment is not None:np.save(dest/'alignment.npy',m.alignment.scores)
        if spec['approach']=='retrieve':
            info['retrieval_used']=bool(m.alignment.fallback)
            np.save(dest/'retrieval.npy',np.array([m.alignment.a,m.alignment.b]))
        if spec.get('settled'):
            np.save(dest/'lid-motion.npy',np.array(m.guard.log))
            if spec.get('extra_lid'):
                np.save(dest/'additional.npy',np.array(m.guard.audit))
            info['lid_training']=m.spec['info']
            if getattr(m,'spatial',None) is not None:
                info['lid_training']=m.spatial.info
                np.save(dest/'landmarks.npy',np.asarray(m.spatial.log))
        log=np.asarray(m.guard_log)
        np.save(dest/'guard.npy',log)
        mask=np.repeat(log[:,2]>0,4)[:len(cmd)]
        start_grip=close & ~np.r_[False,close[:-1]]
        second=np.zeros(len(cmd),dtype=bool)
        if 'aim' in spec:
            hist=np.asarray(m.wrist.log,dtype=float).reshape(-1,6)
            assert len(hist)==int((log[:,2]>0).sum())
            np.save(dest/'aim.npy',hist)
            if spec.get('pickup_correction'):
                np.save(dest/'pickup-correction.npy',np.asarray(m.wrist.feedback.log))
            info['aim_vetoes']=int(((hist[:,4]>0)&(hist[:,5]==0)).sum())
        if 'finish_pair' in spec:
            permit=m.finish.allow_tick
            sponge=m.finish.close_tick
            if permit is not None:
                assert m.release_tick is not None and permit>=m.release_tick+48
                second[permit:]=True
            starts=np.flatnonzero(second & start_grip).tolist()
            assert starts==([] if sponge is None else [sponge])
            info.update(sponge_permit=permit,sponge_close=sponge,
                        premature_sponge=permit is not None and permit/50<hits.get('3_part_in_box_stable',float('inf')))
            np.save(dest/'finish.npy',np.asarray(m.finish.log))
        assert not start_grip[~(mask|second)].any()
        if stage=='guarded':assert not close[~mask].any()
        info.update(held_on_pause=int(close[~mask].sum()),last_grip=bool(close[-1]))
        sent=np.array([x['values'] for x in map(json.loads,e.open()) if x.get('type')=='action'])
        assert sent.shape==cmd.shape and np.allclose(sent,cmd,rtol=1e-5,atol=1e-5)
        t=int(np.flatnonzero(mask)[0]) if mask.any() else None
        info.update(permit=t,enabled_ticks=int(mask.sum()),revoked=int((np.diff(log[:,2])<0).sum()),
                    premature=t is not None and t/50<hits.get('1b_lid_stable_open',float('inf')))
    if 'carry_pair' in spec:
        if spec.get('rim_control'):
            info.update(observations=len(m.rim.log),rotation=m.rim.rotation)
            np.save(dest/'rim.npy',np.asarray(m.rim.log))
            np.save(dest/'tray-tracking.npy',np.asarray(m.rim.tracker.log))
            if spec.get('enable_next'):
                np.save(dest/'seat-evidence.npy',np.asarray(m.finish.seat.log))
                if 'track_rule' in spec:
                    info['track_lost']=bool(m.finish.seat.lost)
                    info['last_tray_observation']=m.finish.seat.last_seen
                    if spec['track_rule']=='observe':assert m.finish.allow_tick is None
                np.save(dest/'approach-sponge.npy',np.asarray(m.finish.sponge.history))
                np.save(dest/'sponge-control.npy',np.asarray(m.finish.sponge.log))
                if m.finish.allow_tick is not None:
                    assert m.release_tick is not None and m.finish.allow_tick>=m.release_tick+104
        info.update(grasp_tick=m.grasp_tick,carry_tick=m.carry_tick,release_tick=m.release_tick)
        np.save(dest/'carry.npy',np.asarray(m.carry_log))
        if spec.get('drop_guard'):
            np.save(dest/'placement-gate.npy',np.asarray(m.drop_gate.log))
            info.update(grip_lost=m.drop_gate.dropped)
        if m.carry_tick is not None:
            assert close[m.grasp_tick:m.carry_tick].all() and not (start_grip & ~second)[m.carry_tick:].any()
            if m.release_tick is not None:assert not (close & ~second)[m.release_tick:].any()
    atomic(dest/'summary.json',info)
    print(info,flush=True)
    if stage=='guardedC04':
        # Isolated post-run diagnostic. Simulation has ended and the result is immutable.
        from carry_parity import check
        atomic(dest/'parity.json',check(m,k))
if __name__=='__main__':
    stage,k=sys.argv[1],int(sys.argv[2])
    if stage=='hfit':
        from transfer_fit import fit
        fit(2*k+1,feedback_study=2*k,with_history=True)
    elif stage=='fit':
        from transfer_fit import fit
        fit(2*(k//2)+1,feedback_study=k)
    else:main(stage,k)
