"""Independent state row, command lag and free-space diagnostics for expert checkpoints."""
from generalist_audit_reach_exchange import *
from generalist_codec import accepted
from generalist_odopublic_codec import reading,history,sequence
from generalist_data import history as proprio
from generalist_audit_fromzero import memory
def inspect(e,sp,t):
    x=trace(e);r=ref(x)
    c,u,h,w=compose(x,x)
    gbar=distances(c,u,h,BARS)*1000
    wall=distances(c,u,h,OTHER)*1000
    f=BASE/f'generalist-{sp}-original/{e}/galbot_success.hdf5'
    with h5py.File(f)as fd:
        d=fd['data/demo_0']
        def state(k):return np.concatenate([d['initial_state/'+k][:],d['states/'+k][:N-1]])
        q,v,p,o,act=[d['obs/'+k][:N]for k in ('joint_pos','joint_vel','eef_pos','eef_quat','actions')]
        joints=state('articulation/robot/joint_position')
        speed=state('articulation/robot/joint_velocity')
        a=d['actions'][:N]
    assert not act[0].any() and np.array_equal(act[1:],a[:-1])
    assert not q[0].any()
    qerr=float(abs(joints-joints[0]-q).max());verr=float(abs(speed-v).max())
    assert qerr<=2.e-6
    print('Time match',e,qerr,verr)
    prior=np.zeros((N,19),np.float32)
    prior[1:]=accepted(torch.from_numpy(act[1:])).numpy()
    Q,W,R,A=map(torch.from_numpy,(q,p,o,a))
    rows=[]
    for tick in [0]+t:
        ids=np.maximum(tick-np.arange(64,-1,-4),0)
        signals=reading(Q[ids],W[ids],R[ids])
        sensor=history(signals[[-1,-2,-4,-9,-17]][None])
        recompute=sequence(Q,W,R,torch.tensor([tick]))[0]
        gap=float((sensor-recompute).abs().max())
        used=ids if tick else np.array([0])
        local=memory(dict(q=q[used],prev=prior[used],tick=np.arange(len(used))*4))[-1]
        refx=proprio(Q,A,torch.tensor([tick]))[0].numpy()
        local_gap=float(abs(local-refx).max())
        assert max(gap,local_gap)<1e-5
        body=statevel=x['b']
        advance=float(np.linalg.norm(body[tick+1]-body[tick]))*1e3
        card=dict(tick=tick,state_index=tick-1 if tick else 'initial_state',prior_index=tick-1 if tick else None,
          last_closed_delta=int(r['contact']-tick),max_odo_abs=gap,max_memory_abs=local_gap,
          joint_error_next=float(abs(joints[tick+1]-joints[0]-q[tick]).max()),wrong_step_travel_mm=round(advance,2),
          active_bar_sat_mm=round(float(gbar[tick,1,0,1]),2),other_hardware_sat_mm=round(float(wall[tick].min()),2),
          min_any_bar_sat_mm=round(float(gbar[tick].min()),2),velocity_abs=float(abs(v[tick]-speed[tick]).max()),
          pad_vertical_mm_s=round(float((c[tick+1,1,0,2]-c[tick,1,0,2])*50e3),2),
          contacted_previous20=bool(min(gbar[max(0,tick-20):tick+1].min(),wall[max(0,tick-20):tick+1].min())<3))
        print(tick,card['active_bar_sat_mm'],card['other_hardware_sat_mm'],card['pad_vertical_mm_s'],card['wrong_step_travel_mm'],card['velocity_abs'])
        rows.append(card)
    return dict(episode=e,split=sp,n=N,max_q_error=qerr,max_v_error=verr,raw_observations_are_previous_commands=True,rows=rows)
def main():
    torch.set_num_threads(1)
    save=[inspect(67,'train',[160,264]),inspect(541,'dev',[96,164])]
    write('handoff-timing.json',dict(sources=save,method='From t>0 use HDF5 states[t-1], obs[t], accepted obs/actions[t] equals previous raw command projected to 19D. Sensor history samples t−64 to t−4, then restored live t. t0 uses initial state, zero command and first reading held as history. Proxy gaps describe authored distal-pad boxes only, not contact force.'))
if __name__=='__main__':main()
