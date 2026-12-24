import sys,os
from eval_galbot import load,predict
sys.path.extend(["ecm2027_sim_track","ecm2027_sim_track/examples/policy_docker","ecm2027_sim_track/.venv/lib/python3.12/site-packages"])
from example_policy import grpc,PolicyClient,pb,decode

def run():
    model=load("cuda")
    with grpc.insecure_channel(os.environ["ECM27_EVAL_ENDPOINT"],options=[("grpc.max_receive_message_length",64<<20)]) as ch:
        grpc.channel_ready_future(ch).result(timeout=240)
        client=PolicyClient(ch)
        t=client.get_observation(pb.Empty(),timeout=180)
        if len(t.observations)!=1:
            raise ValueError("Expected single environment")
        for step in range(46000):
            # Hold each 30 Hz demonstration target over the corresponding 50 Hz ticks.
            idx=step*30//50%16
            if step==0 or (idx==0 and (step-1)*30//50%16==15):
                chunk=predict(model,decode(t.observations[0]))
            t=client.step(pb.ActionBatch(actions=[pb.Action(values=chunk[idx])]),timeout=120)
            if step%250==0:
                print("steps",step+1,flush=True)
            if t.terminated[0] or t.truncated[0]:
                print("Episode finished",step+1)
                return
        raise RuntimeError("No end flag")
if __name__=="__main__":
    run()
