"""Private in-process-pair protocol for local simulation and a separate model runtime."""
from pathlib import Path
import io, json, hashlib, struct
import numpy as np
PROJECT=Path(__file__).resolve().parents[1]
TRACK=PROJECT/'ecm2027_sim_track'
ROOT=PROJECT/'out/recheck/night-generalist-late'
CAMS={'first_person_camera_rgb':(480,640,3),'left_hand_camera_rgb':(224,224,3),'right_hand_camera_rgb':(224,224,3)}
def emit(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda t:t.tolist())+'\n')
    tmp.replace(path)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def send(sock,**packet):
    with io.BytesIO() as buf:
        np.savez(buf,**packet)
        sock.sendall(struct.pack('!I',buf.tell()))
        sock.sendall(buf.getbuffer())
def receive(sock):
    def read(size):
        buf=bytearray(size)
        dest=memoryview(buf)
        while dest:
            m=sock.recv_into(dest)
            if not m:raise EOFError('Local late-skill peer closed')
            dest=dest[m:]
        return buf
    size,=struct.unpack('!I',read(4))
    assert 1<=size<=2_000_000
    with np.load(io.BytesIO(read(size)),allow_pickle=False) as packet:
        return {k:packet[k] for k in packet}
def observation(d):
    assert set(d)==set(CAMS)|{'joint_pos','actions'}
    for k,shape in CAMS.items():
        assert d[k].shape==shape and d[k].dtype==np.uint8,(k,d[k].shape,d[k].dtype)
    for k,n in (('joint_pos',77),('actions',19)):
        assert d[k].shape==(n,) and d[k].dtype==np.float32 and np.isfinite(d[k]).all()
    return d
def normalize(a):
    # Mirror distributed/grpc_policy.py numerical acceptance only, no motion edits.
    assert a.shape==(20,) and a.dtype==np.float32 and np.isfinite(a).all()
    assert np.max(np.abs(a[[0,1,2,7,8,9]]))<=10
    w,x,y,z=a[16:].astype(np.float64)
    assert np.max(np.abs(a[16:]))<=30 and max(abs(w+x+y+z),abs(-w+x+y-z),abs(-w+x-y+z))<=40
    applied=a.copy()
    for part in (slice(3,7),slice(10,14)):
        norm=np.linalg.norm(a[part].astype(np.float64))
        assert norm>=1.e-6
        applied[part]=a[part]/norm
    return applied

