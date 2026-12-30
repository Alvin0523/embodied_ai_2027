"""Synchronize rendered video and offline scorer distances for a single local replay."""
from packing_replay import ROOT,read,np,Path,json
from confirm_watch import O
import cv2,subprocess,sys
cv2.setNumThreads(1)
def render(src):
    v=read(src/'result.json');k=v['key'];t=round(v['release']*50)
    rows=[json.loads(l) for l in (src/'packing.jsonl').read_text().splitlines()]
    data={int(row[0]):row for row in rows}
    assert len(rows)==len(data) and t in data and len(rows)>98
    streams=[cv2.VideoCapture(str(next((src/'run').rglob(x+'_camera_rgb.mp4')))) for x in ['first_person','right_hand']]
    for cam in streams:
        assert abs(cam.get(5)-50)<.001
        cam.set(1,min(data))
    dst=O/f"GalBot-rim-{k}-{v['mode']}.mp4"
    tmp=dst.with_suffix('.pending.mp4')
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','1168x764','-framerate','25','-i','pipe:0','-c:v','libx264','-threads','2','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
    def label(s,pos,size=.64,color=(229,232,236),thick=1):
        cv2.putText(out,s,pos,cv2.FONT_HERSHEY_SIMPLEX,size,color,thick,cv2.LINE_AA)
    mint=min(data);maxt=max(data);green=(150,234,90);amber=(100,186,255);gray=(183,178,168)
    def loc(at,mm):return (45+int((at-mint)*1075/(maxt-mint)),677-int(np.clip(mm,-42,56)*.96))
    for tick in range(mint,maxt+1):
        im=[cam.read()[1] for cam in streams]
        if tick%2:continue
        assert all(i is not None for i in im)
        row=data[tick];dz=-1000*row[4]
        out=np.full((764,1168,3),(37,28,20),np.uint8)
        out[62:542,16:656]=im[0];out[62:542,672:1152]=cv2.resize(im[1],(480,480))
        label('SCENE '+str(v['seed'])+'     /     HEAD CAMERA',(20,39),.75,(255,255,255),2)
        label('RIGHT WRIST',(674,39),.75,(255,255,255),2)
        label('Assisted replay',(954,39),.68,gray)
        label('Part center',(24,589),.71)
        label(f'{abs(dz):.2f} mm '+('above' if dz>=0 else 'below')+' rim',(177,589),.81,amber if dz>=0 else green,2)
        label(f'Speed   {row[5]*1000:.1f} mm/s',(502,589),.66)
        label(f'Release   {(tick-t)/50:+.2f} s',(880,589),.68)
        cv2.line(out,loc(mint,0),loc(maxt,0),(174,185,187),1)
        cv2.line(out,loc(t,56),loc(t,-42),(182,156,125),1)
        for i in range(mint+1,tick+1):
            cv2.line(out,loc(i-1,-1000*data[i-1][4]),loc(i,-1000*data[i][4]),amber if data[i][4]<=0 else green,2,cv2.LINE_AA)
        cv2.circle(out,loc(tick,dz),5,(245,245,245),-1)
        label('Rim height',(20,704),.48,gray)
        label('Height and speed measured after replay. Placement needs 1 s below the rim, inside the box, at up to 50 mm/s.',(24,746),.57,gray)
        proc.stdin.write(out.tobytes())
    proc.stdin.close()
    assert proc.wait(timeout=30)==0
    for c in streams:c.release()
    tmp.replace(dst)
    print(dst,flush=True)
if __name__=='__main__':render(Path(sys.argv[1]))
