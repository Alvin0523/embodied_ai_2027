"""YOLOE-26s visual examples, one part box at a time. No test-image prompts or simulator input."""
from seat_screen import ROOT,read,atomic,O,cv2,np,stamp,json,Path,maskcheck
import torch
torch.set_num_threads(2)
from ultralytics import YOLOE
def frame(key):
    with np.load(ROOT/(key+'.npz')) as a:return a['crop'][a['tick']==100][0]
def main():
    rows=[d for d in read(ROOT/'index.json') if d['ready']]
    seeds={r['key']:r['seed'] for r in rows}
    refs={'C29-6':[54,42,188,174],'C50-4':[43,34,172,169],'C31-5':[52,31,189,170]}
    for ref,box in refs.items():
        model=YOLOE('.cache/seat-vision/yoloe-26s-seg.pt')
        keys=[k for k in seeds if seeds[k]!=seeds[ref]]
        prompt=dict(bboxes=np.array([box],dtype=np.float32),cls=np.array([0],dtype=np.int32))
        images=[frame(k) for k in keys]
        results=model.predict(images,refer_image=frame(ref),visual_prompts=prompt,imgsz=448,device='cpu',conf=.05,retina_masks=True,verbose=False,max_det=5)
        assert len(results)==len(keys)
        for k,res in zip(keys,results):
            if res.masks is not None:
                i=int(res.boxes.conf.argmax())
                conf=float(res.boxes.conf[i]);mask=res.masks.data[i].cpu().numpy()>0
            else:conf=0.;mask=np.zeros((224,224),bool)
            assert mask.shape==(224,224)
            np.savez_compressed(ROOT/(k+'-yolo-'+ref+'.npz'),mask=mask,conf=conf)
        print('completed',ref,len(keys),flush=True)
    sums={};draw=[];data=[]
    for ref in ('C29-6','C50-4'):
        correct=[];fp=[];det=[]
        for r in rows:
            k=r['key']
            actual=ref if seeds[k]!=seeds[ref] else 'C31-5'
            assert seeds[k]!=seeds[actual]
            with np.load(ROOT/(k+'-yolo-'+actual+'.npz')) as a:
                mask=a['mask'];conf=float(a['conf'])
            found=conf>=.25
            ok=found and maskcheck(mask)
            if found:det.append(k)
            if ok:(correct if r['valid'] else fp).append(k)
            data.append(dict(key=k,reference=actual,arm=ref,conf=conf,vote=ok))
        sums[ref]=[len(det),len(correct),len(fp)]
    print(sums,flush=True)
    for k in ['C53-4','C54-6','C54-10','C55-7']:
        img=frame(k);tiles=[img];v=next(r for r in rows if r['key']==k)
        for x in data:
            if x['key']!=k:continue
            im=img.copy()
            with np.load(ROOT/(k+'-yolo-'+x['reference']+'.npz')) as a:m=a['mask']
            if x['conf']>=.25:
                cont,_=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(im,cont,-1,(240,95,4),2)
            tiles.append(im)
        head=np.full((32,672,3),29,np.uint8)
        cv2.putText(head,k+'   scene '+str(seeds[k])+('    confirmed' if v['valid'] else '    no credit'),(9,23),0,.65,(150,239,166) if v['valid'] else (125,170,255),1,cv2.LINE_AA)
        draw.append(np.vstack([head,np.hstack(tiles)]))
    top=np.full((36,672,3),27,np.uint8)
    for j,label in enumerate(['Head crop','YOLOE ref A','YOLOE ref B']):
        cv2.putText(top,label,(j*224+9,24),0,.65,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(str(O/'GalBot-seat-YOLOE.jpg'),np.vstack([top]+draw))
    atomic(O/'GalBot-seat-YOLOE.json',json.dumps(dict(results=sums,rows=data),indent=2))
if __name__=='__main__':main()
