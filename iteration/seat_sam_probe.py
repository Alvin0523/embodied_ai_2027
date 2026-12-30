"""SAM image segmentation probe, two automatic box sizes on remembered tray crops. Offline only."""
from seat_views import ROOT,read,atomic,O,cv2,np,stamp,json,Path
from PIL import Image
import torch
torch.set_num_threads(2)
from transformers import Sam2Model,Sam2Processor
def main():
    path=next(Path('.cache/hub/models--facebook--sam2.1-hiera-tiny/snapshots').glob('de431c*'))
    net=Sam2Model.from_pretrained(str(path),local_files_only=True).eval()
    proc=Sam2Processor.from_pretrained(str(path),local_files_only=True)
    boxes=[[35,35,189,189],[50,50,174,174]]
    print('loaded',stamp(),flush=True)
    for r in read(ROOT/'index.json'):
        if not r['ready']:continue
        key=r['key']; dest=ROOT/(key+'-sam.npz')
        if dest.exists():continue
        with np.load(ROOT/(key+'.npz')) as a:
            im=a['crop'][a['tick']==100][0]
        inp=proc(images=Image.fromarray(im[:,:,::-1]),input_boxes=[boxes],return_tensors='pt')
        with torch.inference_mode():out=net(**inp,multimask_output=True)
        raw=out.pred_masks[0].float().numpy(); scores=out.iou_scores[0].float().numpy()
        masks=np.array([cv2.resize(m[np.argmax(s)],(224,224))>0 for m,s in zip(raw,scores)])
        assert masks.shape==(2,224,224),masks.shape
        np.savez_compressed(dest,masks=masks,scores=scores,boxes=boxes)
        print(key,scores.max(axis=1),masks.mean(axis=(1,2)),flush=True)
if __name__=='__main__':main()
