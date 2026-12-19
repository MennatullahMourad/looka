# Paints the printed text (and page numbers) out of full DADD book pages: dark/light thin strokes inside
# the page's textAreas are found with black-hat / top-hat filters and filled from the surrounding picture
# (OpenCV inpaint). Used for the Moon story, 2026-11-24. Paths are from the session that made it.
import cv2, numpy as np, json, sys
def clean(src, areas, out):
    im=cv2.imread(src); h,w=im.shape[:2]
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    mask=np.zeros((h,w),np.uint8)
    for a,b in areas:
        y0,y1=int(a*h),int(b*h)
        roi=g[y0:y1]
        # text = thin strokes darker than their surroundings (black-hat) or much lighter (white text)
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25))
        bh=cv2.morphologyEx(roi,cv2.MORPH_BLACKHAT,k); th=cv2.morphologyEx(roi,cv2.MORPH_TOPHAT,k)
        m=((bh>38)|(th>60)).astype(np.uint8)*255
        m=cv2.dilate(m,np.ones((5,5),np.uint8),1)
        mask[y0:y1]=np.maximum(mask[y0:y1],m)
    small=cv2.resize(im,(w//2,h//2)); ms=cv2.resize(mask,(w//2,h//2))
    res=cv2.inpaint(small,ms,7,cv2.INPAINT_TELEA)
    res=cv2.resize(res,(w,h),interpolation=cv2.INTER_CUBIC)
    m3=cv2.dilate(mask,np.ones((3,3),np.uint8))[...,None]>0
    final=np.where(m3,res,im)
    cv2.imwrite(out,final,[cv2.IMWRITE_JPEG_QUALITY,85])
if __name__=='__main__':
    sid=sys.argv[1]; base=f'assets/stories/{sid}'
    s=json.load(open(f'{base}/story.json')); done=set()
    for p in s['pages']:
        im=p.get('image'); A=p.get('textAreas')
        if not im or not A or im in done or 'page-' not in im: continue
        done.add(im); n=im.split('/')[-1]
        clean(f'pdfx/full/{sid}--{n}', A+[[0.88,1.0]], f'pdfx/clean-{sid}--{n}')
    print(len(done))
