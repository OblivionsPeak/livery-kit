"""Identify orthographic side and overhead panels in a P217 presentation sheet."""
import cv2 as cv
import numpy as np
from PIL import Image

def plausible(boxes):
    if set(boxes)!= {'side','auto1'}:return False
    def ratio(box):
        l,t,r,b=box
        return (r-l)/max(b-t,1)
    return 3.15<=ratio(boxes['side'])<=5.8 and 1.95<=ratio(boxes['auto1'])<=5.15

def panels(im):
    scale=1360/im.width
    if not 1.18<=im.width/im.height<=2.8 or im.width<480:return {}
    gray=np.asarray(im.convert('L').resize((1360,round(im.height*scale)),Image.Resampling.LANCZOS))
    edge=cv.Canny(cv.GaussianBlur(gray,(3,3),0),64,155)
    candidates=set()
    for size in (11,17,23,29):
        density=cv.blur(edge,(size,size))
        for threshold in (23,25,27,28,29,30,31,32,33):
            mask=(density>threshold).astype('uint8')
            for x,y,w,h,n in cv.connectedComponentsWithStats(mask)[2][1:]:
                if w>=450 and h>max(70,54*scale) and 2.03<w/h<5.3 and n>.07*w*h:
                    candidates.add(tuple(map(int,(x,y,w,h))))
    def symmetry(box):
        x,y,w,h=box
        pic=cv.resize(gray[y:y+h,x:x+w],(160,70),interpolation=cv.INTER_AREA).astype(float)
        return np.mean(abs(pic-pic[::-1]))/max(1,pic.std())
    scores={k:symmetry(k) for k in candidates}
    pairs=[]
    for x,y,w,h in sorted(candidates):
        if w/h<3.3:continue
        for a,b,c,d in sorted(candidates):
            if c/d>3.25 or not .67<c/w<1.26:continue
            if not (y+h<=b or b+d<=y or x+w<=a or a+c<=x):continue
            side=scores[x,y,w,h]
            top=scores[a,b,c,d]
            if top>.65 or side<top+.12:continue
            cost=top+.20*abs(w/h-4)+.12*abs(c/d-2.5)+.2*abs(c/w-.95)-.0004*(w+c)
            pairs.append((cost,((x,y,w,h),(a,b,c,d))))
    if not pairs:return {}
    result={}
    for name,(x,y,w,h) in zip(('side','auto1'),min(pairs)[1]):
        if name=='auto1':
            # Discard diffuse shadows around the overhead silhouette.
            e=edge[y:y+h,x:x+w]>0
            cols=np.flatnonzero(e.mean(0)>.085)
            rows=np.flatnonzero(e.mean(1)>.095)
            if len(cols) and np.ptp(cols)>.88*w:
                x+=int(cols.min())
                w=int(np.ptp(cols))+1
            if len(rows) and np.ptp(rows)>.88*h:
                y+=int(rows.min())
                h=int(np.ptp(rows))+1
        l,t,r,b=[round(v/scale) for v in (x,y,x+w,y+h)]
        result[name]=[l,t,min(im.width,r),min(im.height,b)]
    return result

