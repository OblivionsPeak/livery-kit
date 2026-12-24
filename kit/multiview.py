"""Calibrated panel ownership for P217 side, overhead and optional front views."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from . import extract,concept,calibration as cal,transfer_v5 as v5

def sheet(image,colors,flip=False):
    im=image.convert('RGB')
    im.thumbnail((1800,1200))
    vivid=np.ptp(np.asarray(im,float),axis=2)>38
    runs=nd.find_objects(nd.label(nd.binary_closing(vivid.mean(1)>.035,iterations=3))[0])
    runs=[r[0] for r in runs if r[0].stop-r[0].start>im.height*.12]
    if len(runs)<2:return {}
    crops={}
    for key,band in zip(('auto1','auto2'),runs[1:3]):
        crop=im.crop((0,band.start,im.width,band.stop))
        if key=='auto1' and crop.width<1.7*crop.height:continue
        crops[key]=prepare(crop,colors,key,flip)
    return crops

def prepare(image,colors,key,flip=False):
    im=image.convert('RGB')
    im.thumbnail((1800,1200))
    if key=='auto1' and flip:im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    rgb=np.asarray(im,'f')
    dist=np.stack([np.linalg.norm(rgb-c,axis=2) for c in colors])
    valid=(np.ptp(rgb,axis=2)>30)&(dist.min(0)<85)
    y,x=np.where(valid)
    if len(x)<200 or np.ptp(y)<30 or np.ptp(x)<30:
        raise ValueError('Use a flat view with the same colours as the side.')
    sl=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    valid=valid[sl]
    labels=dist.argmin(0)[sl].astype('uint8')
    # Extend painted regions across lamp, wheel and glass holes.
    near=nd.distance_transform_edt(~valid,return_indices=True,return_distances=False)
    labels=labels[tuple(near)]
    labels=nd.median_filter(labels,3)
    if key=='auto1':
        if labels.shape[1]<1.65*labels.shape[0]:raise ValueError('Overhead image should face left or right.')
        labels=np.rot90(labels)
    return extract.encode(Image.fromarray(labels))

def sample(a,x,y):
    return nd.map_coordinates(a,[np.clip(y,0,1)*(a.shape[0]-1),np.clip(x,0,1)*(a.shape[1]-1)],order=0,mode='nearest')

def coordinates(root,isl,key,panels):
    cam=concept.camera(root,cal.P217,key)
    u,v,p=cal.projected(cam,isl)
    if 'verified' in cam:p[cam['verified']<=128]=0
    yy,xx=np.where(cam['mask']>128)
    for panel in panels:
        row,col=np.where((isl==panel)&(np.arange(2048)[:,None]>=1024))
        y,x=np.where((p==panel)&(v>=1024))
        if len(x)<100:raise ValueError(f'Insufficient {key} calibration on panel {panel}')
        xy=np.stack(((x-xx.min())/np.ptp(xx),(y-yy.min())/np.ptp(yy)),1)
        pts,dist=v5.field(np.stack((u[y,x],v[y,x]),1),xy,row,col)
        yield panel,row,col,pts[:,0],pts[:,1],dist

def nose(a,isl,guard,ref):
    # Locate the central coloured badge independently of the outer fenders.
    h,w=ref.shape
    y,x=np.indices(ref.shape)
    ink=(ref>0)&(abs(x-w*.5)<.17*w)&(y>.74*h)&(y<.96*h)
    lab,n=nd.label(ink)
    keep=np.where(np.bincount(lab.ravel())>h*w*.0006)[0]
    iy,ix=np.where(ink&np.isin(lab,keep))
    if not len(ix) or np.ptp(ix)<.09*w:return None
    l,r,t,b=ix.min(),ix.max(),iy.min(),iy.max()
    if np.ptp(iy)>.18*h:return None
    # Fit ahead of the number box, including the user's additional mask.
    yy,xx=np.ogrid[:2048,:2048]
    room=nd.distance_transform_edt((isl==125)&~guard&(xx>1885)&(xx<1980))
    cx=int(room[1024].argmax())
    radius=min(38,int(room[1024,cx])-5)
    if radius<20:return None
    rows,cols=np.where((isl==125)&(abs(yy-1023.5)<radius)&(abs(xx-cx)<radius))
    vals=sample(ref,((l+r)/2-(rows-1023.5)*(r-l)/(2*radius))/(w-1),
                         ((t+b)/2+(cols-cx)*(b-t)/(2*radius))/(h-1))
    a[rows[vals>0],cols[vals>0]]=vals[vals>0]
    return dict(center=cx,radius=radius)

def body(ref):
    # Separate detached mirrors, cockpit trim and the wing from the deck.
    clean=ref.copy()
    h,w=ref.shape
    for k in (1,2):
        labels,n=nd.label(ref==k)
        for i,box in enumerate(nd.find_objects(labels),1):
            y,x=box
            if (y.start<.07*h and y.stop<.13*h) or (.57*h<y.start<.74*h) or (y.stop-y.start)<.02*h:
                clean[box][labels[box]==i]=0
    clean[:int(.069*h)]=0
    clean[int(.625*h):]=0
    return clean

def fender(ref,x,y,other):
    # A lamp or vent is a hole in the body, not a painted stripe.
    half=ref[:,::-1] if other else ref
    h,w=ref.shape
    band=half[int(.75*h):int(.92*h),:int(.23*w)]
    base=int(np.argmax(np.bincount(band.ravel(),minlength=3)))
    tip=half[int(.97*h):,:int(.18*w)]
    accent=int(np.argmax(np.bincount(tip.ravel(),minlength=3)))
    # Reconstruct the outer tip from median colour runs across the leading edge.
    ys,xs=np.where(half[int(.89*h):,:int(.23*w)]==accent)
    if not len(xs) or base==accent:return np.full(len(y),base,'uint8')
    extent=(.11-np.percentile(ys,15)/h)
    edge=.91-extent*.42+np.clip(x,0,.25)*.29
    return np.where(y>=edge,accent,base)

def apply(root,a,isl,guard,views):
    report={}
    for key,panels in [('auto1',(158,162,222)),('auto2',(125,158,208))]:
        if not views.get(key):continue
        ref=extract.decode(views[key])
        stats={}
        deck=body(ref) if key=='auto1' else None
        for panel,row,col,x,y,dist in coordinates(root,isl,key,panels):
            use=np.ones(len(row),bool)
            if key=='auto2':
                use=(dist<18)&(y>.61)&(col>1750)
            for other in (False,True):
                rr=2047-row if other else row
                ok=use&(isl[rr,col]==(v5.PAIRS[panel] if other else panel))
                vals=sample(ref,1-x if other else x,y)
                if key=='auto1':
                    if panel==158:
                        vals=fender(ref,x,y,other)
                        vals[(col<1780)]=fender(ref,np.array([.1]),np.array([.78]),other)[0]
                    else:
                        vals=sample(deck,1-x if other else x,np.maximum(.084,y))
                        if panel==222:
                            # Rear and overhead samples meet on the curved lip.
                            # The inboard wall is visible only from behind.
                            lip=1946-.055*(col-440)
                            vals[row<lip]=0
                            vals[col<446]=0
                        else:
                            vals[(dist>50)|(y<.035)|(col<535)]=0
                a[rr[ok],col[ok]]=vals[ok]
                stats[str(panel)]=stats.get(str(panel),0)+int(ok.sum())
        if key=='auto1':
            # Only the narrow upper scoop belongs to the plan view.
            row,col=np.where((isl==115)&(abs(np.arange(2048)[:,None]-1023.5)<42))
            t=np.clip((col-640)/660,0,1)
            stripe=sample(ref,.5-(row-1023.5)/730,.19+.42*t)
            a[row,col]=np.where(col>660,stripe,0)
            # Reuse the fitted front cap colours on the vertical fender returns.
            for keyid,other in ((208,False),(25,True)):
                row,col=np.where((isl==keyid)&(np.arange(2048)[None,:]>1450))
                a[row,col]=fender(ref,np.zeros_like(row),.72+(col-1450)*.00061,other)
            stats['badge']=nose(a,isl,guard,ref)
        report[key]=stats
    a[guard]=0
    return report

def export(folder,views,colors):
    for key,data in views.items():
        if not data:continue
        a=extract.decode(data)
        if key=='auto1':a=np.rot90(a,-1)
        Image.fromarray(np.asarray(colors,'uint8')[a]).save(folder/(key+'-reference.png'))

