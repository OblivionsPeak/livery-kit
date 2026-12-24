"""Geometry and connected-component priors for P217 reference sheets."""
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from . import concept,calibration as cal,decompose,transfer_v5 as v5

def components(mask,minimum):
    lab,n=nd.label(mask)
    for i,sl in enumerate(nd.find_objects(lab),1):
        m=lab[sl]==i
        if m.sum()<minimum:continue
        y,x=sl
        yield (x.start,y.start,x.stop,y.stop),m

def badges(labels,colors,key):
    """Find groups of parallel bars terminating in a compact solid cap."""
    h,w=labels.shape
    side=key=='side'
    start,stop=(.45,.68) if side else (.065,.265)
    pieces=[]
    for i,c in enumerate(colors):
        if not i or np.ptp(c)<65:continue
        for box,m in components(labels==i,h*w*.00045):
            l,t,r,b=box
            if not start<(l+r)/2/w<stop:continue
            if r-l>w*.23 or b-t>h*.48:continue
            pieces.append((i,l,t,r,b))
    # A cap can touch another stripe at a narrow neck. Also seek a
    # contiguous wide block above a stack of three or more parallel bars.
    for role,l,t,r,b in pieces:
        if b-t>.19*(r-l):continue
        stack=[p for p in pieces if p[0]==role and abs(p[1]+p[3]-l-r)<.14*(r-l)
               and .60*(r-l)<p[3]-p[1]<=r-l and t<=p[2]<t+.55*(r-l)]
        if len(stack)<3:continue
        region=labels[max(0,t-round((r-l)*.52)):t,l:r]
        if not region.size:continue
        k=int(np.bincount(region.ravel()).argmax())
        if not k or k==role or (region==k).mean()<.45:continue
        end=max(p[4] for p in stack)
        middle=region[:,region.shape[1]//2]
        first=int(np.where(middle==k)[0].min()) if (middle==k).any() else 0
        begin=t-len(region)+first
        patch=labels[begin:end,l:r].copy()
        top=patch[:t-begin]
        top[top!=k]=0
        # Remove narrow connections to rays before moving the emblem.
        radius=max(2,round(.04*(r-l)))
        yy,xx=np.ogrid[-radius:radius+1,-radius:radius+1]
        cap=nd.binary_opening(top==k,structure=xx*xx+yy*yy<=radius*radius)
        if cap.sum()>.7*(top==k).sum():
            top[(~cap)&(np.arange(len(top))[:,None]<len(top)-radius)]=0
        return (l,begin,r,end),patch
    for i,l,t,r,b in pieces:
        if b-t<(r-l)*.22 or r-l<w*.06:continue
        bars=[p for p in pieces if p[3]-p[1]>.54*(r-l)
              and p[3]-p[1]<1.35*(r-l) and abs(p[1]+p[3]-l-r)<.24*(r-l)
              and b-2<=p[2]<b+.65*(r-l) and p[4]-p[2]<.19*(r-l)]
        if len(bars)<2:continue
        x0=min([l]+[p[1] for p in bars])
        x1=max([r]+[p[3] for p in bars])
        y1=max(p[4] for p in bars)
        patch=labels[t:y1,x0:x1].copy()
        if (patch>0).mean()>.28:return (x0,t,x1,y1),patch
    return None

def separate(a,ref,colors,key):
    base,valid,grad=ref
    labels=base.copy()
    h,w=base.shape
    y,x=np.indices(base.shape,dtype='f')
    y/=h
    x/=w
    side=key=='side'
    gray=np.ptp(a,axis=2)<42
    light=a.mean(2)>130
    mask=np.zeros_like(labels)
    if side:
        # Ignore the tyre interiors, including bright spoke highlights.
        for cx in (.226,.824):
            mask[((x-cx)*w/h)**2+(y-.81)**2<.274**2]=1
        lamps=(x<.135)&(y>.48)&(y<.87)
        cockpit=(x>.312)&(x<.515)&(y>.18)&(y<.5)
        plate=(x>.291)&(x<.403)&(y>.565)&(y<.992)
        text=(x>.405)&(x<.705)&(y>.58)&(y<.90)
    else:
        lamps=(x<.155)&(abs(y-.5)>.255)
        cockpit=(x>.30)&(x<.45)&(abs(y-.5)<.22)
        plate=(x>.147)&(x<.245)&(abs(y-.5)<.125)
        text=(x>.92)|(x<.046)
    mask[cockpit&gray&~light]=2
    # Find light blobs inside dark lamp housings and fill the bezel too.
    lamp=nd.binary_dilation(lamps&gray&light,iterations=max(2,round(w*.009)))&lamps
    mask[lamp]=3
    # Borders and small lettering inside the race-number recess.
    if (gray&light&plate).sum()>.027*plate.sum():
        mask[plate]=4
    letters=np.zeros_like(gray)
    for (l,t,r,b),m in components(text&gray&light,2):
        if (r-l)<.055*w and (b-t)<.089*h:
            letters[t:b,l:r]|=m
    if nd.label(letters)[1]>=4:
        mask[nd.binary_dilation(letters,iterations=2)]=5
    # Remove background-connected neutral patches and flat studio backdrop.
    for i,c in enumerate(colors):
        if i==0:continue
        if np.ptp(c)<32:
            for (l,t,r,b),m in components(labels==i,1):
                if (l==0 or t==0 or b==h or r==w) and c.mean()<231:
                    mask[t:b,l:r][m]=6
                elif m.sum()<.00023*h*w and (x[t,l]<.28 or x[t,l]>.73):
                    mask[t:b,l:r][m]=6
        # Quantized reflections close to the ground colour.
        if np.linalg.norm(c.astype(float)-colors[0])<86 and c.mean()<105:
            mask[labels==i]=7
    # Reconstruct from nearby paint, excluding all classified hardware.
    good=valid&(mask==0)
    if not good.any():raise ValueError('No usable paint left. Adjust the crop.')
    near=nd.distance_transform_edt(~good,return_indices=True,return_distances=False)
    labels[mask!=0]=labels[tuple(near)][mask!=0]
    labels[np.isin(mask,[1,2,4,5,6,7])]=0
    if not side:
        # Derive the lamp surround from chromatic pixels outside the housing.
        for upper in (True,False):
            region=lamps&((y<.5)==upper)
            paint=region&good&~gray
            if paint.any():
                dominant=np.bincount(labels[paint]).argmax()
                labels[region&((mask==3)|~valid)]=dominant
    saved=badges(labels,colors,key)
    if saved:
        (l,t,r,b),patch=saved
        labels[t:b,l:r][patch>0]=0
        mask[t:b,l:r][patch>0]=8
    # Preserve compact, framed crest candidates as a single unit.
    crest=None
    if side:
        for i,c in enumerate(colors):
            if i==0 or np.ptp(c)<52:continue
            for (l,t,r,b),m in components(labels==i,.001*h*w):
                if .68*w<l<.9*w and t<.24*h and .73<(r-l)/(b-t)<1.7 and .045*w<r-l<.14*w and r<.90*w and .22<m.mean()<.88:
                    crest=labels[t:b,l:r].copy()
                    labels[t:b,l:r]=0
                    mask[t:b,l:r]=9
                    break
            if crest is not None:break
    tone=grad.copy()
    tone[mask>0]=0
    return (labels,valid,tone),mask,saved,crest

def stamp(patch,x,y,cx,cy,rx,ry):
    from .multiview import sample
    fx=(cx-x)/(2*rx)+.5
    fy=(y-cy)/(2*ry)+.5
    return np.where((fx>=0)&(fy>=0)&(fx<=1)&(fy<=1),sample(patch,fx,fy),0)

def recompose(root,isl,guard,label,tone,parts,refs):
    report={}
    side,crest=parts['side']
    top,_=parts['auto1']
    if side or crest is not None:
        cam=concept.camera(root,cal.P217,'side')
        proj=cal.projected(cam,isl)
        for panel in (115,200):
            row,col,x,y=decompose.surface(isl,proj,panel)
            for flip in (False,True):
                rr=2047-row if flip else row
                dest=v5.PAIRS[panel] if flip else panel
                ok=(isl[rr,col]==dest)&~guard[rr,col]
                def place(patch,cx,cy,rx,ry):
                    ink=stamp(patch,x,y,cx,cy,rx,ry)
                    # Clear the footprint so unrelated stripes cannot show
                    # through a moved emblem's negative spaces.
                    under=ok&(((x-cx)/(rx+3))**2+((y-cy)/(ry+3))**2<1)
                    label[rr[under],col[under]]=0
                    tone[rr[under],col[under]]=0
                    valid=ok&(ink>0)
                    label[rr[valid],col[valid]]=ink[valid]
                    tone[rr[valid],col[valid]]=0
                if side:
                    # The negative spaces of a striped emblem align to the arch.
                    place(side[1],454,139,87,86)
                    report['side_badge']=[454,139,87,86]
                if crest is not None and panel==115:
                    place(crest,319,95,48,41)
                    report['fin_crest']=[319,95,48,41]
    if top:
        room=nd.distance_transform_edt((isl==125)&~guard&(np.arange(2048)[None,:]>1885)&(np.arange(2048)[None,:]<1980))
        cx=int(room[1024].argmax())
        radius=min(38,int(room[1024,cx])-4)
        if radius>=20:
            row,col=np.where((isl==125)&~guard)
            ink=stamp(top[1],col,row,cx,1023.5,radius,radius)
            use=ink>0
            label[row[use],col[use]]=ink[use]
            report['nose_badge']=[cx,1024,radius]
        else:report['nose_badge']='No room'
    else:
        # Split a continuous centre stripe into two branches around the number.
        yy,xx=np.ogrid[:2048,:2048]
        y,x=np.where(guard&(isl==125)&(abs(yy-1024)<145))
        if x.size and np.ptp(x)<230:
            l,r=x.min(),x.max()
            stripe=refs['auto1'][0]
            hh,ww=stripe.shape
            strip=stripe[int(.425*hh):int(.575*hh),int(.04*ww):int(.215*ww)]
            # Follow thin, off-axis centre stripes by column coverage.
            score,k=max([(float((strip==role).any(0).mean()),role)
                         for role in range(1,int(stripe.max())+1)]+[(0.,0)])
            if k and score>.77 and .035<(strip==k).mean()<.65:
                offset=abs(yy-1023.5)
                clearance=max(abs(y-1023.5))+15
                t=np.clip(np.minimum(xx-l+92,r+92-xx)/90,0,1)
                # UV islands 130 and 125 meet at the base of the nose.
                # Remove the UV gutter from the longitudinal distance.
                route=(isl==125)&(xx>=l-92)&(xx<=r+92)
                if (isl==130).any():
                    hi=int(np.where((isl==130)&(offset<32))[1].max())
                    lo=int(np.where((isl==125)&(offset<clearance))[1].min())
                    seam=max(0,lo-hi-1)
                    along=np.where(isl==130,xx+seam,xx)
                    t=np.clip(np.minimum(along-l+105,r+92-along)/92,0,1)
                    route|=(isl==130)&(xx>1510)&(offset<clearance+13)
                curve=clearance*t*t*(3-2*t)
                zone=route&~guard
                label[zone&(label==k)&(offset<clearance+10)]=0
                label[zone&(abs(offset-curve)<11)]=k
                tone[zone]=0
                report['routed_stripe']=k
    label[guard]=0
    return report

def prepare(views,refs,colors,folder):
    cleaned,parts,report={},{},{}
    for key,a in views.items():
        clean,mask,badge,crest=separate(a,refs[key],colors,key)
        cleaned[key]=clean
        parts[key]=(badge,crest)
        names=['paint','wheel','glass','lamp','number','lettering','background','reflection','badge','crest']
        report[key]={n:int(np.count_nonzero(mask==i)) for i,n in enumerate(names)}
        Image.fromarray(mask*25).save(folder/f'{key}-classes.png')
        Image.fromarray(colors[clean[0]]).save(folder/f'{key}-reconstructed.png')
        if badge:Image.fromarray(colors[badge[1]]).save(folder/f'{key}-badge.png')
        if crest is not None:Image.fromarray(colors[crest]).save(folder/'fin-crest.png')
    return cleaned,parts,report

