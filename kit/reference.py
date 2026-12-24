"""Reference-guided P217 composition from paired sheet views."""
import json
import numpy as np
from scipy import ndimage as nd
from . import calibration as cal,concept,transfer_v5 as v5

def simplify(labels,colors):
    # Keep large, connected graphic shapes. Suppress neutral scenery and hardware.
    h,w=labels.shape
    out=np.zeros_like(labels)
    for k in range(1,len(colors)):
        groups,_=nd.label(labels==k)
        for i,sl in enumerate(nd.find_objects(groups),1):
            y,x=sl
            m=groups[sl]==i
            if m.sum()<h*w*.0012:continue
            neutral=np.ptp(colors[k])<52
            if neutral and (x.start==0 or x.stop==w or y.start==0 or y.stop==h or colors[k].mean()<175):continue
            if neutral and (x.stop<w*.38 or x.start>w*.89):continue
            if not neutral and np.linalg.norm(colors[k].astype(float)-colors[0])<79:continue
            out[sl][m]=k
    # Fill tiny enclosed voids without connecting adjacent stripes.
    cc,_=nd.label(out==0)
    holes=(cc>0)&(np.bincount(cc.ravel())[cc]<max(9,h*w*.00032))
    if holes.any():
        near=nd.distance_transform_edt(out==0,return_indices=True,return_distances=False)
        out[holes]=out[tuple(near)][holes]
    return out

def balance(views,colors):
    """Use the lit end of each matching hue in both crops, bounded to avoid glare."""
    result=colors.copy()
    for i,rgb in enumerate(colors.astype(float)):
        if i==0 or np.ptp(rgb)<60:continue
        targets=[]
        for a in views.values():
            scale=(a@rgb)/(rgb@rgb)
            keep=(scale>.85)&(scale<1.65)&(np.linalg.norm(a-scale[:,:,None]*rgb,axis=2)<36)
            if keep.sum()>a.shape[0]*a.shape[1]*.0006:
                targets.append(np.quantile(scale[keep],.91))
        if len(targets)==2:
            result[i]=np.clip(rgb*np.clip(sum(targets)/2,1,1.32),0,255)
    return result

def project_side(root,isl,clean,canvas,badge):
    # Derive all panels from a single image plane. Bound extrapolation on the
    # rolled edge that is shared with the plan view.
    u,v,p=cal.projected(concept.camera(root,cal.P217,'side'),isl)
    h,w=canvas.shape
    counts={}
    for panel in (115,200,208):
        row,col=np.where((isl==panel)&(np.arange(len(isl))[:,None]>=1024))
        sy,sx=np.where((p==panel)&(v>=1024))
        if len(sx)<100:continue
        size=np.array(p.shape[::-1])
        fit,gap=v5.field(np.stack((u[sy,sx],v[sy,sx]),1),np.stack((sx,sy),1)/size,row,col)
        x,y=(fit*size).T
        a=1-(x-30)/974
        b=(y-40)/216
        if panel==208:
            # Fill camera gaps across the upper lip using the measured sill gradient.
            lip=(col>830)&(col<1180)&(row<1800)
            blend=np.clip((gap-3)/14,0,1)*lip
            b=b*(1-blend)+blend*(159+(row-1687)*.46)/216
            a=a*(1-blend)+blend*(1-((col-220)/1.58-30)/974)
        # Keep the rolled shelf in the plan view. Compress the striped
        # lower part of the badge onto the usable sill below that shelf.
        if badge and panel==208:
            l,t,r,bottom=badge
            stripe=(a>=l/w)&(a<=r/w)
            b[stripe]=np.interp(b[stripe],[.72,1.0],[t/h,bottom/h])
        ink=v5.sample(canvas,a,b)
        use=(a>.33)&(a<.88)&(b>-.03)&(b<1.04)
        if panel==115:use&=(row>=1045)&(gap<42)
        if panel==208:use&=(gap<48)&(col<1380)
        if panel==200:use&=(gap<52)
        if panel==208 and badge:use|=(col>835)&(col<1165)&(row<1800)
        counts[str(panel)]=int(use.sum())
        for rr,k in ((row,panel),(2047-row,v5.PAIRS[panel])):
            ok=use&(isl[rr,col]==k)
            clean[rr[ok],col[ok]]=ink[ok]
    return counts

def sweep(views,clean,isl,colors,params):
    # Measure stripe thickness and its starting point on the front quarter.
    a=views['side']
    h,w=a.shape[:2]
    accent=params['accent']
    metal=params['metal']
    region=a[int(.34*h):int(.89*h),:int(.155*w)]
    match=np.linalg.norm(region-colors[accent].astype(float),axis=2)<65
    if match.sum()<.021*region.shape[0]*region.shape[1]:return {}
    yy,xx=np.where(match)
    width=float(np.clip(np.quantile(match.sum(0),.78)/h,.05,.155))
    front=float(np.median(xx)/w)
    row,col=np.indices(isl.shape)
    v=np.maximum(row,2047-row)
    tip=np.isin(isl,[158,109])&(col>1750)
    edge=1284+.59*(col-1790)+.0016*(col-1870)**2
    clean[tip]=0
    d=v-edge
    clean[tip&(d>0)&(d<width*510)]=accent
    clean[tip&(d>width*510+9)&(d<width*510+29)]=metal
    # Side stripe rises from the splitter toward the wheel arch.
    side=np.isin(isl,[208,25])&(col>1580)
    z=(col-1630)/210
    line=1828-167*z+22*z*z
    clean[side]=0
    clean[side&(v>line)&(v<line+width*380)]=accent
    clean[side&(v>line+width*380+6)&(v<line+width*380+35)]=metal
    # Widen the deck band in proportion to chromatic coverage on the sheet.
    deck=np.isin(isl,[162,69])&(clean==metal)
    band=np.isin(isl,[162,69])&(clean==accent)
    clean[deck&nd.binary_dilation(band,iterations=round(width*63))]=accent
    return dict(width=width,front=front)

def apply(root,d,clean,isl,views,refs,colors,parts,report):
    labels=refs['side'][0]
    canvas=simplify(labels,colors)
    record={'method':'retain','palette_before':colors.tolist()}
    chromatic=(canvas>0)&(np.ptp(colors[labels].astype(float),axis=2)>64)
    error=np.linalg.norm(views['side']-colors[labels].astype(float),axis=2)
    fidelity=float((error[chromatic]<26).mean()) if chromatic.any() else 0.
    record['flat_fraction']=fidelity
    if 'side_sweep' in report and 'repeated_pattern' in report:
        record['method']='measured sweep'
        record['sweep']=sweep(views,clean,isl,colors,report['repeated_pattern'])
    elif fidelity>.55 and .04<(canvas>0).mean()<.70:
        record['method']='joint side projection'
        anchor=None
        if parts['side'][0] is not None:
            box,patch=parts['side'][0]
            l,t,r,b=box
            record['emblem_box']=list(map(int,box))
            canvas[t:b,l:r]=patch
            roles=np.bincount(patch[patch.shape[0]//2:,:].ravel())
            if len(roles)>1:
                bars=roles[1:].argmax()+1
                rows=np.flatnonzero((patch==bars).mean(1)>.45)
                if len(rows):anchor=(l,t+rows[0],r,b)
        record['mapped']=project_side(root,isl,clean,canvas,anchor)
    if record["method"]!="retain":colors[:]=balance(views,colors)
    record['palette_after']=colors.tolist()
    (d/'reference.json').write_text(json.dumps(record,indent=2))
    return record

