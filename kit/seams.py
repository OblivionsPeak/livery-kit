"""Calibrated P217 side seams. All distances are in native UV or camera pixels."""
import json
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator
from . import calibration as cal, concept, reference, transfer_v5 as v5

def joined(isl,guard,u,v,p):
    """Bridge gaps only near measured side samples and a real panel boundary."""
    # Each valid sample has to follow the measured longitudinal UV scale.
    y,x=np.indices(p.shape)
    hit=(x>=235)&(x<=680)&(y>=125)&(y<=257)&(v>=1570)&(v<=1870)
    hit&=(abs(u-(1.58*x+221))<24)&(abs(v-(2*y+1290))<53)
    hit&=np.isin(p,[0,200,208])
    support=np.zeros_like(isl,bool)
    support[v[hit],u[hit]]=True
    bridge=np.zeros_like(support)
    roi=np.s_[1570:1860,600:1290]
    if hit.sum()<300:return bridge,hit
    near=nd.distance_transform_edt(~support[roi])<=4
    dist=nd.distance_transform_edt(~np.isin(isl[roi],[200,208]))
    bridge[roi]=near&(dist<35)&(isl[roi]==0)
    bridge&=(isl[::-1]==0)&~guard&~guard[::-1]
    return bridge,hit

def chart(u,v,hit,row,col):
    # A local residual field captures sidepod curvature without extending
    # the slope of the horizontal shelf onto the vertical face.
    y,x=np.where(hit)
    a,b=v[hit]-1550,u[hit]-530
    shape=(360,820)
    def smooth(values):
        grid=np.zeros(shape,float)
        np.add.at(grid,(a,b),values)
        return nd.gaussian_filter(grid,4.5)
    weight=smooth(1)
    imap=(row-1550,col-530)
    dist,index=nd.distance_transform_edt(weight<.01,return_indices=True)
    def fit(raw,expected,base):
        offset=smooth(raw-expected)/np.maximum(.00001,weight)
        complete=nd.gaussian_filter(offset[tuple(index)],3)
        return base+complete[imap]
    xx=fit(x,(u[hit]-221)/1.58,(col-221)/1.58)
    yy=fit(y,(v[hit]-1290)/2,(row-1290)/2)
    return xx,yy,dist[imap]

def stripe(canvas,box,patch,x,y):
    """Anchor all horizontal bars of a relocated emblem to the same plane."""
    l,t,r,b=box
    h,w=canvas.shape
    mid=1004-974*(l+r)/(2*w)
    half=(r-l)*487/w
    roles=np.bincount(patch[patch.shape[0]//2:].ravel())
    if len(roles)<2:return None
    bars=roles[1:].argmax()+1
    runs=nd.find_objects(nd.label((patch==bars).mean(1)>.38)[0])
    if len(runs)<3:return None
    # A single straight baseline spans both sides of the rear wheel arch cut.
    fr=runs[0][0].start
    length=patch.shape[0]-fr
    sy=(y-191)/57
    sx=(mid-x)/(2*half)+.5
    result=np.zeros_like(x,dtype='uint8')
    for (sl,) in runs:
        rows,cols=np.where(patch[sl]==bars)
        left,right=np.percentile(cols,[1,99])/patch.shape[1]
        z=(sy*length+fr-sl.start)/(sl.stop-sl.start)
        margin=np.clip(z,0,1)**2*.034
        ok=(z>=0)&(z<1)&(sx>=left+margin)&(sx<=right-margin)
        result[ok]=bars
    return (abs(x-mid)<half+3)&(y>158)&(y<258),result

def arc(x,params):
    # Join the wheel tangency and the sill with one monotone cubic.
    width=np.clip(122*params.get('width',.09),7,14)
    centre=PchipInterpolator([205,233,255,285,326,380,455,510,560,614],
                             [149,157,174,199,216,229,236,235,228,209])
    t=np.clip(x,205,614)
    radius=.5*width*np.sqrt(1+centre.derivative()(t)**2)
    return centre(t),radius*np.clip((610-t)/48,.12,1)

def apply(root,d,isl,guard,clean,tone,refs,parts,report):
    method=report['reference']['method']
    sweep=method=='measured sweep' and bool(report['reference'].get('sweep'))
    if not sweep and method!='joint side projection':return isl
    u,v,p=cal.projected(concept.camera(root,cal.P217,'side'),isl)
    bridge,hit=joined(isl,guard,u,v,p)
    if hit.sum()<300 or not bridge.any():return isl
    yy,xx=np.ogrid[:2048,:2048]
    area=(np.isin(isl,[200,208])|bridge)&(xx>=600)&(xx<1280)&(yy>=1570)&(yy<1860)
    row,col=np.where(area)
    x,y,dist=chart(u,v,hit,row,col)
    use=(dist<19)&(x>241)&(x<650)&(y>120)&(y<257)
    badge=parts['side'][0]
    if sweep:
        params=report['repeated_pattern']
        line,radius=arc(x,report['reference']['sweep'])
        ink=np.where(y>=line,params['metal'],0)
        ink[abs(y-line)<=radius]=params['accent']
        use&=(x>=241)&(x<608)&(y>135)
        kind='arch sweep'
    else:
        colors=np.array(report['reference']['palette_before'])
        canvas=reference.simplify(refs['side'][0],colors)
        ink=v5.sample(canvas,1-(x-30)/974,(y-40)/216)
        kind='side projection'
        if badge is None:
            # Stay inside the measured rear composition, behind the number box.
            use&=(x<545)
        if badge is not None:
            layout=stripe(canvas,*badge,x,y)
            if layout is not None:
                zone,graphic=layout
                ink[zone]=graphic[zone]
                use&=zone
                kind='striped emblem'
    # Temporary UV ownership for rasterization only. Never change the car map.
    render=isl.copy()
    total=0
    # Require connected support near the mapped cut and leave small islands intact.
    use&=~guard[row,col]&~guard[2047-row,col]
    for rr,ids in ((row,(200,208)),(2047-row,(40,25))):
        valid=use&~guard[rr,col]&np.isin(isl[rr,col],[0,*ids])
        target=(rr[valid],col[valid])
        total+=int(np.sum(clean[target]!=ink[valid]))
        clean[target]=ink[valid]
        tone[target]=0
        render[target]=ids[1]
        # A single contour fit at the arch/sill boundary avoids double rounding.
        render[isl==ids[0]]=ids[1]
    result=dict(method=kind,panels=[[200,208],[40,25]],measured_samples=int(hit.sum()),bridged=int((bridge&(render>0)).sum()),
                changed=total,paired=True)
    report['seams']=result
    (d/'seams.json').write_text(json.dumps(result,indent=2))
    return render

