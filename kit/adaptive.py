"""Rank complete P217 compositions on the calibrated right-facing side."""
import numpy as np
from scipy import ndimage as nd
from PIL import Image

MODES=('Balanced','Reference','Clearance')

def signature(image):
    """Input is a tightly cropped side elevation with the nose on the left."""
    rgb=np.asarray(image.convert('RGB').resize((320,96)),float)[:,::-1]
    r,g,b=rgb.transpose(2,0,1)
    warm=(r>b+45)&(r>120)&(g<r*1.08)
    return distribution(warm.astype(int)+(warm&(g>115)))

def distribution(labels):
    counts=np.stack([np.asarray(Image.fromarray((labels==i).astype('uint8')*255).resize(
        (10,4),Image.Resampling.BOX),float) for i in (1,2)])
    if counts.sum()<30:raise ValueError('Use a side reference with orange and gold graphics.')
    return (counts/counts.sum()).round(6).tolist()

def obstacles(row,col):
    # P217 UV coordinates inferred from the 0.8 Paint Shop broadside.
    fitting=(col-785.)**2+(row-1767.)**2<21**2
    vent=(col>875)&(row>1790-.38*(col-875))
    return fitting|vent

def sweep(row,col,end,depth):
    t=(col-714)/(end-714)
    axis=1731+depth-31*np.clip(t,0,1)**3
    a=np.zeros(col.shape,'uint8')
    for i,k in enumerate((1,2,1)):
        a[(t>0)&(t<1)&(abs(row-axis-(i-1)*(12-4*t))<4.7-1.8*t)]=k
    return a

def arch(row,col,width):
    t=(col-582)/242
    axis=1589+55*t*t
    a=np.zeros(col.shape,'uint8')
    for i,k in enumerate((1,2,1)):
        a[(t>0)&(t<1)&(abs(row-axis-(i-1)*13*t)<width*t)]=k
    return a

def rank(safe,isl,protected,projection,margin,scale,style,mode,reference,choice):
    from .geometry import emblem
    u,v,p=projection
    yy,xx=np.indices(p.shape)
    # Upper boundary of the curved engine cover, measured in side-view pixels.
    safe=safe&(yy<np.minimum(116,115-.31*(xx-324)))
    room=nd.distance_transform_edt(safe)
    guard=protected|protected[::-1]
    target=np.array(reference if reference is not None else DEFAULT)
    # Evaluate the same camera samples for every candidate.
    sy,sx=np.where(np.isin(p,[115,208,200]))
    panel=p[sy,sx]
    def variants(part,params,draw):
        row,col=np.where((isl==part)&(np.indices(isl.shape,sparse=True)[1]<1200))
        mask=guard[row,col].copy()
        if part==208:mask|=obstacles(row,col)
        ids=panel==part
        for args in params:
            a=draw(row,col,*args)
            if np.any(mask&(a>0)):continue
            visible=draw(v[sy[ids],sx[ids]].astype(float),u[sy[ids],sx[ids]].astype(float),*args)
            yield args,ids,visible
    sills=list(variants(208,[(end,z) for end in (980,1030,1070) for z in (-5,1,8,20)],sweep))
    arches=list(variants(200,[(i,) for i in (0,4,6)],arch))
    if not sills or not arches:raise ValueError('No clear ribbon layout for this mask.')
    results=[]
    for cx in range(270,391,10):
        cy=int(room[:,cx].argmax())
        r=int((room[cy,cx]-margin)*scale/100)
        if r<22 or cx-r<228:continue
        dx,dy=sx-cx,sy-cy
        t=np.clip((-dx-r)/(cx-r-190),0,1)
        for spread in (9,14):
            ink=emblem(dx,dy,r,style)
            for j,k in enumerate((1,2,1)):
                axis=cy+(j-1)*(13+spread*t)
                ink[(dx<-r-5)&(abs(sy-axis)<4+4*t)]=k
            ink[panel!=115]=0
            if np.any((ink>0)&guard[v[sy,sx],u[sy,sx]]):continue
            for (end,z),sm,sv in sills:
                ink[sm]=sv
                for (width,),am,av in arches:
                    ink[am]=av
                    grid=np.zeros_like(p,dtype='uint8')
                    grid[sy,sx]=ink
                    dist=np.asarray(distribution(grid[40:266,40:974]))
                    affinity=float(np.sqrt(dist*target).sum())
                    impact=min(1.,np.count_nonzero(ink)/18000)
                    clearance=min(1.,(20-z)/24)*.5+.5*(1-width/10)
                    weights={'Balanced':(.32,.28,.28,.12),'Reference':(.7,.12,.15,.03),
                             'Clearance':(.12,.18,.1,.6)}[mode]
                    score=sum(a*b for a,b in zip(weights,(affinity,r/38,impact,clearance)))
                    results.append(dict(center=[cx,cy],radius=r,pad=float(room[cy,cx]-r),
                        spread=spread,end=end,depth=z,width=width,score=round(score,6),
                        similarity=round(affinity,5),coverage=int(np.count_nonzero(ink))))
    if not results:raise ValueError('No readable layout. Reduce the margin or increase size.')
    results.sort(key=lambda a:-a['score'])
    best=[]
    for item in results:
        if all(abs(item['center'][0]-b['center'][0])>=30 or
               bool(item['width'])!=bool(b['width']) for b in best):
            best.append(item)
        if len(best)==3:break
    if not 1<=choice<=len(best):raise ValueError('Choose an available candidate.')
    return best[choice-1],dict(evaluated=len(results),mode=mode,choice=choice,finalists=best)

# Original Solar Rift side elevation, normalized colour mass.
DEFAULT=[[[0.001504, 0.015038, 0.045614, 0.019549, 0.007018, 0.006516, 0.0, 0.0, 0.0, 0.0], [0.004511, 0.048622, 0.046617, 0.039599, 0.004511, 0.001003, 0.005013, 0.020551, 0.038095, 0.000501], [0.0, 0.0, 0.0, 0.02406, 0.055639, 0.022055, 0.004511, 0.001504, 0.073183, 0.014536], [0.0, 0.0, 0.0, 0.006516, 0.03609, 0.004511, 0.0, 0.0, 0.027569, 0.007519]], [[0.04812, 0.043108, 0.02005, 0.0, 0.000501, 0.0, 0.0, 0.0, 0.0, 0.0], [0.039599, 0.0, 0.019048, 0.03609, 0.082206, 0.010526, 0.010025, 0.004511, 0.001504, 0.0], [0.0, 0.0, 0.0, 0.01604, 0.037093, 0.013033, 0.0, 0.0, 0.0, 0.001003], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.000501, 0.035088]]]
