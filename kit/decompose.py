"""P217 two-panel artwork in a common Paint Shop broadside coordinate system."""
import numpy as np
from scipy import ndimage as nd
from . import adaptive, transfer_v5 as v5

def surface(isl,projection,panel):
    u,v,p=projection
    row,col=np.where((isl==panel)&(np.arange(2048)[:,None]>=1024))
    if panel==200:
        # Scale and offset measured on the exposed outer wheel arch.
        x=1.02*col-252
        y=.98*row-1385-.012*(x-456)
    else:
        sy,sx=np.where((p==panel)&(v>=1024))
        size=np.array(p.shape[::-1])
        fit,_=v5.field(np.stack((u[sy,sx],v[sy,sx]),1),
                       np.stack((sx,sy),1)/size,row,col)
        px,py=(fit*size).T
        x=439+(px-310)*1.65
        y=96+(py-78)*1.62
        # The engine cover rolls away from the fin. Compensate for the
        # vertically compressed area below the measured diagonal crease.
        roll=np.clip((x-464)*.21,0,28)
        y-=roll*np.clip((y-121)/27,0,1)
    return row,col,x,y

def artwork(x,y,cx,cy,r,style,spread):
    from .geometry import emblem
    dx,dy=x-cx,y-cy
    a=emblem(dx,dy,r,style)
    # Fan out behind the disk. Preserve a keyline even at the curved edge.
    t=np.clip((cx-x)/(cx-230),0,1)
    for i,k in enumerate((1,2,1)):
        axis=cy-10-(cy-102)*t+(i-1)*(20+spread*t)
        band=(dx<0)&(dx*dx+dy*dy>(r+7)**2)&(abs(y-axis)<7+6*t)
        a[band]=k
    return a

def compose(isl,protected,projection,style,margin,scale,mode,reference,choice,extraction=None):
    render=artwork
    if extraction:
        from . import extract
        render=extract.renderer(extraction)
        style='Extracted'
    surfaces={i:surface(isl,projection,i) for i in (115,200)}
    # Use the observed broadside silhouette to penalize missing paint
    # and place negative space over the curved seam where possible.
    yy,xx=np.mgrid[25:275:2,210:631:2]
    seam=158+.00165*np.maximum(0,xx-445)**2
    mask=np.zeros((320,750),bool)
    guard=protected|protected[::-1]
    blocked=np.zeros_like(mask)
    for key,(row,col,x,y) in surfaces.items():
        valid=(x>=0)&(x<749)&(y>=0)&(y<319)
        idx=np.rint(y[valid]).astype(int),np.rint(x[valid]).astype(int)
        mask[idx]=True
        np.logical_or.at(blocked,idx,guard[row[valid],col[valid]])
    visible=nd.binary_closing(mask,iterations=3)[yy,xx]
    visible&=(yy>=37)&((xx-293)**2+(yy-301)**2>121**2)
    visible&=~nd.binary_dilation(blocked,iterations=margin)[yy,xx]
    target=np.array(reference if reference is not None else adaptive.DEFAULT)
    candidates=[]
    for cx in range(444,505,12):
        for cy in range(138,163,6):
            for radius in (88,98,106,114):
                r=round(radius*scale/100)
                pad=min(cy-r-37,np.hypot(cx-293,cy-301)-121-r,251-cy-r,
                        np.hypot(cx-634,cy-181)-36-r)
                if pad<margin:continue
                disk=(xx-cx)**2+(yy-cy)**2<=r*r
                for spread in (13,18):
                    a=render(xx,yy,cx,cy,r,style,spread)
                    ink=(a>0)&disk
                    lost=float((ink&~visible).sum()/max(1,ink.sum()))
                    if lost>.09:continue
                    join=(abs(yy-seam)<4)&disk
                    collision=float((join&ink).sum()/max(1,join.sum()))
                    grid=np.zeros((200,800),'uint8')
                    grid[0:125,47:258]=a*visible
                    sim=float(np.sqrt(np.array(adaptive.distribution(grid))*target).sum())
                    weights={'Balanced':(.37,.32,.23,.08),'Reference':(.65,.23,.09,.03),
                             'Clearance':(.1,.15,.35,.4)}[mode]
                    score=sum(w*z for w,z in zip(weights,(sim,r/114,1-collision,min(1,pad/20))))-lost
                    candidates.append(dict(center=[cx,cy],radius=r,spread=spread,score=round(score,5),
                        clearance=float(pad),hidden_fraction=round(lost,4),seam_ink_fraction=round(collision,4)))
    best=[]
    for c in sorted(candidates,key=lambda k:-k['score']):
        if all(abs(c['center'][0]-b['center'][0])>=24 or abs(c['radius']-b['radius'])>=9 for b in best):
            best.append(c)
        if len(best)==3:break
    if not 1<=choice<=len(best):raise ValueError('No such split layout. Try finalist 1 or reduce margin.')
    winner=best[choice-1]
    cx,cy=winner['center']
    r=winner['radius']
    out=np.zeros(isl.shape,'uint8')
    counts={}
    for key,(row,col,x,y) in surfaces.items():
        paint=render(x,y,cx,cy,r,style,winner['spread'])
        if key==200:paint[x<cx-r]=0
        paint[guard[row,col]]=0
        out[row,col]=paint
        counts[str(key)]=int(np.count_nonzero(paint))
    if not min(counts.values()):raise ValueError('Artwork must reach both panels.')
    return out,dict(style=style,side_center=[cx,cy],radius=r,clearance_px=winner['clearance'],
        coordinate_system='P217 broadside 0.9',panels=counts,evaluated=len(candidates),
        choice=choice,mode=mode,finalists=best)

def preview(isl,projection,labels,colors):
    """Reproject the two actual painted UV islands at the fitted viewing angle."""
    from PIL import Image
    rgb=np.full((300,740,3),[32,34,42],dtype='uint8')
    for key in (115,200):
        row,col,x,y=surface(isl,projection,key)
        ok=(x>=0)&(x<739)&(y>=0)&(y<299)
        at=np.rint(y[ok]).astype(int),np.rint(x[ok]).astype(int)
        layer=np.full(rgb.shape[:2],-1,dtype=int)
        layer[at]=labels[row[ok],col[ok]]
        dist,near=nd.distance_transform_edt(layer<0,return_indices=True)
        valid=dist<=2
        if key==200:
            yy,xx=np.indices(layer.shape)
            valid&=(yy>=158+.00165*np.maximum(0,xx-445)**2)
        rgb[valid]=np.array(colors)[layer[tuple(near)][valid]]
    return Image.fromarray(rgb[10:280,145:725]).resize((754,351),Image.Resampling.LANCZOS)

