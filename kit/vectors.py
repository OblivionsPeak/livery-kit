"""P217 vector fitting. Paths and the supersampled coverage use the same controls."""
import numpy as np
import cv2 as cv
from scipy import ndimage as nd
from . import semantic, concept, calibration as cal, decompose

def curve(contour, tolerance):
    """Keep pronounced turns as vertices. Fit a quadratic through each shallow turn."""
    pts=cv.approxPolyDP(contour,tolerance,True).reshape(-1,2).astype(float)
    if len(pts)<3:return None
    a,b=np.roll(pts,1,0)-pts,np.roll(pts,-1,0)-pts
    cosine=(a*b).sum(1)/np.maximum(1,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    smooth=cosine<-.43
    start=pts+(.44*smooth[:,None])*a
    end=pts+(.44*smooth[:,None])*b
    def xy(p):return '%.2f %.2f'%tuple(p+.5)
    path=[]
    poly=[]
    t=np.linspace(0,1,11)[1:,None]
    for i,(p,q,r) in enumerate(zip(start,pts,end)):
        path.append(('L' if i else 'M')+xy(p))
        poly.append(p)
        if smooth[i]:
            path.append('Q'+xy(q)+' '+xy(r))
            poly.extend((1-t)**2*p+2*t*(1-t)*q+t*t*r)
    return ''.join(path)+'Z',np.array(poly)

def continuity(root,clean,isl,views,colors,report):
    changes={}
    # A relocated graphic owns both the old footprint and the new one.
    if 'side_badge' in report['reconstruction']:
        changes['linked_sills']=True
        proj=cal.projected(concept.camera(root,cal.P217,'side'),isl)
        u,v,p=proj
        yy,xx=np.indices(p.shape)
        # Remove the isolated cap left on the rolled edge of the deck.
        hit=(p==162)&(xx>415)&(xx<565)&(yy>174)&(yy<197)
        labels,_=nd.label((isl==162)&(clean>0))
        for i in np.unique(labels[v[hit],u[hit]]):
            if not i:continue
            row,col=np.where(labels==i)
            if np.ptp(col)<280 and np.ptp(row)<126:
                clean[row,col]=0
                mirror=2047-row
                use=isl[mirror,col]==69
                clean[mirror[use],col[use]]=0
                changes['cleared_deck_cap']=int(len(row))
    if 'side_sweep' not in report or 'fin_crest' not in report['reconstruction']:return changes
    src=views['side']
    h,w=src.shape[:2]
    crop=src[round(.037*h):round(.187*h),round(.61*w):round(.745*w)]
    light=crop.mean(2)
    ink=(light>110)&(np.ptp(crop,axis=2)<64)
    y,x=np.where(ink)
    if len(x)<.08*ink.size or np.ptp(x)<1.55*np.ptp(y):return changes
    # Preserve the outline and internal negative space from the full bright mark.
    patch=light[y.min():y.max()+1,x.min():x.max()+1]
    white=int(colors.mean(1).argmax())
    patch=cv.resize(patch,None,fx=4,fy=4,interpolation=cv.INTER_CUBIC)
    lines=patch>111
    cc,_=nd.label(lines)
    for i,sl in enumerate(nd.find_objects(cc),1):
        if sl[0].stop-sl[0].start<.09*patch.shape[0]:lines[cc==i]=False
    patch=np.where(lines,white,0).astype('uint8')
    proj=cal.projected(concept.camera(root,cal.P217,'side'),isl)
    row,col,x,y=decompose.surface(isl,proj,115)
    cx,cy=512,91
    mark=semantic.stamp(patch,x,y,cx,cy,57,24)
    area=(abs(x-cx)<68)&(abs(y-cy)<34)
    for rr in (row,2047-row):
        ok=area&(isl[rr,col]==115)
        clean[rr[ok],col[ok]]=mark[ok]
    changes['fin_mark']=[cx,cy,57,24]
    return changes

def render(clean,isl,blocked,colors,path,detail=False,strength=0):
    # Work panel by panel to keep memory bounded. Fit neighbouring colours
    # against the original labels, then use a single coverage map for both TGAs.
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d">'%clean.shape[::-1]]
    second=clean.copy()
    alpha=np.zeros(clean.shape,'f')
    count=0
    for panel,sl in enumerate(nd.find_objects(isl),1):
        if sl is None:continue
        inside=(isl[sl]==panel)&~blocked[sl]
        base=clean[sl].copy()
        if not np.any(inside&(base>0)):continue
        h,w=base.shape
        x,y=sl[1].start,sl[0].start
        mask=inside.astype('uint8')
        clip=cv.findContours(mask,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
        boundary=''.join('M'+'L'.join('%d %d'%tuple(p) for p in c[:,0])+'Z' for c in clip)
        svg.append(f'<clipPath id="p{panel}"><path clip-rule="evenodd" d="{boundary}"/></clipPath>')
        svg.append(f'<g id="panel-{panel}" transform="translate({x} {y})" clip-path="url(#p{panel})">')
        scale=3
        raster=np.zeros((h*scale,w*scale),'uint8')
        # Extend across the cut line before tracing so curves run to the seam.
        near=nd.distance_transform_edt(~inside,return_distances=False,return_indices=True)
        ext=base[tuple(near)]
        roles,amount=np.unique(base[inside],return_counts=True)
        for k in roles[np.argsort(-amount)]:
            if not k:continue
            contours=cv.findContours((ext==k).astype('uint8'),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
            polys=[]
            commands=[]
            for c in contours:
                size=cv.contourArea(c)
                if size<2:continue
                fine=detail and panel in (115,125)
                tol=.55 if size<160 or fine else (1.15 if size<1100 else 3.2)
                if isinstance(strength,dict) and panel in strength:
                    from .shapes import trace
                    result=trace(c,tol,strength[panel])
                elif strength and panel in (158,109,200,40,208,25,162,69,222,6):
                    from .contours import fit
                    result=fit(c,tol,strength)
                else:result=curve(c,tol)
                if result is None:continue
                cmd,poly=result
                commands.append(cmd)
                polys.append(np.rint((poly+.5)*scale-.5).astype('int32'))
                count+=1
            if not polys:continue
            cv.fillPoly(raster,polys,int(k))
            cv.polylines(raster,polys,True,int(k),2)
            rgb='#%02x%02x%02x'%tuple(colors[k])
            svg.append(f'<path fill="{rgb}" fill-rule="evenodd" d="{"".join(commands)}"/>')
        svg.append('</g>')
        # Close only accidental cracks along shared colour boundaries.
        safe=nd.binary_erosion(ext>0,iterations=2)
        missing=(raster==0)&cv.resize(safe.astype('uint8'),(w*scale,h*scale),interpolation=cv.INTER_NEAREST).astype(bool)
        raster[missing]=cv.resize(ext,(w*scale,h*scale),interpolation=cv.INTER_NEAREST)[missing]
        votes=np.stack([cv.resize((raster==k).astype('f'),(w,h),interpolation=cv.INTER_AREA) for k in range(len(colors))])
        winner=votes.argmax(0)
        best=votes.max(0)
        np.put_along_axis(votes,winner[None],-1,axis=0)
        runner=votes.argmax(0)
        runner_weight=votes.max(0)
        clean[sl][inside]=winner[inside]
        second[sl][inside]=runner[inside]
        alpha[sl][inside]=(runner_weight/(best+runner_weight))[inside]
    path.write_text('\n'.join(svg+['</svg>']),encoding='utf8')
    return second,alpha,count
