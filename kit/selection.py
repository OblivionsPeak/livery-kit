"""Compare candidate layouts in calibrated views, then finish the selected UV panels."""
import json
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from . import calibration as cal,concept,decompose,design,semantic,transfer_v5 as v5,multiview as mv

GROUPS={'fin and arch':[115,200,40],'nose':[125,130,135],'deck':[162,69,222,6],
        'fenders':[158,109],'sills':[208,25]}

def relief(im,inside):
    """Boundary instability at 3-pixel scale. Ignore the outside of UV islands."""
    bad=length=0
    for a,m in ((im,inside),(im.T,inside.T)):
        edge=(a[:,1:]!=a[:,:-1])&m[:,1:]&m[:,:-1]
        y,x=np.where(edge)
        valid=(y>=3)&(y<len(a)-3)
        y,x=y[valid],x[valid]
        if not len(y):continue
        # Track the nearest crossing along a contour, including diagonal runs.
        delta=[]
        for direction in [-3,3]:
            choices=np.arange(-5,6)
            hits=edge[y[:,None]+direction,np.clip(x[:,None]+choices,0,edge.shape[1]-1)]
            delta.append(choices[np.argmin(np.where(hits,abs(choices),20),1)])
        bad+=np.minimum(abs(delta[0]+delta[1]),3).sum()
        length+=len(y)
    return round(float(bad)/max(1,length),4),length

def repeat(views,colors):
    """Estimate spacing and envelope of repeated oblique blades on a wing or deck."""
    rgb=views['auto1']
    h,w=rgb.shape[:2]
    bright=(rgb.mean(2)>105)&(np.ptp(rgb,axis=2)<62)
    hits=[]
    for j in range(round(.07*h),round(.22*h)):
        spans=[(s[0].start,s[0].stop) for s in nd.find_objects(nd.label(bright[j])[0])
            if .31*w<s[0].start<.74*w and .012*w<s[0].stop-s[0].start<.085*w]
        if len(spans)<4:continue
        centers=np.mean(spans,1)
        gaps=np.diff(centers)
        if gaps.max()>2.7*gaps.min():continue
        hits.append((len(spans),j,spans))
    if len(hits)<max(3,int(.016*h)):return None
    n,j,spans=max(hits)
    x0=spans[0][0]/w
    x1=spans[-1][1]/w
    if not .14<x1-x0<.42:return None
    region=rgb[:int(.26*h),int(x0*w):int(x1*w)]
    chroma=np.ptp(region,axis=2)
    ink=region[(chroma>64)&(region.max(2)>108)]
    if len(ink)<.012*region.shape[0]*region.shape[1]:return None
    accent=int(np.linalg.norm(colors-np.median(ink,axis=0),axis=1).argmin())
    silver=int(np.linalg.norm(colors.astype(float)-[193,203,209],axis=1).argmin())
    if not accent or not silver or accent==silver:return None
    return dict(count=n,left=x0,right=x1,row=j/h,accent=accent,metal=silver)

def blades(seed,isl,params):
    out=seed.copy()
    green,gray=params['accent'],params['metal']
    # A shared curved centreline carries the sequence across the two deck halves.
    row,col=np.where(np.isin(isl,[162,69]))
    v=np.maximum(row,2047-row)
    t=(1400-col)/670
    contour=1512+21*t-78*t*t
    width=86*np.maximum(0,np.sin(np.pi*np.clip(t,0,1)))**.65
    z=(v-contour)/np.maximum(width,1)
    phase=(t-.081*z+.042*z*z)*params['count']
    band=(phase>0)&(phase<params['count'])&(t>0)&(t<1)&(abs(z)<1)&(phase%1>.09+.20*np.maximum(z,0)**3)
    a=np.zeros_like(row,'uint8')
    a[band]=gray
    a[band&(z<-.09)&(z>-.41)]=green
    out[row,col]=a
    out[np.isin(isl,[6,222])]=0
    return out

def regularize(seed,isl,colors,guard):
    """Fit broad colour fields with panel-local subpixel boundaries."""
    out=seed.copy()
    for panel,sl in enumerate(nd.find_objects(isl),1):
        if sl is None:continue
        inside=isl[sl]==panel
        patch=out[sl]
        if inside.sum()<300 or np.ptp(patch[inside])==0:continue
        near=nd.distance_transform_edt(~inside,return_distances=False,return_indices=True)
        ext=patch[tuple(near)]
        roles=np.unique(ext)
        sigma=4.5 if panel in [115,208,25,200,40,162,69,222,6] else 2.8
        votes=np.stack([nd.gaussian_filter((ext==i).astype('f'),sigma) for i in roles])
        patch[inside]=roles[votes.argmax(0)[inside]]
    out[guard]=0
    return out

def references(root,isl,guard,refs,mapped):
    result={}
    for k in ('side','auto1'):
        cam=concept.camera(root,cal.P217,k)
        u,v,p=cal.projected(cam,isl)
        yy,xx=np.indices(p.shape)
        if k=='side':
            x=1-(xx-30)/974
            y=(yy-40)/216
            use=np.isin(p,[115,200,208])
        else:
            j,i=np.where(cam['mask']>128)
            x=1-(yy-j.min())/np.ptp(j)
            y=(xx-i.min())/np.ptp(i)
            use=np.isin(p,[125,130,135,158,109,162,69,222,6])
        ref,valid,_=refs[k]
        use&=~guard[v,u]&(x>=0)&(x<=1)&(y>=0)&(y<=1)&mv.sample(valid,x,y)
        result[k]=(v[use],u[use],p[use],mv.sample(ref,x,y)[use],mv.sample(mapped[k][0],x,y)[use])
    return result

def evaluate(label,ids,observations,isl,semantic_label,protected,pattern=None):
    union=hit=artifact=removed=0
    for v,u,p,want,clean in observations.values():
        idx=np.isin(p,ids)
        got=label[v[idx],u[idx]]
        target=want[idx]
        use=(target>0)|(got>0)
        hit+=int(((target==got)&use).sum())
        union+=int(use.sum())
        exclude=(target!=clean[idx])
        artifact+=int(exclude.sum())
        removed+=int((exclude&(got==clean[idx])).sum())
    mask=np.isin(isl,ids)
    rough,length=relief(label,mask)
    similarity=hit/max(1,union)
    clearance=removed/max(1,artifact) if artifact>=25 else 1
    lock=mask&protected
    preservation=float((label[lock]==semantic_label[lock]).mean()) if lock.any() else 1.
    quality=1-min(1,rough/1.55)
    score=.44*similarity+.24*clearance+.32*quality
    if preservation<.93:score-=.55*(1-preservation)
    cadence=None
    if pattern is not None:
        # Compare component count and area regularity with the observed row.
        metal=np.isin(label,[pattern['metal'],pattern['accent']])&(isl==162)
        parts,n=nd.label(metal)
        areas=np.bincount(parts.ravel())[1:]
        areas=areas[areas>350]
        cadence=float(max(0,1-abs(len(areas)-pattern['count'])/pattern['count']))
        if len(areas):cadence/=1+float(areas.std()/areas.mean())
        score=.60*score+.40*cadence
    return dict(score=round(score,5),agreement=round(similarity,4),clearance=round(clearance,4),
        protected_detail=round(preservation,4),roughness=rough,edges=length,pattern_fit=cadence)

def select(root,d,isl,guard,views,colors,refs,mapped,raw,parts,report,linked=False):
    direct,_,_,_,_=design.project(root,isl,guard,refs)
    direct,_=design.smooth(direct,isl,len(colors))
    separated,_=design.smooth(raw,isl,len(colors))
    fitted=regularize(separated,isl,colors,guard)
    candidates={'direct':direct,'separated':separated,'smoothed':fitted}
    # Keep moved artwork and number clearance together with their receiving panels.
    yy,xx=np.ogrid[:2048,:2048]
    lock=np.zeros_like(guard)
    if parts['side'][0] or parts['side'][1] is not None:
        lock|=np.isin(isl,[115,200,40])&(direct!=separated)
    if report['reconstruction'].get('nose_badge') or report['reconstruction'].get('routed_stripe'):
        lock|=np.isin(isl,[125,130])&(direct!=separated)
    pattern=repeat(views,colors)
    if pattern:
        report['repeated_pattern']=pattern
        candidates['repeated']=blades(fitted,isl,pattern)
    observations=references(root,isl,guard,refs,mapped)
    result=fitted.copy()
    choices={}
    for group,ids in GROUPS.items():
        params=pattern if group=='deck' else None
        scores={}
        for name,labels in candidates.items():
            if name=='repeated' and not params:continue
            scores[name]=evaluate(labels,ids,observations,isl,separated,lock,
                params)
        # Reject a smooth field that achieves a low error by losing linework.
        reference=scores['separated']['edges']
        for item in scores.values():
            if reference>100 and item['edges']<.60*reference and not params:
                item['score']-=.25
        winner=max(scores,key=lambda k:scores[k]['score'])
        if linked and group=='sills' and parts['side'][0]:
            winner=max(('smoothed','separated'),key=lambda k:scores[k]['score'])
        use=np.isin(isl,ids)
        result[use]=candidates[winner][use]
        choices[group]=dict(winner=winner,candidates=scores)
    if pattern and choices['deck']['winner']=='repeated':
        # Continue the two dominant pattern colours onto broad side surfaces
        # only where the reference actually contains an arch sweep.
        refine_bands(result,views,isl,colors,pattern,report)
    if parts['side'][1] is not None:
        crest=parts['side'][1].copy()
        role=int(np.bincount(crest[crest>0]).argmax())
        white=int(colors.mean(axis=1).argmax())
        crest[(crest!=role)&(crest>0)]=white
        # Fill enclosed crest holes from the original luminance instead of
        # letting the body-colour quantizer drop narrow white strokes.
        rgb=views['side']
        for (l,t,r,b),m in semantic.components(refs['side'][0]==role,50):
            if (b-t,r-l)==crest.shape and l>.65*rgb.shape[1]:
                crest=np.where(rgb[t:b,l:r].mean(2)>146,white,role).astype('uint8')
                break
        # Repeat a framed emblem at the nose only if that hue occurs there.
        src=refs['auto1'][0]
        h,w=src.shape
        if (src[int(.39*h):int(.61*h),:int(.16*w)]==role).sum()>.001*h*w:
            row,col=np.where((isl==125)&~guard)
            ink=semantic.stamp(np.rot90(crest),col,row,1936,1023.5,33,40)
            valid=ink>0
            result[row[valid],col[valid]]=ink[valid]
            report['nose_crest']=True
        # Recover the source emblem after broad smoothing.
        proj=cal.projected(concept.camera(root,cal.P217,'side'),isl)
        row,col,x,y=decompose.surface(isl,proj,115)
        ink=semantic.stamp(crest,x,y,319,95,48,41)
        for rr in (row,2047-row):
            valid=(ink>0)&(isl[rr,col]==115)&~guard[rr,col]
            result[rr[valid],col[valid]]=ink[valid]
    report['selection']=choices
    result[guard]=0
    (d/'selection.json').write_text(json.dumps(choices,indent=2))
    return result

def coverage(clean,isl):
    # Estimate the signed boundary with smooth votes, then retain a narrow
    # fractional edge shared by paint and finish. Preserve sharp badge detail.
    second=clean.copy()
    opacity=np.zeros_like(clean,dtype='f')
    for panel,sl in enumerate(nd.find_objects(isl),1):
        if sl is None:continue
        inside=isl[sl]==panel
        patch=clean[sl]
        roles=np.unique(patch[inside])
        if len(roles)<2:continue
        near=nd.distance_transform_edt(~inside,return_distances=False,return_indices=True)
        ext=patch[tuple(near)]
        sig=2.75 if panel in (115,200,40,208,25,162,69,222,6) else 1.65
        votes=np.stack([nd.gaussian_filter((ext==k).astype('f'),sig) for k in roles])
        order=np.argsort(votes,axis=0)
        values=np.take_along_axis(votes,order,axis=0)
        first=roles[order[-1]]
        runner=roles[order[-2]]
        weight=np.clip(.5-(values[-1]-values[-2])*sig*.37,0,.5)
        second[sl][inside]=np.where(first==patch,runner,first)[inside]
        opacity[sl][inside]=np.where(first==patch,weight,1-weight)[inside]
    return second,opacity

def refine_bands(out,views,isl,colors,pattern,report):
    side=views['side']
    h,w=side.shape[:2]
    accent,metal=pattern['accent'],pattern['metal']
    # Require an accent rising from the sidepod to the top of the rear arch.
    dist=np.linalg.norm(side-colors[accent],axis=2)
    samples=[]
    for a,b,c,d in ((.50,.68,.65,.99),(.69,.82,.23,.67),(.83,.96,.27,.58)):
        y,x=np.where(dist[int(c*h):int(d*h),int(a*w):int(b*w)]<62)
        if len(x)<h*w*.0007:return
        samples.append(float(np.median(y)/h+c))
    if samples[0]-samples[1]<.16:return
    report['side_sweep']=samples
    y,x=np.ogrid[:2048,:2048]
    v=np.maximum(y,2047-y)
    # Fit an outer wheel lip from the actual island boundary.
    for p in (40,200):
        row,col=np.where(isl==p)
        vv=np.maximum(row,2047-row)
        edge=np.zeros(2048)
        np.maximum.at(edge,col,vv)
        anchors=np.where(edge>0)[0]
        edge=nd.gaussian_filter1d(np.interp(np.arange(2048),anchors,edge[anchors]),14)
        depth=edge[col]-vv
        belt=10+21*np.clip((col-565)/86,0,1)
        out[row,col]=np.where((depth>4)&(depth<belt),accent,0)
        tail=(col<386)&(depth>belt+8)&(depth<belt+30)
        out[row[tail],col[tail]]=metal
    # Anchor the sill sweep in panel coordinates, independent of wheel openings.
    zone=np.isin(isl,[25,208])&(x<1380)
    t=np.clip((x-662)/490,0,1)
    edge=1698+82*(1-(1-t)**3)-33*t**4
    out[zone]=0
    out[zone&(v>edge)&(x<1140)]=metal
    out[zone&(v>edge-15)&(v<edge)&(x<1150)]=accent
    # Reduce reflected metallic flecks inside large panels, retaining the
    # brightest material on the canopy where the sheet supports it.
    top=views['auto1']
    hh,ww=top.shape[:2]
    canopy=top[int(.33*hh):int(.67*hh),int(.39*ww):int(.53*ww)]
    if np.median(canopy.mean(2))>95:
        shell=isl==115
        out[shell]=0
        # Split the fairing and intake along smooth diagonals. The taper
        # ends below the leading edge of the upper scoop.
        boundary=865-.48*(v-1110)+.00048*(v-1110)**2
        out[shell&(x>boundary)&(v>1052)]=metal
        out[shell&(x>853)&(v<1065)]=accent
        stripe=593+.44*(v-1041)
        out[shell&(abs(x-stripe)<10)&(v<1208)]=accent
        out[(isl==135)]=metal
        wing=np.isin(isl,[158,109])
        # Merge duplicate patches from the mirror, leaving the foreground
        # accent to continue across the fender's leading edge.
        out[wing&(x<1630)]=0
        out[wing&(x>1680)&(out!=accent)]=np.where(
            np.isin(out[wing&(x>1680)&(out!=accent)],np.where(np.linalg.norm(colors.astype(float)-colors[accent],axis=1)<82)[0]),accent,0)
        # A second pass removes short disconnected fragments at panel seams.
        for panel in (125,130,109,158):
            for k in np.unique(out[isl==panel]):
                if not k:continue
                cc,_=nd.label((isl==panel)&(out==k))
                out[(cc>0)&(np.bincount(cc.ravel())[cc]<300)]=0
    # Preserve the repeated mark immediately ahead of the crest from the
    # reference itself. Detect a compact high-contrast neutral component.
    zone=(isl==115)&(x>650)&(x<810)&(v>1040)&(v<1190)

    roi=side[:int(.23*h),int(.59*w):int(.745*w)]
    gray=(np.ptp(roi,axis=2)<58)&(roi.mean(2)>85)
    options=list(semantic.components(nd.binary_closing(gray,iterations=1),max(15,gray.size*.05)))
    if options:
        (l,t,r,b),mask=max(options,key=lambda item:item[1].sum())
        if (r-l)>1.4*(b-t):
            patch=np.where(roi[t:b,l:r].mean(2)>128,metal,0)
            rows,cols=np.where(zone)
            ink=semantic.stamp(patch,cols,np.maximum(rows,2047-rows),730,1100,66,32)
            out[rows,cols]=ink

