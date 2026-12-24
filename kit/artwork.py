"""Rebuild connected reference marks in image space, then project and validate in UV."""
import json,re
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from PIL import Image
from . import shapes,critic,contours,selection,vectors,calibration as cal,concept,transfer_v5 as v5

GROUPS={'nose':(125,),'hood':(130,),'fenders':(158,109),'shoulders':(222,6),'flanks':(200,40,208,25)}

def components(rgb,labels,valid,classes,palette):
    """Keep complete strokes including enclosed background. Reject isolated glints."""
    palette=np.asarray(palette,float)
    bright=(np.ptp(palette,axis=1)>54)|(palette.mean(1)>226)
    bright&=(np.linalg.norm(palette-palette[0],axis=1)>78)&(palette.max(1)>125)
    distance,nearest=cKDTree(palette).query(rgb)
    trusted=valid&(classes==0)
    source=labels.copy()
    raw=trusted&(distance<35)&bright[nearest]
    source[raw]=nearest[raw]
    keep=np.zeros_like(labels)
    stats=[]
    for k in np.where(bright)[0]:
        # Closing identifies related fragments. Original pixels retain the negative spaces.
        ink=(source==k)&trusted
        family=nd.binary_closing(ink,iterations=2)
        cc,n=nd.label(family|ink,np.ones((3,3),int))
        for i,box in enumerate(nd.find_objects(cc),1):
            part=(cc[box]==i)&ink[box]
            h,w=part.shape
            area=int(part.sum())
            if area<max(12,labels.size*.00006) or max(h,w)<8:continue
            thin=area/max(h,w)<5
            if thin and max(h,w)<17:continue
            keep[box][part]=k
            holes=int((nd.binary_fill_holes(part)&~part).sum())
            stats.append(dict(role=int(k),pixels=area,thin=thin,holes=holes,
                         box=[box[1].start,box[0].start,box[1].stop,box[0].stop]))
    evidence=trusted&((keep>0)|((source==0)&(distance<60)))
    return keep,evidence,stats

def field(root,isl,key,panel,obs,shape):
    """Interpolate camera coordinates within an island, omitting a spatial check set."""
    u,v,p,_,_,_,x,y=obs
    hold=((x//4+2*(y//4))%5==0)
    train=(p==panel)&~hold
    if train.sum()<80:return
    cam=concept.camera(root,cal.P217,key)
    if 'verified' in cam:train&=cam['verified']>128
    if train.sum()<80:return
    row,col=np.where(isl==panel)
    xy,gap=v5.field(np.stack([u[train],v[train]],1),np.stack([x[train],y[train]],1),row,col)
    if key=='side':
        sx=1-(xy[:,0]-30)/974
        sy=(xy[:,1]-40)/216
    else:
        j,i=np.where(cam['mask']>128)
        sx=1-(xy[:,1]-j.min())/np.ptp(j)
        sy=(xy[:,0]-i.min())/np.ptp(i)
    ok=(gap<14)&(sx>=0)&(sx<=1)&(sy>=0)&(sy<=1)
    return row[ok],col[ok],(sy[ok]*(shape[0]-1),sx[ok]*(shape[1]-1))

def project(root,d,isl,blocked,views,refs,obs,colors,base,report,out):
    palette=report['reference']['palette_before']
    plus=base.copy()
    replace=base.copy()
    stats={}
    for key,panels in [('side',(200,208)),('auto1',(125,130,158,109,222,6))]:
        labels,valid,_=refs[key]
        classes=np.asarray(Image.open(d/f'art/{key}-classes.png'))
        source,safe,stats[key]=components(views[key],labels,valid,classes,palette)
        Image.fromarray(colors[source]).save(out/f'{key}-marks.png')
        if not source.any():continue
        # Interpolate coincident edges from the same source field across UV cuts.
        sigma=max(.55,labels.shape[1]/1350)
        roles=np.unique(source)
        layers=[nd.gaussian_filter(((source==k)&safe).astype('f'),sigma) for k in roles]
        for panel in panels:
            result=field(root,isl,key,panel,obs[key],labels.shape)
            if result is None:continue
            row,col,coords=result
            votes=np.array([nd.map_coordinates(a,coords,order=1) for a in layers])
            winner=roles[votes.argmax(0)]
            valid=(votes.max(0)>.47)&(votes.sum(0)>.68)
            if key=='side':
                # Keep the linked stripe and crest clear of independent side repairs.
                if report.get('side_sweep'):valid&=(col>1490)|(col<480)
                if 'side_badge' in report['reconstruction']:valid&=col>1440
            if panel==125:valid&=abs(row-1023.5)>66
            if panel in (125,130) and report['reconstruction'].get('routed_stripe'):
                # The two halves of the number bypass belong to a single path.
                valid&=(winner!=report['reconstruction']['routed_stripe'])&(base[row,col]!=report['reconstruction']['routed_stripe'])
            for rr,dest in [(row,panel)]+([(2047-row,v5.PAIRS[panel])] if key=='side' else []):
                use=valid&(isl[rr,col]==dest)&~blocked[rr,col]
                add=use&(base[rr,col]==0)&(winner>0)
                plus[rr[add],col[add]]=winner[add]
                edit=use&((winner>0)|np.isin(base[rr,col],roles[1:]))
                replace[rr[edit],col[edit]]=winner[edit]
    return stats,plus,replace

def withheld(a,b,obs,ids):
    gain=0
    for u,v,p,want,good,art,x,y in obs.values():
        check=good&art&np.isin(p,ids)&((x//4+2*(y//4))%5==0)
        r,c=v[check],u[check]
        gain+=int(np.sum(a[r,c]!=want[check]))-int(np.sum(b[r,c]!=want[check]))
    return gain

def reconstruct(root,d,isl,surfaces,blocked,views,refs,colors,base,second,alpha,report):
    out=d/'reconstruction'
    out.mkdir(exist_ok=True)
    obs=critic.observations(root,d,isl,blocked,refs)
    marks,plus,replace=project(root,d,isl,blocked,views,refs,obs,colors,base,report,out)
    target=d/'art/artwork.svg'
    original=target.read_text(encoding='utf8')
    pieces=contours.paths(original)
    active=np.isin(surfaces,sum(GROUPS.values(),()))
    panels=np.where(active,surfaces,0)
    candidates=[]
    smooth=replace.copy()
    broad=replace.copy()
    blended=replace.copy()
    for panel,sl in enumerate(nd.find_objects(panels),1):
        if sl is None:continue
        valid=(panels[sl]==panel)&~blocked[sl]
        if not valid.any():continue
        nearest=nd.distance_transform_edt(~valid,return_indices=True,return_distances=False)
        patch=replace[sl][tuple(nearest)]
        roles=np.unique(patch)
        for sigma,layer in ((3.2,smooth),(6.0,broad),(9.0,blended)):
            votes=np.stack([nd.gaussian_filter((patch==k).astype('f'),sigma) for k in roles])
            sm=roles[votes.argmax(0)]
            layer[sl][valid]=sm[valid]
    for mode,trial in [('extend',plus),('refit',replace),('flow',smooth),('sweep',broad),('broad',blended)]:
        path=out/f'{mode}.svg'
        # Preserve small counters and thin lines with a fine path fit.
        other,coverage,_=vectors.render(trial,panels,blocked,colors,path,False,{"flow":6,"sweep":8,"broad":10}.get(mode,3))
        candidates.append((mode,trial,other,coverage,contours.paths(path.read_text(encoding='utf8'))))
    current=base.copy()
    scores=critic.evaluate(current,obs)
    audit=dict(before=scores,attempts=[],selected={},marks=marks)
    for group,ids in GROUPS.items():
        zone=np.isin(surfaces,ids)&~blocked
        interior=nd.binary_erosion(zone,iterations=6)
        rough,length=selection.relief(current,interior)
        edge=shapes.boundary(current,obs,ids)
        winner=None
        best=.08
        for mode,trial,other,coverage,svg in candidates:
            test=current.copy()
            test[zone]=trial[zone]
            after=critic.evaluate(test,obs)
            value,_=selection.relief(test,interior)
            fit=shapes.boundary(test,obs,ids)
            delta=sum(after.values())-sum(scores.values())
            held=withheld(current,test,obs,ids)
            merit=delta+.09*(fit-edge)-5*(value-rough)
            reason='eligible'
            if group in ('nose','hood') and report['reconstruction'].get('routed_stripe'):
                reason='number bypass'
            elif group=='nose' and (report['reconstruction'].get('nose_badge') or report.get('nose_crest')):
                reason='central artwork'
            elif min(after[k]-scores[k] for k in scores)<0 or delta<.04:reason='color agreement'
            elif held<5:reason='withheld samples'
            elif fit<edge-.25:reason='boundary loss'
            elif value>rough+.10:reason='unstable edges'
            elif np.sum(test[zone]>0)<.86*np.sum(current[zone]>0):reason='lost coverage'
            elif merit<=.08:reason='insufficient gain'
            audit['attempts'].append(dict(group=group,mode=mode,roughness=[rough,value],boundary=[edge,fit],held=held,
                gain=round(delta,4),reason=reason))
            if reason=='eligible' and merit>best:
                best=merit
                winner=mode,test,other,coverage,svg,after
        if winner:
            mode,current,other,coverage,svg,scores=winner
            second[zone]=other[zone]
            alpha[zone]=coverage[zone]
            for panel in ids:
                if panel in svg:pieces[panel]=svg[panel]
                elif panel in pieces:pieces[panel]=''
            audit['selected'][group]=mode
    audit['after']=scores
    target.write_text(re.sub(r'<clipPath id="p(\d+)">.*?</g>',lambda m:pieces.pop(int(m[1])),original,flags=re.S).replace('</svg>', '\n'.join(pieces.values())+'\n</svg>'),encoding='utf8')
    report['artwork']=audit
    (d/'artwork.json').write_text(json.dumps(audit,indent=2))
    return current,second,alpha

