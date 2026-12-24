"""Arc-length contour fitting and paired P217 panel selection."""
import json
import re
import cv2 as cv
import numpy as np
from scipy import ndimage as nd
from . import vectors, selection, critic

GROUPS={'fenders':(158,109),'flanks':(200,40,208,25),'deck':(162,69),'shoulders':(222,6)}

def fit(c,tol,strength):
    """Resample at equal distances. Pin only turns supported at two scales."""
    if tol<1.15 or cv.contourArea(c)<320:
        return vectors.curve(c,tol)
    p=c[:,0].astype(float)
    p=np.vstack((p,p[0]))
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    n=int(dist[-1])
    if n<56:return vectors.curve(c,tol)
    s=np.arange(n)*dist[-1]/n
    points=np.column_stack([np.interp(s,dist,v) for v in p.T])
    def turn(span):
        a=points-np.roll(points,span,axis=0)
        b=np.roll(points,-span,axis=0)-points
        return (a*b).sum(1)/np.maximum(1,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    bend=turn(8)
    anchors=np.where((bend<.37)&(turn(16)<.51)&(bend==nd.minimum_filter1d(bend,13,mode='wrap')))[0]
    # Collapse plateaus to a single corner.
    anchors=anchors[np.diff(np.r_[-10,anchors])>5]
    smooth=nd.gaussian_filter1d(points,strength,axis=0,mode='wrap')
    if len(anchors):
        lock=np.ones(n,bool)
        lock[anchors]=False
        weight=np.minimum(1,nd.distance_transform_edt(np.tile(lock,3))[n:2*n]/(strength*2))[:,None]
        smooth=points+(smooth-points)*weight
    indices=np.arange(0,n,6)
    if len(anchors):indices=indices[weight[indices,0]*strength*2>=3]
    idx=np.union1d(indices,anchors)
    q=smooth[idx]
    if len(q)<4:return vectors.curve(c,tol)
    tangent=(np.roll(q,-1,0)-np.roll(q,1,0))/6
    tangent[np.isin(idx,anchors)]=0
    def xy(p):return '%.2f %.2f'%tuple(p+.5)
    path=['M'+xy(q[0])]
    poly=[]
    t=np.arange(5)[:,None]/5
    for a,b,u,v in zip(q,np.roll(q,-1,0),tangent,np.roll(tangent,-1,0)):
        path.append('C'+xy(a+u)+' '+xy(b-v)+' '+xy(b))
        poly.append((1-t)**3*a+3*t*(1-t)**2*(a+u)+3*t*t*(1-t)*(b-v)+t**3*b)
    return ''.join(path)+'Z',np.vstack(poly)

def taper(seed,isl,pattern):
    # Reuse the measured pitch. Narrow each blade towards its outer tip.
    row,col=np.where(np.isin(isl,[162,69]))
    t=(1400-col)/670
    width=86*np.sin(np.pi*np.clip(t,0,1))**.65
    z=(np.maximum(row,2047-row)-(1512+21*t-78*t*t))/np.maximum(width,1)
    phase=(t-.081*z+.042*z*z)*pattern['count']
    tip=np.maximum(0,z)
    fraction=phase%1
    band=(phase>0)&(phase<pattern['count'])&(t>0)&(t<1)&(abs(z)<1)
    band&=(fraction>.09+.56*tip**5)&(fraction<1-.35*tip**6)
    remove=(z>0)&~band&(seed[row,col]==pattern['metal'])
    seed[row[remove],col[remove]]=0

def paths(svg):
    return {int(k):v for v,k in re.findall(r'(<clipPath id="p(\d+)">.*?</g>)',svg,re.S)}

def stable(a,b,mask):
    # Keep significant colors and avoid shaving off fine stripes.
    ca,cb=[np.bincount(x[mask],minlength=256)[1:] for x in (a,b)]
    return bool(np.all(abs(ca-cb)<=np.maximum(20,ca*.12)))

def lip_safe(base,test,view):
    u,v,p=view[:3]
    a,b=[x[v[p==162],u[p==162]] for x in (base,test)]
    # Only allow tapering existing blades, with subpixel drift at their borders.
    return np.sum((a==0)&(b>0))<=.01*a.size and np.sum(a!=b)<=.09*a.size

def reconstruct(root,d,isl,surfaces,blocked,refs,colors,seed,base,second,alpha,report):
    out=d/'contours'
    out.mkdir(exist_ok=True)
    target=d/'art/artwork.svg'
    original=target.read_text(encoding='utf8')
    pieces=paths(original)
    views=critic.observations(root,d,isl,blocked,refs)
    current=base.copy()
    scores=critic.evaluate(current,views)
    audit=dict(before=scores,attempts=[],selected={})
    repeat=report.get('selection',{}).get('deck',{}).get('winner')=='repeated'
    candidates=[]
    for strength in (3,6):
        trial=seed.copy()
        if repeat:taper(trial,isl,report['repeated_pattern'])
        trial[blocked]=0
        path=out/f'fit-{strength}.svg'
        other,coverage,_=vectors.render(trial,surfaces,blocked,colors,path,'fin_crest' in report['reconstruction'],strength)
        candidates.append((strength,trial,other,coverage,paths(path.read_text(encoding='utf8'))))
    for group,ids in GROUPS.items():
        zone=np.isin(surfaces,ids)&~blocked
        interior=nd.binary_erosion(zone,iterations=6)
        rough,length=selection.relief(current,interior)
        if length<100:continue
        best=rough
        winner=None
        for strength,trial,other,coverage,svg in candidates:
            test=current.copy()
            test[zone]=trial[zone]
            after=critic.evaluate(test,views)
            value,_=selection.relief(test,interior)
            reason='eligible'
            if value>=rough-.002:reason='no smoothing gain'
            elif not stable(current,test,zone):reason='color area'
            elif critic.shelf_changes(current,test,views['side']) and not (repeat and group=='deck' and lip_safe(current,test,views['side'])):reason='deck lip'
            elif min(after[k]-scores[k] for k in scores)<-.18:reason='reference loss'
            audit['attempts'].append(dict(group=group,strength=strength,roughness=[rough,value],scores=after,reason=reason))
            if reason=='eligible' and value<best:
                best=value
                winner=(strength,test,other,coverage,svg,after)
        if winner:
            strength,current,other,coverage,svg,scores=winner
            second[zone]=other[zone]
            alpha[zone]=coverage[zone]
            for panel in ids:
                if panel in svg:pieces[panel]=svg[panel]
            audit['selected'][group]=strength
    audit['after']=scores
    audit['tapered']=repeat and 'deck' in audit['selected']
    target.write_text(re.sub(r'<clipPath id="p(\d+)">.*?</g>',lambda m:pieces[int(m[1])],original,flags=re.S),encoding='utf8')
    report['contours']=audit
    (d/'contours.json').write_text(json.dumps(audit,indent=2))
    return current,second,alpha

