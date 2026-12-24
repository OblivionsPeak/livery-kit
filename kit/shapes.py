"""Reference-guided shape families for the P217. No model or sheet identifiers required."""
import json,re
import numpy as np
import cv2 as cv
from scipy import ndimage as nd
from . import vectors,contours,critic,selection

def features(c):
    perimeter=cv.arcLength(c,True)
    q=cv.approxPolyDP(c,max(1.5,perimeter*.008),True)[:,0].astype(float)
    if len(q)<3:return 'detail'
    e=np.roll(q,-1,axis=0)-q
    lengths=np.linalg.norm(e,axis=1)
    direction=e/np.maximum(1,lengths[:,None])
    turns=(direction*np.roll(direction,1,axis=0)).sum(1)
    corners=int((turns<.34).sum())
    compact=4*np.pi*cv.contourArea(c)/max(1,perimeter**2)
    straight=lengths[lengths>perimeter*.12].sum()/perimeter
    if compact>.72 and corners<2:return 'round'
    if corners>=2 and straight>.43:return 'angular'
    if compact<.46 or straight<.4:return 'ribbon'
    return 'mixed'

def describe(labels):
    weights={}
    for k in np.unique(labels):
        if not k:continue
        for c in cv.findContours((labels==k).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            size=cv.contourArea(c)
            if size<max(40,labels.size*.0006):continue
            name=features(c)
            weights[name]=weights.get(name,0)+round(size**.5,2)
    return {k:round(v/sum(weights.values()),3) for k,v in weights.items()}

def trace(c,tol,style):
    if tol<1 or cv.contourArea(c)<360:return vectors.curve(c,tol)
    kind=features(c)
    if style=='feather':return contours.fit(c,tol,3)
    if kind=='round':return contours.fit(c,tol,4)
    if style=='angular' and kind in ('angular','mixed'):
        q=cv.approxPolyDP(c,min(6,max(tol,cv.arcLength(c,True)*.006)),True)[:,0].astype(float)
        if len(q)>2:
            return 'M'+'L'.join('%.2f %.2f'%tuple(p+.5) for p in q)+'Z',q
    return contours.fit(c,tol,8 if style=='ribbon' else 4)

def blade_field(row,col,pattern,params):
    shift,span,offset,width,lean,bow,taper,tip=params
    t=(1400+shift-col)/span
    size=width*np.sin(np.pi*np.clip(t,0,1))**.65
    z=(np.maximum(row,2047-row)-(1512+offset+21*t-78*t*t))/np.maximum(size,1)
    phase=(t-lean*z+bow*z*z)*pattern['count']
    f=(phase%1-.09)/.91
    limit=1-taper*np.maximum((tip-f)/tip,(f-tip)/(1-tip))
    use=(t>0)&(t<1)&(phase>0)&(phase<pattern['count'])&(f>0)&(z>=-1)&(z<=limit)
    return np.where(use,np.where((z>-.49)&(z<.02),pattern['accent'],pattern['metal']),0)

def register(obs,pattern,colors,base):
    """Fit one common spine, pitch, lean and asymmetric tip to both deck halves."""
    u,v,p,want,good,art,*_=obs['auto1']
    metal,accent=pattern['metal'],pattern['accent']
    rgb=colors.astype(float)
    neutral=(np.ptp(rgb,axis=1)<52)&(rgb.mean(1)>95)
    greens=np.linalg.norm(rgb-rgb[accent],axis=1)<73
    mask=np.isin(p,[162,69])&good&art&((want==0)|neutral[want]|greens[want])
    row,col=v[mask],u[mask]
    y=want[mask]
    if len(y)<600 or greens[y].sum()<80 or neutral[y].sum()<150:return None
    x,y_side,p_side=obs['side'][:3]
    lip=p_side==162
    lr,lc=y_side[lip],x[lip]
    maximum=int(np.sum(base[lr,lc]>0)*1.08)
    def score(params):
        a=blade_field(row,col,pattern,params)
        def iou(x,z):return int((x&z).sum())/max(1,int((x|z).sum()))
        excess=max(0,int((blade_field(lr,lc,pattern,params)>0).sum())-maximum)
        return .48*iou(a==metal,neutral[y])+.32*iou(a==accent,greens[y])+.20*iou(a>0,y>0)-excess/max(1,len(lr))
    params=[0,670,0,86,.081,.042,.38,.78]
    start=score(params)
    def optimize(params):
        for delta in (1,.5,.25):
            for i,step in enumerate([20,32,10,9,.024,.016,.075,.09]):
                choices=[]
                for k in (0,-1,1,-2,2):
                    tmp=params.copy()
                    tmp[i]+=step*delta*k
                    if .38<=tmp[6]<=.6 and .58<=tmp[7]<=.92 and 70<=tmp[3]<=116 and abs(tmp[2])<=32 and abs(tmp[0])<=68:
                        choices.append(tmp)
                params=max(choices,key=score)
        return params
    params=max([optimize(params),optimize([-48,690,18,80,.12,.01,.5,.85]),optimize([20,610,10,98,.06,.03,.45,.79])],key=score)
    return dict(parameters=params,start=round(start,5),end=round(score(params),5))

def feather(seed,isl,pattern,depth):
    # Work in the same curved deck coordinates as the repeat detector.
    row,col=np.where(np.isin(isl,[162,69]))
    t=(1400-col)/670
    width=86*np.sin(np.pi*np.clip(t,0,1))**.65
    z=(np.maximum(row,2047-row)-(1512+21*t-78*t*t))/np.maximum(width,1)
    phase=(t-.081*z+.042*z*z)*pattern['count']
    # Sloped flanks meet at an offset apex, leaning with the blade sweep.
    f=(phase%1-.09)/.91
    tip,power=(.66,1.) if depth<=.5 else (.8,1.6)
    limit=1-depth*np.maximum((tip-f)/tip,(f-tip)/(1-tip))**power
    trim=(z>limit)&(phase>0)&(phase<pattern['count'])&(seed[row,col]==pattern['metal'])
    seed[row[trim],col[trim]]=0

def edges(a,mask):
    hits=np.zeros_like(mask)
    hits[:,1:]|=(a[:,1:]!=a[:,:-1])&mask[:,1:]&mask[:,:-1]
    hits[1:]|=(a[1:]!=a[:-1])&mask[1:]&mask[:-1]
    return hits

def match(a,b):
    if not a.any() or not b.any():return 0.
    def close(edge,target):
        distance=cv.distanceTransform((~target).astype('uint8'),cv.DIST_L2,3)
        return float(np.exp(-.125*distance[edge]**2).mean())
    p,r=close(a,b),close(b,a)
    return round(200*p*r/max(1e-6,p+r),4)

def boundary(labels,observations,ids):
    values=[]
    for u,v,p,want,good,art,*_ in observations.values():
        mask=good&art&np.isin(p,ids)
        target=edges(want,mask)
        if target.sum()<30:continue
        values.append(match(edges(labels[v,u],mask),target))
    return round(float(np.mean(values)),4) if values else 0.

def reconstruct(root,d,isl,surfaces,blocked,refs,colors,seed,base,second,alpha,report):
    folder=d/'shapes'
    folder.mkdir(exist_ok=True)
    target=d/'art/artwork.svg'
    original=target.read_text(encoding='utf8')
    pieces=contours.paths(original)
    obs=critic.observations(root,d,isl,blocked,refs)
    profile={key:describe(ref[0]) for key,ref in refs.items()}
    repeat=report['selection']['deck']['winner']=='repeated'
    registration=register(obs,report['repeated_pattern'],colors,base) if repeat else None
    registered=registration and registration['end']>registration['start']+.04
    configs={}
    for group,ids in contours.GROUPS.items():
        weight=profile['side' if group=='flanks' else 'auto1']
        if group=='deck' and repeat:styles=('feather','feather')
        else:styles=('angular' if weight.get('angular',0)>.28 else 'round',
                     'ribbon' if weight.get('ribbon',0)>.12 else 'round')
        for panel in ids:configs[panel]=styles
    options=[]
    for i,depth in enumerate((.5,.62)):
        trial=seed.copy()
        if registered and i==1:
            row,col=np.where(np.isin(isl,[162,69]))
            trial[row,col]=blade_field(row,col,report['repeated_pattern'],registration['parameters'])
        elif repeat:feather(trial,isl,report['repeated_pattern'],depth)
        trial[blocked]=0
        path=folder/f'candidate-{i+1}.svg'
        style={k:v[i] for k,v in configs.items()}
        other,coverage,_=vectors.render(trial,surfaces,blocked,colors,path,'fin_crest' in report['reconstruction'],style)
        options.append((trial,other,coverage,contours.paths(path.read_text(encoding='utf8')),style,depth))
    current=base.copy()
    scores=critic.evaluate(current,obs)
    audit=dict(registration=registration,before=scores,profile=profile,attempts=[],selected={})
    for group,ids in contours.GROUPS.items():
        zone=np.isin(surfaces,ids)&~blocked
        interior=nd.binary_erosion(zone,iterations=6)
        rough,length=selection.relief(current,interior)
        if length<100:continue
        edge=boundary(current,obs,ids)
        best=.04
        winner=None
        for trial,other,coverage,svg,style,depth in options:
            kind=style[ids[0]]
            test=current.copy()
            test[zone]=trial[zone]
            after=critic.evaluate(test,obs)
            value,_=selection.relief(test,interior)
            fit=boundary(test,obs,ids)
            gain=sum(after.values())-sum(scores.values())+.30*(fit-edge)+4*(rough-value)
            reason='eligible'
            aligned=bool(registered and kind=='feather' and depth==.62)
            if aligned:
                # The repeated deck wraps down the side. Restrict net growth and require
                # a stronger edge match before allowing the row to move across the lip.
                u,v,p=obs['side'][:3]
                lip=p==162
                areas=[np.bincount(x[zone],minlength=256)[1:] for x in (current,test)]
                if np.any(abs(areas[1]-areas[0])>np.maximum(20,areas[0]*.16)):reason='color area'
                elif (test[v[lip],u[lip]]>0).sum()>1.10*(current[v[lip],u[lip]]>0).sum():reason='deck lip'
                elif fit<edge+1 or min(after[k]-scores[k] for k in scores)<0:reason='reference loss'
                elif value>rough+.035:reason='edge instability'
            elif not contours.stable(current,test,zone):reason='color area'
            elif critic.shelf_changes(current,test,obs['side']) and not (kind=='feather' and contours.lip_safe(current,test,obs['side'])):reason='deck lip'
            elif min(after[k]-scores[k] for k in scores)<0:reason='reference loss'
            elif value>rough+.035:reason='edge instability'
            elif fit<edge-.6:reason='edge misalignment'
            elif gain<=.04:reason='insufficient gain'
            name='registered feathers' if aligned else kind if kind!='feather' else f'feather {depth}'
            audit['attempts'].append(dict(group=group,style=name,roughness=[rough,value],boundary=[edge,fit],scores=after,gain=round(gain,4),reason=reason))
            if reason=='eligible' and gain>best:
                best=gain
                winner=(name,test,other,coverage,svg,after)
        if winner:
            name,current,other,coverage,svg,scores=winner
            second[zone]=other[zone]
            alpha[zone]=coverage[zone]
            for panel in ids:
                if panel in svg:pieces[panel]=svg[panel]
            audit['selected'][group]=name
    audit['after']=scores
    target.write_text(re.sub(r'<clipPath id="p(\d+)">.*?</g>',lambda m:pieces[int(m[1])],original,flags=re.S),encoding='utf8')
    report['shapes']=audit
    (d/'shapes.json').write_text(json.dumps(audit,indent=2))
    return current,second,alpha

