"""Compare calibrated P217 panel edits against an unmodified vector build."""
import json
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageDraw
from . import calibration as cal,concept,multiview as mv,local_review,vectors

# Native camera regions. Keep the linked arch/sill, cockpit and emblem sites out.
ZONES=(('front flank','side',208,(843,141,983,255)),
       ('tail','side',200,(48,136,220,241)),
       ('front fender','auto1',158,(0,482,408,754)),
       ('nose shoulders','auto1',125,(98,576,323,726)),
       ('rear deck','auto1',162,(0,130,408,405)))

def observations(root,d,isl,protected,refs):
    obs={}
    for key in ('side','auto1'):
        cam=concept.camera(root,cal.P217,key)
        u,v,p=cal.projected(cam,isl)
        yy,xx=np.indices(p.shape)
        if key=='side':
            x=1-(xx-30)/974
            y=(yy-40)/216
        else:
            j,i=np.where(cam['mask']>128)
            x=1-(yy-j.min())/np.ptp(j)
            y=(xx-i.min())/np.ptp(i)
        ref,valid,_=refs[key]
        want=mv.sample(ref,x,y)
        art=mv.sample(np.asarray(Image.open(d/f'art/{key}-classes.png')),x,y)==0
        good=(p>0)&~protected[v,u]&mv.sample(valid,x,y)&(x>=0)&(x<=1)&(y>=0)&(y<=1)
        obs[key]=(u,v,p,want,good,art,xx,yy)
    return obs

def evaluate(label,views):
    result={}
    for key,(u,v,p,want,good,art,xx,yy) in views.items():
        got=label[v,u]
        sub=good&np.isin(p,[115,200,208] if key=='side' else [125,130,135,158,109,162,69,222,6])
        active=sub&((got!=0)|(want!=0))
        result[key]=round(100*np.sum(active&(got==want)).item()/max(1,int(active.sum())),4)
    return result

def error(label,v,u,target,mask):
    return int(np.sum((label[v,u]!=target)&mask))

def alternatives(seed,isl,blocked,obs,zone,colors):
    name,key,panel,(l,t,r,b)=zone
    u,v,p,want,good,art,x,y=obs[key]
    region=(x>=l)&(x<r)&(y>=t)&(y<b)&(p==panel)&(v>=1024)&good&art
    # Avoid copying grey wheel wells, lighting, registration numbers and reflections.
    palette=colors.astype(float)
    vivid=(np.ptp(palette,axis=1)>56)&(np.linalg.norm(palette-palette[0],axis=1)>75)
    allowed=region&((want==0)|vivid[want])
    if allowed.sum()<140 or np.sum(allowed&vivid[want])<36:return []
    hold=((x+2*y)%5==0)
    train=allowed&~hold
    if error(seed,v,u,want,train)<32:return []
    row=np.maximum(v[train],2047-v[train])
    col=u[train]
    r0,r1=max(1024,row.min()-28),min(2048,row.max()+29)
    c0,c1=max(0,col.min()-28),min(2048,col.max()+29)
    sl=np.s_[r0:r1,c0:c1]
    mirror=np.s_[2048-r1:2048-r0,c0:c1]
    patch=seed[sl]
    partner={208:25,200:40,158:109,125:125,162:69}[panel]
    valid=(isl[sl]==panel)&(isl[mirror][::-1]==partner)&~blocked[sl]&~blocked[mirror][::-1]
    # Preserve neutral trim and rare detail even inside a candidate.
    valid&=(patch==0)|vivid[patch]
    idx=row-r0,col-c0
    role=want[train]
    options=[]
    observed=np.unique(role)
    for sigma in (3.,6.,11.):
        votes=[]
        for k in observed:
            field=np.zeros(patch.shape,'f')
            np.add.at(field,idx,(role==k).astype('f'))
            votes.append(nd.gaussian_filter(field,sigma))
        votes=np.stack(votes)
        density=votes.sum(0)
        winner=observed[votes.argmax(0)]
        confidence=votes.max(0)/np.maximum(density,.00001)
        for mode in ('recover','reshape'):
            change=valid&(density>.026)&(confidence>.56)&(winner!=patch)
            if mode=='recover':change&=(patch==0)&(winner!=0)
            # Require connected evidence before extending an accent.
            cc,n=nd.label(change)
            change&=np.bincount(cc.ravel())[cc]>=50
            if change.sum()<85:continue
            revised=patch.copy()
            revised[change]=winner[change]
            old_area=int(np.sum((patch>0)&valid))
            new_area=int(np.sum((revised>0)&valid))
            if new_area<old_area*.86 or change.sum()>valid.sum()*.51:continue
            candidate=seed.copy()
            candidate[sl][change]=winner[change]
            candidate[mirror][::-1][change]=winner[change]
            gain=error(seed,v,u,want,train)-error(candidate,v,u,want,train)
            check=error(seed,v,u,want,allowed&hold)-error(candidate,v,u,want,allowed&hold)
            if gain>=24 and check>=5:
                options.append((gain,check,mode,sigma,candidate,allowed&hold))
    return options

def approve(before,after,held_gain):
    return held_gain>=5 and min(after[k]-v for k,v in before.items())>=0 and sum(after.values())-sum(before.values())>=.06

def comparison(zone,obs,colors,old,new):
    name,key,panel,box=zone
    u,v,p,want,good,art,_,_=obs[key]
    # Focus the vote on the changed area with context on every side.
    delta=(old[v,u]!=new[v,u])&(p==panel)&good
    y,x=np.where(delta)
    if len(y):
        left,top,right,bottom=box
        inside=(x>=left)&(x<right)&(y>=top)&(y<bottom)
        if inside.any():
            x,y=x[inside],y[inside]
            box=(max(0,x.min()-24),max(0,y.min()-24),min(p.shape[1],x.max()+25),min(p.shape[0],y.max()+25))
    board=Image.new('RGB',(900,310),'#161d29')
    draw=ImageDraw.Draw(board)
    for i,(title,label) in enumerate([('Reference',want),('1   Previous',old[v,u]),('2   Proposed',new[v,u])]):
        rgb=colors[label].copy()
        rgb[(p!=panel)|~good]=[43,55,68]
        pic=Image.fromarray(rgb).crop(box)
        if key=='auto1':pic=pic.transpose(Image.Transpose.ROTATE_270)
        pic=pic.resize((int(pic.width*min(284/pic.width,265/pic.height)),int(pic.height*min(284/pic.width,265/pic.height))),Image.Resampling.NEAREST)
        board.paste(pic,(i*300+(300-pic.width)//2,36+(264-pic.height)//2))
        draw.text((i*300+12,10),title+'   /   '+name,fill='white')
    return board

def vote(board):
    prompt=('This is a visual matching task. There are three images from left to right. '
            'The first is a target. Which candidate more closely matches its colored shapes? '
            'Answer with the single digit 1 for the middle image or 2 for the right image. '
            'If they look identical answer X.')
    try:
        raw=local_review.request([local_review.encode(board)],prompt)['summary'].strip().upper().rstrip('.')
        return {'1':'A','2':'B','X':'0','A':'A','B':'B','0':'0'}.get(raw,'invalid')
    except Exception as exc:
        return 'unavailable '+type(exc).__name__

def shelf_changes(old,new,side):
    # The plan view wraps over the vertical lip. Its projection is excluded
    # from normal side scoring, so explicitly veto overwrites on that lip.
    u,v,p=side[:3]
    visible=p==162
    return int(np.count_nonzero(old[v[visible],u[visible]]!=new[v[visible],u[visible]]))

def refine(root,d,isl,surfaces,blocked,refs,colors,seed,baseline,second,alpha,report,use_ai,contour=False,shape_fit=False):
    protect=blocked.copy()
    yy,xx=np.ogrid[:2048,:2048]
    protect|=(isl==115)|((isl==125)&(abs(yy-1023.5)<68))|np.isin(isl,[135,130])
    protect|=np.isin(isl,[208,25])&(xx<1490)
    if report.get('repeated_pattern'):protect|=np.isin(isl,[162,69])
    obs=observations(root,d,isl,protect,refs)
    out=d/'critic'
    out.mkdir(exist_ok=True)
    current=baseline
    initial=evaluate(baseline,obs)
    scores=initial
    audit=dict(start=initial,attempts=[],ai_requested=bool(use_ai),accepted=[])
    used=set()
    ai_tried=False
    detail='fin_crest' in report['reconstruction']
    for step in range(3):
        ranked=[]
        for zone in ZONES:
            if zone[0] in used:continue
            proposals=alternatives(seed,isl,protect,obs,zone,colors)
            if proposals:
                candidate=max(proposals,key=lambda a:a[0])
                ranked.append((zone,candidate,len(proposals)))
        if not ranked:break
        zone,(gain,check,mode,sigma,next_seed,hold),num=max(ranked,key=lambda a:a[1][0])
        name,key=zone[:2]
        used.add(name)
        trial=next_seed.copy()
        svg=out/f'candidate-{step+1}.svg'
        runner,blend,count=vectors.render(trial,surfaces,blocked,colors,svg,detail)
        after=evaluate(trial,obs)
        u,v,_,want,*_=obs[key]
        held=error(current,v,u,want,hold)-error(trial,v,u,want,hold)
        board=comparison(zone,obs,colors,current,trial)
        board.save(out/f'pass-{step+1}.png')
        decision=approve(scores,after,held)
        reason='passed' if decision else 'score gate'
        if np.any(trial[protect]!=current[protect]):
            decision=False
            reason='protected pixels'
        shared=shelf_changes(current,trial,obs['side'])
        if shared:
            decision=False
            reason='visible deck lip'
        choice='off' if not use_ai else 'not requested this pass'
        if use_ai and not ai_tried and (decision or (not shared and len(ranked)==1)):
            ai_tried=True
            choice=vote(board)
            if choice=='A' and decision:
                decision=False
                reason='model preferred previous'
        audit['attempts'].append(dict(region=name,method=mode,sigma=sigma,options=num,
            train_gain=gain,held_gain=held,lip_changes=shared,before=scores,after=after,model=choice,keep=bool(decision),reason=reason))
        if decision:
            current,second,alpha=trial,runner,blend
            seed,scores=next_seed,after
            report['vector']['contours']=count
            (d/'art/artwork.svg').write_bytes(svg.read_bytes())
            audit['accepted'].append(name)
    audit['end']=scores
    report['critic']=audit
    (d/'critic.json').write_text(json.dumps(audit,indent=2))
    if contour:
        from . import contours
        args=root,d,isl,surfaces,blocked,refs,colors,seed
        current,second,alpha=contours.reconstruct(*args,current,second,alpha,report)
        if shape_fit:
            from . import shapes
            return shapes.reconstruct(*args,current,second,alpha,report)
    return current,second,alpha

