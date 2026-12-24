"""Local P217 design analysis, projection and inspection. No per-livery profiles."""
import json
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from PIL import Image
from . import concept, transfer_v5 as v5, calibration as cal, multiview as mv

def detect(im):
    from .sheet_layout import panels,plausible
    boxes=detect_bands(im)
    if plausible(boxes):return boxes
    return panels(im)

def detect_bands(im):
    a=np.asarray(im.convert('RGB'),dtype='f')
    vivid=np.ptp(a,axis=2)>42
    runs=nd.find_objects(nd.label(nd.binary_closing(vivid.mean(1)>.04,iterations=3))[0])
    bands=[s[0] for s in runs if s[0].stop-s[0].start>.11*im.height]
    if len(bands)!=2:return {}
    out={}
    for key,s in zip(('side','auto1'),bands):
        cols=np.where(vivid[s].mean(0)>.05)[0]
        if not len(cols):return {}
        pad=int(.035*im.width)
        out[key]=[max(0,int(cols.min())-pad),s.start,min(im.width,int(cols.max())+pad),s.stop]
    return out

def crops(im,boxes):
    result={}
    for key in ('side','auto1'):
        l,t,r,b=boxes[key]
        if not (0<=l<r<=im.width and 0<=t<b<=im.height and r-l>1.6*(b-t) and b-t>=55):
            raise ValueError('Select separate, horizontal side and overhead views, nose left.')
        pic=im.crop((l,t,r,b)).convert('RGB')
        pic.thumbnail((1600,800))
        result[key]=np.asarray(pic,dtype='f')
    return result

def eligible(a):
    chroma=np.ptp(a,axis=2)
    light=a.mean(2)
    # Suppress neutral backdrops connected to the edges, glass, and tyre blacks.
    border=np.concatenate((a[0],a[-1],a[:,0],a[:,-1]))
    bg=np.median(border,axis=0)
    match=(np.linalg.norm(a-bg,axis=2)<26)&(chroma<33)
    outside=nd.binary_propagation(np.pad(np.zeros((len(a)-2,a.shape[1]-2),bool),1,constant_values=True)&match,mask=match)
    return ~outside&(((chroma>25)&(a.max(2)>38))|(light>128))

def palette(views,limit):
    pixels=np.concatenate([a[eligible(a)] for a in views.values()])
    if len(pixels)<500:raise ValueError('Insufficient colour data. Check the crops.')
    # Frequency peaks with distance suppression keep accent colours in the palette.
    ids=(pixels.astype(int)//16)@np.array([256,16,1])
    hist=np.bincount(ids,minlength=4096)
    colors=[]
    for idx in hist.argsort()[::-1]:
        if hist[idx]<max(12,len(ids)*.00055):break
        center=np.array([idx//256,idx//16%16,idx%16])*16+8
        if any(np.linalg.norm(center-c)<65 for c in colors):continue
        local=pixels[ids==idx]
        colors.append(np.median(local,axis=0))
        if len(colors)>=limit:break
    if len(colors)<2:raise ValueError('Use a multicolour reference.')
    return np.array(colors,dtype='uint8')

def material(rgb,index):
    if index==0:return 'Pearl',[174,68,18]
    if np.ptp(rgb)<45:
        return ('Metallic',[182,64,26]) if np.mean(rgb)<220 else ('Gloss',[25,52,20])
    if np.mean(rgb)<65:return 'Satin',[43,122,38]
    return 'Gloss',[38,55,23]

def analyze(a,palette):
    valid=eligible(a)
    if not valid.any():raise ValueError('Empty view.')
    distances,labels=cKDTree(palette).query(a)
    labels=labels.astype('uint8')
    labels[~valid]=0
    labels=nd.median_filter(labels,3)
    regions=[]
    cleaned=0
    area=a.shape[0]*a.shape[1]
    for i in range(1,len(palette)):
        parts,n=nd.label(labels==i)
        for j,box in enumerate(nd.find_objects(parts),1):
            mask=parts[box]==j
            size=int(mask.sum())
            if size<max(8,area*.000055):
                labels[box][mask]=0
                cleaned+=size
                continue
            y,x=box
            h,w=mask.shape
            fill=size/mask.size
            if max(h,w)**2/size>8:kind='stripe'
            elif size>area*.025:kind='graphic'
            elif fill<.64 and min(h,w)>8:kind='logo candidate'
            else:kind='accent'
            regions.append(dict(role=i,kind=kind,box=[x.start,y.start,x.stop,y.stop],pixels=size))
    for i in range(1,len(palette)):
        same=[r for r in regions if r['role']==i and r['kind']=='accent']
        if len(same)>=6:
            for r in same:r['kind']='pattern candidate'
    # A gradual colour ramp should not turn into a sequence of hard bands.
    blur=nd.gaussian_filter(a,(3,3,0))
    slope=np.hypot(*(np.linalg.norm(d,axis=2) for d in np.gradient(blur,axis=(0,1))))
    ramp=valid&(slope>.9)&(slope<6)&(distances>12)&(distances<58)&(np.linalg.norm(blur-a,axis=2)<5)
    ramp=nd.binary_opening(ramp,iterations=2)&(labels>0)
    residual=np.clip(a-palette[labels].astype(float),-32,32)*ramp[:,:,None]
    return labels,valid,residual,dict(regions=regions,removed_pixels=cleaned,
             gradient_pixels=int(ramp.sum()),palette_error=round(float(np.mean(distances[valid])),2))

def coords(root,isl,key):
    panels=(115,200,208) if key=='side' else (125,130,135,158,162,222)
    if key=='auto1':
        yield from mv.coordinates(root,isl,key,panels)
        return
    u,v,p,x,y=v5.camera_data(root,key,isl,[0,0,100,100])
    for panel in panels:
        row,col=np.where((isl==panel)&(np.arange(2048)[:,None]>=1024))
        sel=(p==panel)&(v>=1024)
        xy,gap=v5.field(np.stack([u[sel],v[sel]],1),np.stack([x[sel],y[sel]],1),row,col)
        yield panel,row,col,xy[:,0],xy[:,1],gap

def project(root,isl,guard,refs):
    label=np.zeros_like(isl,'uint8')
    owners=np.zeros_like(label)
    tone=np.zeros((*isl.shape,3),'f')
    risk=np.zeros_like(label)
    coverage={}
    for index,key in enumerate(('side','auto1'),1):
        ref,valid,grad=refs[key]
        for panel,row,col,x,y,gap in coords(root,isl,key):
            for other in (False,True):
                rr=2047-row if other else row
                dest=v5.PAIRS[panel] if other else panel
                use=isl[rr,col]==dest
                sx,sy=(1-x,y) if key=='side' else (1-y,1-x if other else x)
                uncertain=(gap>22)|(sx<0)|(sx>1)|(sy<0)|(sy>1)
                ix=np.clip(np.rint(sx*(ref.shape[1]-1)).astype(int),0,ref.shape[1]-1)
                iy=np.clip(np.rint(sy*(ref.shape[0]-1)).astype(int),0,ref.shape[0]-1)
                ink=ref[iy,ix].copy()
                # Never carry plan graphics over the P217's rear lip.
                if panel==222:use&=(row>=1946-.055*(col-440))&(col>=446)
                if panel==162:use&=(col>=535)&(gap<50)
                if panel==115:use&=(row>=1037)
                use&=~guard[rr,col]
                pos=(rr[use],col[use])
                label[pos]=ink[use]
                tone[pos]=grad[iy[use],ix[use]]
                owners[pos]=index
                weak=uncertain|~valid[iy,ix]
                risk[pos]=weak[use]*255
                coverage.setdefault(str(dest),[]).append(dict(view=key,assigned=int(use.sum()),
                    reliable=int((use&~weak).sum())))
    # Assign the shared upper scoop from the plan instead of leaving a
    # centreline gap between the two mirrored side projections.
    row,col=np.where((isl==115)&(abs(np.arange(2048)[:,None]-1023.5)<30)&
                     (np.arange(2048)[None,:]>715))
    ref,valid,grad=refs['auto1']
    sx=np.clip(.81-(col-640)*.42/660,0,1)
    sy=.5-(row-1023.5)/730
    label[row,col]=mv.sample(ref,sx,sy)
    owners[row,col]=2
    tone[row,col]=0
    risk[row,col]=255
    # Infer trim colours from the outboard mirror and the trailing wing.
    top=refs['auto1'][0]
    h,w=top.shape
    for group,ids in v5.TRIM.items():
        patch=top[:max(1,h//10),int(.26*w):int(.38*w)] if group=='Mirrors' else top[:,int(.944*w):]
        ink=patch[patch>0]
        if len(ink)>patch.size*.08:label[np.isin(isl,ids)]=np.bincount(ink).argmax()
    label[guard]=0
    return label,tone,owners,risk,coverage

def bridge(label,owners,risk,isl,guard):
    # Repair narrow voids only where neighbouring high-confidence paint agrees.
    # The panel ownership map keeps masked hardware out of the search.
    n=0
    for k in range(1,int(label.max())+1):
        ink=(label==k)&(owners>0)&~guard
        close=nd.binary_closing(ink,iterations=3)
        use=close&(label==0)&(risk>0)&(isl>0)&(owners>0)&~guard
        label[use]=k
        n+=int(use.sum())
    return n

def smooth(label,isl,n):
    # Extend each panel independently before filtering its boundaries.
    fixed=label.copy()
    removed=0
    for panel,sl in enumerate(nd.find_objects(isl),1):
        if sl is None:continue
        inside=isl[sl]==panel
        patch=fixed[sl]
        if np.ptp(patch[inside])==0:continue
        for k in np.unique(patch[inside]):
            if not k:continue
            cc,count=nd.label((patch==k)&inside)
            small=(cc>0)&(np.bincount(cc.ravel())[cc]<22)
            removed+=int(small.sum())
            patch[small]=0
        near=nd.distance_transform_edt(~inside,return_distances=False,return_indices=True)
        ext=patch[tuple(near)]
        votes=np.stack([nd.gaussian_filter((ext==i).astype('f'),1.75) for i in range(n)])
        patch[inside]=votes.argmax(0)[inside]
    return fixed,removed

def inspect(root,isl,guard,label,refs,folder):
    report={}
    for key,(ref,valid,_) in refs.items():
        cam=concept.camera(root,cal.P217,key)
        u,v,p=cal.projected(cam,isl)
        yy,xx=np.indices(p.shape)
        if key=='side':
            x=1-(xx-30)/974
            y=(yy-40)/216
            owned=np.isin(p,[115,200,208])
        else:
            j,i=np.where(cam['mask']>128)
            x=1-(yy-j.min())/np.ptp(j)
            y=(xx-i.min())/np.ptp(i)
            owned=np.isin(p,[125,130,135,158,109,162,69,222,6])
        want=mv.sample(ref,x,y)
        use=owned&~guard[v,u]&mv.sample(valid,x,y)&(x>=0)&(x<=1)&(y>=0)&(y<=1)
        got=label[v,u]
        hit=(want==got)&use
        union=use&((want!=0)|(got!=0))
        score=round(100*int((hit&union).sum())/max(1,int(union.sum())),1)
        heat=np.full((*p.shape,3),[28,30,38],'uint8')
        heat[use]=[60,68,85]
        heat[hit&union]=[36,194,152]
        heat[union&~hit]=[246,83,58]
        Image.fromarray(heat).save(folder/f'check-{key}.png')
        report[key]=dict(graphic_agreement_pct=score,compared=int(union.sum()),mismatch=int((union&~hit).sum()))
    return report

def build(root,d,name,opt,source,guard,isl):
    views=crops(source,opt['boxes'])
    colors=palette(views,opt['limit'])
    refs={}
    report=dict(boxes=opt['boxes'],views={},materials=[])
    for key,a in views.items():
        labels,valid,grad,details=analyze(a,colors)
        refs[key]=labels,valid,grad
        report['views'][key]=details
        Image.fromarray(colors[labels]).save(d/'art'/f'{key}-regions.png')
    mapped=refs
    if opt.get('semantic'):
        from . import semantic
        mapped,parts,report['separation']=semantic.prepare(views,refs,colors,d/'art')
    raw,tone,owned,risk,report['panels']=project(root,isl,guard,mapped)
    if opt.get('semantic'):
        report['reconstruction']=semantic.recompose(root,isl,guard,raw,tone,parts,mapped)
    report["repaired_gaps"]=bridge(raw,owned,risk,isl,guard)
    evaluate=opt.get('evaluate') and opt.get('semantic')
    vector=evaluate and opt.get('vector')
    if evaluate:
        from . import selection
        clean=selection.select(root,d,isl,guard,views,colors,refs,mapped,raw,parts,report,vector)
    else:
        clean,report['removed_uv_pixels']=smooth(raw,isl,len(colors))
    yy,xx=np.ogrid[:2048,:2048]
    wall=(np.isin(isl,[222,6])&(np.maximum(yy,2047-yy)<1946-.055*(xx-440)))|(np.isin(isl,[162,69])&(xx<535))
    if vector:
        from . import vectors
        report['vector']=vectors.continuity(root,clean,isl,views,colors,report)
        if opt.get('guided'):
            from . import reference
            report['reference']=reference.apply(root,d,clean,isl,views,refs,colors,parts,report)
            if report['reference']['method']=='joint side projection':
                tone[np.isin(isl,[115,200,40,208,25,162,69])]=0
    surfaces=isl
    if vector and opt.get('guided') and opt.get('continuity'):
        from . import seams
        surfaces=seams.apply(root,d,isl,guard|wall,clean,tone,refs,parts,report)
    clean[guard|wall]=0
    improve=vector and opt.get('continuity') and opt.get('refine')
    if improve:seed=clean.copy()
    if vector:
        second,alpha,report['vector']['contours']=vectors.render(clean,surfaces,guard|wall,colors,d/'art/artwork.svg','fin_crest' in report['reconstruction'])
    if improve:
        from . import critic
        clean,second,alpha=critic.refine(root,d,isl,surfaces,guard|wall,refs,colors,seed,clean,second,alpha,report,opt.get('local_ai'),opt.get('contour',False),opt.get('shapes',False))
    if improve and opt.get("contour") and opt.get("shapes") and opt.get("artwork"):
        from . import artwork
        clean,second,alpha=artwork.reconstruct(root,d,isl,surfaces,guard|wall,views,refs,colors,clean,second,alpha,report)
    overlays=[]
    if vector and opt.get('guided') and opt.get('assets'):
        from . import logos
        plan=logos.plan(root,d,views,parts,colors,report,opt.get('logos',{}))
        overlays=logos.layers(plan,isl,guard|wall,clean,colors)
    report['inspection']=inspect(root,isl,guard,clean,refs,d)
    report['confidence_pct']=round(100*np.count_nonzero((owned>0)&(risk==0))/max(1,np.count_nonzero(owned)),1)
    Image.fromarray(risk).save(d/'art/uncertain.png')
    Image.fromarray(owned*100).save(d/'art/ownership.png')
    specs=[]
    for i,c in enumerate(colors):
        finish,spec=material(c,i)
        report['materials'].append(dict(rgb=c.tolist(),finish=finish,spec=spec,pixels=int((clean==i).sum())))
        specs.append(spec)
        Image.fromarray(((clean==i)&(surfaces>0)).astype('uint8')*255).save(d/'art'/f'colour-{i}.png')
    rim=tuple(nd.distance_transform_edt(surfaces==0,return_distances=False,return_indices=True))
    if evaluate and not vector:
        second,alpha=selection.coverage(clean,isl)
    for filename,table in [('paint',colors),('finish',np.array(specs,'uint8'))]:
        pixels=table[clean].astype('f')
        if evaluate:
            pixels+=(table[second].astype('f')-pixels)*alpha[:,:,None]
        if filename=='paint':pixels+=tone*(raw==clean)[:,:,None]
        if overlays:logos.apply(pixels,overlays,table,filename=='paint')
        pixels=nd.gaussian_filter(pixels[rim],(.42,.42,0) if vector else (.55,.55,0) if evaluate else (.65,.65,0))
        pixels[guard|wall]=table[0]
        Image.fromarray(np.clip(pixels,0,255).astype('uint8')).save(d/'art'/f'{filename}.png')
    (d/'design.json').write_text(json.dumps(report,indent=2))
    return dict(name=name,car=cal.P217,about='Design Engine • Review design.json and the projection checks.',
        materials={'base':dict(colour=colors[0].tolist(),spec=specs[0])},
        art={'paint':dict(file='art/paint.png')},steps=[dict(op='place',art='paint',x=1024,y=1024,height=2048)],
        spec_sheet='art/finish.png',template_decals=False,native_resolution=True)

def generate(root,name,source,boxes=None,limit=8,decal=None,semantic=True,evaluate=True,vector=True,guided=True,assets=True,logos=None,continuity=True,refine=True,local_ai=False,contour=True,shapes=True,artwork=True):
    if not 3<=limit<=12:raise ValueError('Choose a maximum of 3 to 12 colours.')
    regions=boxes or detect(source)
    if not all(k in regions for k in ('side','auto1')):raise ValueError('Mark both views on the sheet.')
    return concept.create(root,cal.P217,name,source,'auto3',[],numbers=True,decal=decal,
        starter=dict(version=13,boxes=regions,limit=limit,semantic=semantic,evaluate=evaluate,vector=vector,guided=guided,assets=assets,logos=logos or {},continuity=continuity,refine=refine,local_ai=local_ai,contour=contour,shapes=shapes,artwork=artwork))

