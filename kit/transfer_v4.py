"""Concept Transfer V4. Fit an editable P217 layout to orthographic reference crops."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from . import first_pass as fp, calibration as cal
from .engine import _outlined

ANGLES = {'auto1':'Top','auto2':'Front','side':'Side'}
GROUPS = [('deck_r',), ('nose',), ('fender_top_r',), ('sill_r','rear_fender_r')]


def profile(root):
    return json.loads((root/'transfer_profiles/seattle/profile.json').read_text(encoding='utf-8-sig'))


def palette(source):
    # Compensate for the difference between a lit reference and metallic paints.
    colors = np.array(fp.palette(source),float)
    colors *= np.array([[1.08,1.18,1.37],[1.24,1.26,1.31],[1.04,1.12,.96]])
    return np.clip(np.rint(colors),0,255).astype(int).tolist()


def observations(root, source, regions, islands):
    from .concept import camera
    samples={}
    for angle,rect in regions.items():
        if angle not in ANGLES or not rect:
            continue
        x0,y0,x1,y1=rect
        if not (0<=x0<x1<=source.width and 0<=y0<y1<=source.height):
            raise ValueError('Select the car inside each reference crop.')
        view=camera(root,fp.CAR,angle)
        u,v,panel=cal.projected(view,islands)
        valid=(panel>0)&(view.get('verified',view['mask'])>128)
        y,x=np.where(view['mask']>128)
        left,top=x.min(),y.min()
        w,h=int(x.max()-left+1),int(y.max()-top+1)
        im=source.crop(rect)
        if angle=='auto1':im=im.transpose(Image.Transpose.ROTATE_90)
        if angle=='side':im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rgb=np.array(im.resize((w,h),Image.Resampling.LANCZOS))
        yy,xx=np.where(valid)
        samples[angle]=(u[yy,xx],v[yy,xx],panel[yy,xx],rgb[yy-top,xx-left])
    if not samples:
        raise ValueError('Outline at least one reference view.')
    return samples


def roles(rgb, colors):
    # Match hue and brightness separately to tolerate shadows on curved panels.
    a=rgb.astype('float32')
    c=np.array(colors,'float32')
    def chroma(x):return x/np.maximum(x.mean(1,keepdims=True),20)
    dist=((chroma(a)[:,None]-chroma(c)[None])**2).sum(2)
    dist+=.8*((a.mean(1)[:,None]-c.mean(1)[None])/180)**2
    labels=dist.argmin(1)
    labels[a.max(1)<42]=0
    return labels


def fit_group(steps,group,samples,zones,colors):
    polys=[s for s in steps if s['op']=='poly' and s['islands'][0] in group]
    if not polys:return None
    ids=[]
    for name in group:
        for side in ['r','l']:
            ids.extend(np.atleast_1d(zones[name.removesuffix('_r')+'_'+side if name.endswith('_r') else name]))
    views=[]
    for angle,(x,y,panel,rgb) in samples.items():
        use=np.isin(panel,ids)
        if use.sum()<100:continue
        yy=np.maximum(y[use],2047-y[use])
        weight=1. if angle=='auto1' else .65
        if group[0]=='sill_r':weight=1 if angle=='side' else .12
        views.append((x[use],yy,roles(rgb[use],colors),weight))
    if not views:return None
    # Rasterize the vector layers once. Evaluate candidates in camera space without rebuilding the car.
    canvas=Image.new('L',(2048,2048))
    draw=ImageDraw.Draw(canvas)
    for layer in polys:
        for path in layer['points']:
            draw.polygon([tuple(pt) for pt in path],fill=fp.ROLES.index(layer['material']))
    pixels=np.array(canvas)
    edge=next((s for s in steps if s['op']=='fill' and s['islands']==['deck_r'] and 'interp' in s.get('where','')),None)
    if group[0]=='deck_r' and edge:
        y,x=np.where(pixels==1)
        accent=y<np.interp(x,[630,760,860,970,1080,1190,1290,1400],[1418,1443,1456,1487,1511,1519,1514,1499])
        pixels[y[accent],x[accent]]=2
    y,x=np.where(pixels>0)
    if not len(x):return None
    cy=float(y.min())
    if group[0]=='nose':cy=1074.
    def score(dx,dy,scale):
        total=0
        for x,y,label,w in views:
            sx=np.clip(x-dx,0,2047)
            sy=np.clip(np.rint((y-cy-dy)/scale+cy).astype(int),0,2047)
            pred=pixels[sy,sx]
            for role in (1,2):
                a,b=pred==role,label==role
                total+=w*2*np.sum(a&b)/max(1,int(a.sum()+b.sum()))
        return float(total)
    best=base=score(0,0,1)
    params=(0,0,1.)
    for dx in (-12,-6,0,6,12):
        for dy in (-8,-4,0,4,8):
            for scale in (.94,1.,1.06):
                quality=score(dx,dy,scale)-.006*(abs(dx)/6+abs(dy)/4+abs(scale-1)/.06)
                if quality>best:
                    best,params=quality,(dx,dy,scale)
    dx,dy,scale=params
    for layer in polys:
        for path in layer['points']:
            for point in path:
                point[0]+=dx
                point[1]=round(cy+(point[1]-cy)*scale+dy,2)
    if group[0]=='deck_r' and edge:
        edge['where']=edge['where'].replace('interp(X,',f'interp((X-({dx})),').replace('Y <',f'((Y-{cy}-({dy}))/{scale}+{cy}) <')
    return dict(offset=[dx,dy],scale=scale,initial=base,final=score(*params))


def placement(img, slot, panel, protected, support, mirrored):
    name,asset,x,y,height,angle=slot
    blocked=protected | protected[::-1] if mirrored else protected
    for h in (height,round(height*.94),round(height*.86),round(height*.75)):
        alpha=img.getchannel('A').resize((int(img.width*h/img.height),h),Image.Resampling.LANCZOS)
        if angle:alpha=alpha.rotate(angle,expand=True)
        py,px=np.where(np.array(alpha)>16)
        if not len(px):raise ValueError('Artwork has no visible pixels.')
        px=px-alpha.width//2
        py=py-alpha.height//2
        best=None
        for dx in (0,-4,4,-8,8,-12,12):
            for dy in ((0,-4,4,-8,8) if mirrored else (0,)):
                xx,yy=x+px+dx,y+py+dy
                if min(xx.min(),yy.min())<1 or max(xx.max(),yy.max())>=2047:continue
                if blocked[yy,xx].any() or not panel[yy,xx].all():continue
                visible=float(support[yy,xx].mean())
                merit=visible-.013*(abs(dx)+abs(dy))
                if best is None or merit>best[0]:
                    best=merit,dict(op='place',art=asset,x=x+dx,y=y+dy,height=h,rot=angle,clip=dict(islands=[name]))
        if best:return best[1]
    return None


def apply(root,d,recipe,options,source,protected,islands):
    from .concept import camera
    from scipy.ndimage import binary_dilation
    zones=cal.zones(root/'cars'/fp.CAR)
    samples=observations(root,source,options['regions'],islands)
    steps=recipe['steps']
    colors=options['palette']
    report=dict(views=list(samples),fits={},placed=[],omitted=[])
    for group in GROUPS:
        fit=fit_group(steps,group,samples,zones,colors)
        if fit:report['fits'][group[0]]=fit
    mirror=next(s for s in steps if s['op']=='mirror')
    bleed=steps.pop()
    assert bleed['op']=='bleed'
    if options.get('contours'):
        ink=np.rint(np.array(colors[0])*.76+np.array(colors[1])*.24).astype(int).tolist()
        recipe['art']['terrain']=dict(generator='contours',args=dict(colour=ink,width=1.6,scale=64,spacing=.25,seed=12,coverage=.78))
        steps.insert(steps.index(mirror),dict(op='texture',art='terrain',material='body'))
    if options.get('pack'):
        atlas=np.zeros(islands.shape,'uint8')
        for angle in ('auto1','auto2','auto3','auto4','side'):
            view=camera(root,fp.CAR,angle)
            u,v,panel=cal.projected(view,islands)
            valid=(panel>0)&(view.get('verified',view['mask'])>128)
            atlas[v[valid],u[valid]]+=1
        atlas=np.maximum(atlas,atlas[::-1])
        pack=options['pack']
        guard=binary_dilation(protected,iterations=2)
        images={}
        for slot in pack['logos']:
            panel,asset=slot[:2]
            if asset not in images:
                if not asset.isidentifier():raise ValueError('Invalid artwork key.')
                path=Path(options['folder'])/(asset+'.png')
                im=Image.open(path).convert('RGBA')
                im.save(d/'art'/(asset+'.png'))
                art=recipe['art'][asset]=dict(file='art/'+asset+'.png')
                if asset in pack.get('outlines',{}):
                    width=pack['outlines'][asset]
                    art['outline']=dict(width=width,colour=[255]*3)
                    im=_outlined(im,width,(255,255,255))
                images[asset]=im
            mirrored=panel in ('flank','sill_r')
            mark=placement(images[asset],slot,np.isin(islands,zones[panel]),guard,atlas,mirrored)
            if mark:
                steps.insert(steps.index(mirror) if mirrored else len(steps),mark)
                report['placed'].append(mark)
            else:report['omitted'].append(asset+' on '+panel)
    steps.append(bleed)
    recipe['spec_rules']=[dict(mask='art',spec=[8,67,16])]
    recipe['about']=f"V4   /   {len(samples)} reference views   /   {len(report['placed'])} artwork placements before mirroring"
    if report['omitted']:recipe['about']+='   /   Skipped '+', '.join(report['omitted'])
    (d/'fit.json').write_text(json.dumps(report,indent=2))
    options.pop('folder',None)

