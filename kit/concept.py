"""Transfer concept colours through measured views or paired template landmarks."""
import json, re, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as nd
from scipy.spatial import Delaunay, QhullError
import kit
from .engine import build
from . import first_pass as fp, calibration as cal

def open_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')

def camera(root,car,key):
    p=Path(root)/'cars'/car/'local/views'/key
    with np.load(p.with_suffix('.npz')) as d:
        mask=d['mask']>128
        y,x=np.where(mask)
        if not len(y): raise ValueError('Empty calibration mask')
        box=(max(0,x.min()-40),max(0,y.min()-40),min(mask.shape[1],x.max()+41),min(mask.shape[0],y.max()+41))
        l,t,r,b=box
        view={k:d[k][t:b,l:r].copy() for k in ('uv','shade','mask','verified') if k in d}
    view['image']=open_rgb(p.with_suffix('.png')).crop(box)
    return view

def fit(source,target,pairs,smooth=False):
    """Piecewise linear warp within the convex hull. No out-of-frame sampling."""
    w,h=target
    if not pairs:
        if abs(source.width*h/(source.height*w)-1)>.035:
            raise ValueError('Different framing. Mark at least three matching points first.')
        return np.asarray(source.resize(target,Image.Resampling.LANCZOS)),np.ones((h,w),bool)
    if len(pairs)<3: raise ValueError('Choose at least three pairs around the artwork.')
    src,dst=np.asarray(pairs,float).transpose(1,0,2)
    if len(np.unique(dst,axis=0))!=len(dst): raise ValueError('Duplicate target point.')
    try: tri=Delaunay(dst)
    except QhullError: raise ValueError('Spread the points across the surface, away from a single line.') from None
    rows,cols=np.mgrid[max(0,int(dst[:,1].min())):min(h,int(dst[:,1].max())+1),
                       max(0,int(dst[:,0].min())):min(w,int(dst[:,0].max())+1)]
    pts=np.column_stack((cols.ravel(),rows.ravel()))
    idx=tri.find_simplex(pts)
    inside=idx>=0
    pts,idx=pts[inside],idx[inside]
    weights=np.einsum('nij,nj->ni',tri.transform[idx,:2],pts-tri.transform[idx,2])
    coords=np.einsum('ni,nij->nj',np.c_[weights,1-weights.sum(axis=1)],src[tri.simplices[idx]])
    if smooth and len(dst)>=4:
        from scipy.interpolate import CloughTocher2DInterpolator
        if np.linalg.matrix_rank(src-src.mean(axis=0))<2:
            raise ValueError('Spread the source points around the artwork.')
        warped=CloughTocher2DInterpolator(tri,src)(pts)
        valid=np.isfinite(warped).all(1)&(warped>=0).all(1)&(warped<source.size).all(1)
        coords[valid]=warped[valid]
    out=np.zeros((h,w,3),np.uint8)
    ok=np.zeros((h,w),bool)
    x,y=pts.T
    ok[y,x]=True
    rgb=np.asarray(source)
    for i in range(3):
        out[y,x,i]=nd.map_coordinates(rgb[:,:,i],coords.T[::-1],order=1,mode='nearest')
    return out,ok

def project(source,view,pairs,isl,zone=None,mirror=None,smooth=False):
    n=isl.shape[0]
    if view is None:
        if not pairs: raise ValueError('Template mode needs matching points around the detail.')
        paint,ok=fit(source,(n,n),pairs,smooth)
    else:
        rgb,m=fit(source,view['image'].size,pairs,smooth)
        m &= view.get('verified',view['mask'])>128
        m &= view['mask']>128
        uv=view['uv'][m]
        values=rgb[m].astype(float)/np.clip(view['shade'][m].astype(float)[:,None],.58,1.65)
        x,y=np.rint(uv).astype(int).T
        good=(x>=0)&(x<n)&(y>=0)&(y<n)
        ix=y[good]*n+x[good]
        counts=np.bincount(ix,minlength=n*n)
        channels=[np.bincount(ix,weights=c,minlength=n*n)/np.maximum(counts,1) for c in values[good].T]
        paint=np.clip(np.stack(channels,-1),0,255).reshape(n,n,3).astype('uint8')
        ok=(counts>0).reshape(n,n)&(isl>0)
        dist,near=nd.distance_transform_edt(~ok,return_indices=True)
        ok=(dist<=4)&(isl==isl[tuple(near)])
        paint=paint[tuple(near)]
    ok &= isl>0
    if zone is not None: ok &= np.isin(isl,zone)
    if not ok.any(): raise ValueError('No painted surface in the selection. Check the target panel and landmarks.')
    if mirror:
        j=np.clip(mirror['axis_sum']-np.arange(n),0,n-1)
        for a,b in mirror['pairs']:
            sel=~ok & ok[j] & (((isl==a)&(isl[j]==b))|((isl==b)&(isl[j]==a)))
            paint[sel]=paint[j][sel]
            ok[sel]=True
    return paint,ok

def preview(view,texture):
    rgb=np.array(view['image'])
    y,x=np.where(view['mask']>128)
    uv=view['uv'][y,x]
    sample=np.stack([nd.map_coordinates(c,uv.T[::-1],order=1,mode='nearest') for c in texture.transpose(2,0,1)],axis=-1)
    rgb[y,x]=np.clip(sample*view['shade'][y,x,None].astype(float),0,255)
    return Image.fromarray(rgb)

def refine_patch(c,mask,spec,alpha,finish):
    """Restore contrast lost to the car's shading. Preserve the underlying finish at feathered edges."""
    if finish=='Original':
        gold=(c[:,:,0].astype(float)>c[:,:,2]+55.)&(c[:,:,1]>90)
        spec[mask&gold]=[65,45,16]
        return
    if finish!='Lacquer': raise ValueError('Unknown finish')
    ys,xs=nd.find_objects(mask.astype('uint8'))[0]
    area=mask[ys,xs]
    rgb=c[ys,xs].astype('float32')
    light=rgb.max(axis=2)
    # Local contrast with a normalized filter so an empty border cannot brighten the seam.
    den=nd.gaussian_filter(area.astype('float32'),5)
    low=nd.gaussian_filter(light*area,5)/np.maximum(.001,den)
    rgb=rgb[area]
    r,g,b=rgb.T
    warm=(r>b+48)&(g>b+18)&(r>110)
    highlight=(light[area]>174)&(g>96)
    lift=np.clip((light[area]-low[area])*.31,-21,37)
    colour=rgb*1.20+lift[:,None]
    colour[warm]=np.maximum(colour[warm],[248,177,12])
    c[mask]=np.clip(colour,0,255).astype('uint8')
    material=np.full_like(rgb,[142,30,16])
    material[light[area]<45]=[50,78,16]
    material[highlight]=[78,27,16]
    material[warm]=[15,38,16]
    strength=alpha[mask,None]
    spec[mask]=np.rint(spec[mask]*(1-strength)+strength*material)

def create(root,car,name,source,key,pairs,base=None,zone=None,mirror=False,prompt='',seed=42,opacity=100,finish='Original',feather=4,smooth=False,numbers=False,decal=None,starter=None):
    root=Path(root)
    folder=root/'cars'/car
    meta=json.loads((folder/'car.json').read_text(encoding='utf8'))
    isl=np.load(folder/'islands.npz')['islands']
    n=len(isl)
    protected=fp.reserve(car,n,False,decal)
    if numbers: protected |= cal.clearance(car,n,cal.read(folder)['boxes'])
    if zone and zone not in cal.zones(folder):
        raise ValueError('Unknown panel alias. Select an existing panel.')
    if starter:
        if car!=fp.CAR or n!=2048: raise ValueError('This layout requires a P217 template.')
        if base or pairs or zone: raise ValueError('Start the layout without a base or alignment.')
    else:
        view=camera(root,car,key) if key!='Template' else None
        rule=meta.get('mirrors',{}).get('body') if mirror else None
        if mirror and not rule: raise ValueError('No measured mirror rule for this car.')
        c,mask=project(source,view,pairs,isl,cal.zones(folder)[zone] if zone else None,rule,smooth)
        before=int(mask.sum())
        mask &= ~protected
        if not mask.any(): raise ValueError('Protected areas cover the selection.')
        if not 1<=int(feather)<=32: raise ValueError('Feather must be 1 to 32 pixels.')
        alpha=np.clip(nd.distance_transform_edt(mask)/int(feather),0,1)*opacity/100
        if base:
            b=kit.livery(root,base)
            if json.loads((b/'recipe.json').read_text(encoding='utf8'))['car']!=car: raise ValueError('Choose the same car.')
            under=open_rgb(b/'out/car.tga')
            spec=np.array(open_rgb(b/'out/car_spec.tga'))
        else:
            pixels=c[mask]
            colour=np.median(pixels,axis=0).astype(int).tolist()
            under=Image.new('RGB',(n,n),tuple(colour))
            spec=np.full_like(c,[135,52,16])
        if under.size!=(n,n): raise ValueError('Rebuild the base livery at full resolution.')
        refine_patch(c,mask,spec,alpha,finish)
        # Give visible panels a continuous rim; do not sample an adjacent island's paint.
        rim=tuple(nd.distance_transform_edt(isl==0,return_distances=False,return_indices=True))
        patch=Image.fromarray(np.dstack([c,np.rint(alpha*255).astype('uint8')])[rim])
        if protected.any():
            patch.paste((0,0,0,0),mask=Image.fromarray(protected))
        pct=round(100*mask.sum()/max(1,(isl>0).sum()),1)
    tag='concept-'+(re.sub('[^a-z0-9]+','-',name.lower()).strip('-')[:56] or 'paint')
    library=root/'liveries'
    with tempfile.TemporaryDirectory(dir=library,prefix='.making-') as tmp:
        d=Path(tmp)/'paint'
        (d/'art').mkdir(parents=True)
        if starter:
            starter=dict(starter)
            if starter.get('version')==13:
                from . import design
                r=design.build(root,d,name,starter,source,protected,isl)
            elif starter.get('version')==5:
                from . import transfer_v5
                r=transfer_v5.build(root,d,name,starter,source,protected,isl)
            else:
                r=fp.layout(name,starter,protected.any())
            if starter.get('version')==4:
                from . import transfer_v4
                transfer_v4.apply(root,d,r,starter,source,protected,isl)
            if protected.any():
                Image.fromarray(protected.astype('uint8')*255).save(d/'art/reserved.png')
        else:
            under.save(d/'art/base.png')
            patch.save(d/'art/detail.png')
            mapped_spec=spec[rim]
            mapped_spec[protected]=spec[protected]
            Image.fromarray(mapped_spec).save(d/'art/finish.png')
            r=dict(name=name,car=car,about=f'{key}   |   {pct}% of mapped surface sampled. Inspect seams before deployment.',
                   materials={'base':dict(colour=[60,60,60],spec=[135,52,16])},
                   art={k:dict(file='art/'+k+'.png') for k in ('base','detail')},
                   steps=[dict(op='place',art=k,x=n//2,y=n//2,height=n) for k in ('base','detail')],
                   spec_sheet='art/finish.png',template_decals=False,native_resolution=True)
            if protected.any():
                r['about']+=f'  {before-int(mask.sum()):,} protected pixels skipped.'
        (d/'recipe.json').write_text(json.dumps(r,indent=2),encoding='utf8')
        priv=d/'_cache'/'concept'
        priv.mkdir(parents=True)
        source.save(priv/'source.png')
        if decal is not None: decal.save(priv/'clearance.png')
        (priv/'session.json').write_text(json.dumps(dict(car=car,name=name,key=key,pairs=pairs,base=base,zone=zone,mirror=mirror,prompt=prompt,seed=seed,opacity=opacity,finish=finish,feather=int(feather),smooth=smooth,numbers=numbers,starter=starter),indent=2),encoding='utf8')
        out=build(root,d,log=lambda _:None)
        if protected.any():
            Image.fromarray(protected.astype('uint8')*255).save(out/'reserved.png')
        texture=np.array(open_rgb(out/'car.tga'))
        review=list(cal.views(folder).values())
        for k in dict.fromkeys([key]+[v for v in review if v in cal.LABELS]):
            if (folder/f'local/views/{k}.npz').exists():
                preview(camera(root,car,k),texture).save(out/(k+'.png'))
        dest=kit.livery(root,tag,car)
        i=1
        while dest.exists():
            i+=1
            dest=kit.livery(root,tag+f'-{i}',car)
        dest.parent.mkdir(exist_ok=True)
        d.rename(dest)
    return dest

