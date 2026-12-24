"""Transfer three-colour graphic concepts through measured P217 surface coordinates."""
import json
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from . import calibration as cal

KEYS=('side','auto1')
ROLES=('Ground','Graphic','Accent')
# Camera ownership of the right half, in physical surface order.
SIDE=(115,200,208)
TOP=(125,130,135,158,162,222)
PAIRS={115:115,200:40,208:25,125:125,130:130,135:135,158:109,162:69,222:6}
TRIM={'Mirrors':[1,10,17,37,219,229,47,216,21,223],'Wing':[5,167,116,76,39],
      'Endplates':[146,124,136,230]}
DEFAULT={k:[0,0,100,100] for k in KEYS}

def memory(root,car):
    return root/'cars'/car/'local/transfer-offsets.json'

def recall(root,car):
    p=memory(root,car)
    return json.loads(p.read_text()) if p.exists() else dict(DEFAULT)

def remember(root,car,data):
    path=memory(root,car)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

def palette(source):
    im=source.convert('RGB')
    im.thumbnail((640,480))
    a=np.array(im,dtype=float).reshape(-1,3)
    vivid=a[np.ptp(a,axis=1)>38]
    if len(vivid)<100:
        vivid=a
    # Frequency weighted, with a minimum separation between dominant paints.
    bins,count=np.unique((vivid//16).astype(int),axis=0,return_counts=True)
    colors=[]
    for idx in count.argsort()[::-1][:256]:
        rgb=bins[idx]*16+8
        if all(np.linalg.norm(rgb-x)>85 for x in colors):
            colors.append(np.median(vivid[np.linalg.norm(vivid-rgb,axis=1)<29],axis=0))
        if len(colors)==3:break
    return np.asarray((colors+[[230,230,230],[40,40,40],[255,180,20]])[:3],int).tolist()

def classify(rgb,colors):
    a=rgb.astype('float32')
    dist=np.stack([((a-np.array(c,'f'))**2).sum(-1) for c in colors])
    labels=dist.argmin(0).astype('uint8')
    # Reject glass, tyre and backdrop samples for saturated colour schemes.
    if min(np.ptp(np.asarray(colors,int),axis=1))>32:
        neutral=np.ptp(a,axis=2)<32
        labels[neutral]=0
        if neutral.any() and not neutral.all():
            distance,near=nd.distance_transform_edt(neutral,return_indices=True)
            fill=neutral&(distance<.012*min(a.shape[:2]))
            labels[fill]=labels[tuple(near)][fill]
    return labels

def reference(source,key,rect,adjust,colors):
    l,t,r,b=rect
    if not (0<=l<r<=source.width and 0<=t<b<=source.height):
        raise ValueError('Select a box within the concept.')
    im=source.crop(rect).convert('RGB')
    if key=='side':
        im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    else:
        im=im.transpose(Image.Transpose.ROTATE_90)
    dx,dy,sx,sy=adjust
    if not (50<=sx<=160 and 50<=sy<=160 and abs(dx)<=40 and abs(dy)<=40):
        raise ValueError('Offsets must be within 40%, scales between 50 and 160%.')
    im.thumbnail((1800,1800))
    rgb=np.asarray(im)
    labels=classify(rgb,colors)
    if min(np.ptp(np.asarray(colors,int),axis=1))>32:
        # Infer fender graphics behind headlamps, vents and tyres from visible paint.
        y,x=np.indices(labels.shape)
        front=x>.69*im.width if key=='side' else (y>.72*im.height)&(abs(x-im.width/2)>.27*im.width)
        mask=front&(np.ptp(rgb,axis=2)>45)
        if mask.any():
            nearest=nd.distance_transform_edt(~mask,return_indices=True,return_distances=False)
            labels[front]=labels[tuple(nearest)][front]
    return labels

def camera_data(root,key,isl,adjust):
    from .concept import camera
    view=camera(root,cal.P217,key)
    u,v,p=cal.projected(view,isl)
    if 'verified' in view:p[view['verified']<=128]=0
    j,i=np.where(view['mask']>128)
    # The legacy side mask omits the wing and wheels, and extends below the sill.
    bounds=(30,40,1004,256) if key=='side' else (i.min(),j.min(),i.max(),j.max())
    l,t,r,b=bounds
    dx,dy,sx,sy=adjust
    y,x=np.indices(p.shape,dtype='f')
    a=((x-l)/(r-l)-.5-dx/100)*100/sx+.5
    h=((y-t)/(b-t)-.5-dy/100)*100/sy+.5
    if key=='auto1':
        # Fold the plan across the car centreline, retaining the upper reference half.
        a=np.minimum(a,1-a)
    return u,v,p,a,h

def field(uv,xy,rows,cols):
    """Estimate screen position from UV, rejecting isolated decode errors.
    Extrapolate the affine component into camera blind spots within this island.
    """
    origin=np.array([cols.min(),rows.min()])
    z=(uv-origin)/5
    q=np.stack([cols,rows],axis=1)
    dest=(q-origin)/5
    shape=tuple(np.ceil(dest.max(0)).astype(int)+2)
    idx=tuple(np.rint(z).astype(int).T)
    def smooth(values,weights):
        a=np.zeros(shape,'f')
        np.add.at(a,idx,values*weights)
        return nd.gaussian_filter(a,2.4,mode='constant')
    def model(z):return np.column_stack((np.ones(len(z)),z))
    X=model(z)
    weights=np.ones(len(z))
    for _ in range(3):
        coef=np.linalg.lstsq(X*weights[:,None],xy*weights[:,None],rcond=None)[0]
        error=xy-X@coef
        med=np.median(abs(error),axis=0)
        weights=(abs(error)<np.maximum(.035,med*5)).all(1).astype(float)
    den=smooth(1,weights)
    if not den.any():raise ValueError('Insufficient calibrated samples on a panel.')
    far,near=nd.distance_transform_edt(den<.015,return_indices=True)
    out=model(dest)@coef
    for k in range(2):
        res=smooth(error[:,k],weights)/np.maximum(.000001,den)
        res=nd.gaussian_filter(res[tuple(near)],1.4)
        out[:,k]+=nd.map_coordinates(res,dest.T,order=1)
    return out,nd.map_coordinates(far,dest.T,order=1)*5

def sample(labels,a,b):
    h,w=labels.shape
    ix=np.rint(a.clip(0,1)*(w-1)).astype(int)
    iy=np.rint(b.clip(0,1)*(h-1)).astype(int)
    return labels[iy,ix]

def join(paint,data,ref,owned,protected):
    """Vote along observed panel joins where the source colour is continuous."""
    u,v,p,a,h=data
    target=sample(ref,a,h)
    ok=np.isin(p,owned)&(v>=1024)&~protected[v,u]
    pairs=[]
    for axis in (0,1):
        for step in (1,2,3,4,6,8,10,12):
            left=(slice(None,-step),slice(None)) if axis==0 else (slice(None),slice(None,-step))
            right=(slice(step,None),slice(None)) if axis==0 else (slice(None),slice(step,None))
            both=ok[left]&ok[right]&(p[left]!=p[right])&(target[left]==target[right])
            if step>4:
                mid=(slice(step//2,-step//2),slice(None)) if axis==0 else (slice(None),slice(step//2,-step//2))
                both&=(target[left]==target[mid])&(p[mid]==0)
            if both.any():
                pairs.append((v[left][both],u[left][both],v[right][both],u[right][both],target[left][both]))
    if not pairs:return dict(samples=0,before=0,after=0)
    y,x,j,i,c=[np.concatenate(t) for t in zip(*pairs)]
    def breaks():return int((paint[y,x]!=paint[j,i]).sum())
    before=breaks()
    diff=paint[y,x]!=paint[j,i]
    for r,s in [(y,x),(j,i)]:
        paint[r[diff],s[diff]]=c[diff]
    return dict(samples=len(c),before=before,after=breaks())

def clean_edges(labels,isl,protected,procedural=False):
    """Regularize projected contours per panel. Return subpixel material weights.

    Extend the panel before filtering so a part on the other side of a narrow
    UV gap cannot tint this one. Keep a one-pixel fractional blend across the
    fitted contour in both paint and spec, independent of the selected palette.
    """
    weights=np.eye(3,dtype='uint8')[labels]*255
    counts=dict(removed_spur_pixels=0,changed_labels=0,fractional_edges=0)
    for panel,box in enumerate(nd.find_objects(isl),1):
        if box is None:continue
        inside=isl[box]==panel
        patch=labels[box]
        if inside.sum()<200 or np.ptp(patch[inside])==0:continue
        near=nd.distance_transform_edt(~inside,return_distances=False,return_indices=True)
        ext=patch[tuple(near)]
        # Trim unsupported hairlines. This mode is intended for bold graphics.
        if not procedural and panel in (115,200,40,162,69,222,6):
            for i in (1,2):
                mask=ext==i
                core=nd.minimum_filter(mask,size=8)
                cleaned=nd.maximum_filter(core,size=8,origin=-1)
                spur=mask&~cleaned
                counts['removed_spur_pixels']+=int((spur&inside).sum())
                ext[spur]=0
        # A broad smoothing kernel estimates the boundary. The steep ramp
        # between the two strongest votes keeps the interior solid.
        sigma=1.45 if procedural else 4.5 if panel in (115,200,40) else (1.65 if panel==125 else 2.6)
        smooth=np.stack([nd.gaussian_filter((ext==i).astype('f'),sigma) for i in range(3)],axis=-1)
        order=np.argsort(smooth,axis=2)
        top=np.take_along_axis(smooth,order,axis=2)
        delta=(top[:,:,2]-top[:,:,1])*sigma*1.25
        blend=np.rint(255*np.clip(.5+delta*.5,.5,1)).astype('uint8')
        layer=np.zeros_like(weights[box])
        np.put_along_axis(layer,order[:,:,2:],blend[:,:,None],axis=2)
        np.put_along_axis(layer,order[:,:,1:2],(255-blend)[:,:,None],axis=2)
        use=inside&~protected[box]
        weights[box][use]=layer[use]
        counts['fractional_edges']+=int(((blend<255)&use).sum())
    weights[protected]=[255,0,0]
    result=weights.argmax(2).astype('uint8')
    counts['changed_labels']=int((result!=labels).sum())
    return result,weights,counts

def nose_inlay(labels,isl,ref,dominant):
    """Identify a detached banded badge inside a contrasting nose surround.
    Reorient it for front viewing and fit the surround to the P217 inlet plane.
    """
    if not dominant:return False
    height,width=ref.shape
    blobs,n=nd.label(ref>0)
    boxes=[]
    for i,(rows,cols) in enumerate(nd.find_objects(blobs),1):
        if (.75*height<rows.start<.9*height and rows.stop<.95*height
                and .31*width<cols.start<cols.stop<.69*width
                and rows.stop-rows.start>.03*height):
            boxes.append((rows,cols,i))
    if len(boxes)<3:return False
    top=min(r.start for r,c,i in boxes)
    bottom=max(r.stop for r,c,i in boxes)
    left=min(c.start for r,c,i in boxes)
    right=max(c.stop for r,c,i in boxes)
    if not .78<(right-left)/(bottom-top)<1.25:return False
    badge=np.where(np.isin(blobs,[i for r,c,i in boxes]),ref,0)[top:bottom,left:right]
    yy,xx=np.where((isl==125)|((isl==130)&(np.arange(isl.shape[1])>1540)))
    offset=abs(yy-1023.5)
    # Round the centre paint off above the front lip and carry the surround
    # under the inlets where the overhead camera cannot read the return.
    taper=np.clip((xx-1690)/281,0,1)
    span=117*np.sqrt(np.maximum(0,1-taper**2.45))
    surround=(offset>=span)&(xx>1610)
    labels[yy,xx]=np.where(surround,dominant,0)
    # Keep the nose and fender tips joined on the outer corners.
    corner=(xx>1960)&(offset>155)
    if corner.any():
        ink=int(np.bincount(labels[(isl==158)&(np.arange(isl.shape[1])>1950)]).argmax())
        labels[yy[corner],xx[corner]]=ink
    size=140
    u=(xx-1816)/size+.5
    v=(yy-1023.5)/size+.5
    sel=(u>=0)&(u<=1)&(v>=0)&(v<=1)
    labels[yy[sel],xx[sel]]=sample(badge,u[sel],v[sel])
    return True

def fair_scoop(labels,isl):
    """Fit a single taper only when a solid centre stripe occupies the intake."""
    stripe=labels[1025:1076,1040:1220]
    ink=int(np.bincount(stripe[:22].ravel(),minlength=3).argmax())
    if not ink or (stripe[:22]==ink).mean()<.91 or (stripe[-5:]==ink).mean()>.1:
        return False
    width=np.median((stripe==ink).sum(0))
    if not 22<=width<=46:return False
    # Remove small detached slivers from the side crop at the top of the fin.
    patch=labels[1024:1115,750:1240]
    mask=isl[1024:1115,750:1240]==115
    y,x=np.indices(patch.shape)
    t=np.clip((x+750-879)/220,0,1)
    edge=width*(t*t*(3-2*t))
    tail=mask&(patch==ink)&(x<256)
    components,n=nd.label(tail)
    for i,box in enumerate(nd.find_objects(components),1):
        region=components[box]==i
        if region.sum()<region.shape[1]*7 or box[0].start<25:
            patch[box][region]=0
    surface=mask&(y<54)&(x>=125)
    patch[surface]=np.where(y[surface]<edge[surface],ink,0)
    return True

def build(root,d,name,options,source,protected,isl):
    if options.get('geometry'):
        from . import geometry
        return geometry.build(root,d,name,options,protected,isl)
    colors=options['palette']
    if np.asarray(colors).shape!=(3,3) or np.min(colors)<0 or np.max(colors)>255:
        raise ValueError('Choose three RGB paints.')
    regions=options['regions']
    if not regions or not set(regions)<=set(KEYS):raise ValueError('Select a side or top view.')
    labels=np.zeros(isl.shape,'uint8')
    uncertain=np.zeros_like(protected)
    report={'panels':{},'seams':{},'views':{},'reserved':int(protected.sum())}
    cameras={}
    nose=None
    for key,box in regions.items():
        adj=options['offsets'][key]
        ref=reference(source,key,box,adj,colors)
        data=camera_data(root,key,isl,adj)
        cameras[key]=(data,ref)
        u,v,p,a,h=data
        owned=SIDE if key=='side' else TOP
        for panel in owned:
            rows,cols=np.where((isl==panel)&(np.arange(len(isl))[:,None]>=1024))
            good=(p==panel)&(v>=1024)
            if good.sum()<50:
                uncertain[rows,cols]=True
                report['panels'][panel]='No reliable samples'
                continue
            xy,dist=field(np.stack([u[good],v[good]],1),np.stack([a[good],h[good]],1),rows,cols)
            lab=sample(ref,*xy.T)
            if panel==125:
                # Preserve asymmetric artwork across the centreline of the nose.
                nose=(2047-rows,cols,sample(ref,1-xy[:,0],xy[:,1]))
            if panel==208:
                # The legacy grid bends at the intake. Regularize its vertical scale
                # against the straight sill so a horizontal stripe stays level.
                centre=(cols>740)&(cols<1300)
                dx,dy,sx,sy=adj
                ideal=(((rows[centre]-1680)*.5+195-40)/216-.5-dy/100)*100/sy+.5
                xy[centre,1]=.18*xy[centre,1]+.82*ideal
                lab[centre]=sample(ref,*xy[centre].T)
                # Project the forward fender from its own samples, excluding the wheel gap.
                use=cols>1500
                sel=good&(u>1500)
                if sel.sum()>50 and use.any():
                    pts,gap=field(np.stack([u[sel],v[sel]],1),np.stack([a[sel],h[sel]],1),rows[use],cols[use])
                    lab[use]=sample(ref,*pts.T)
                    dist[use]=gap
            # Keep only the scoop and centre stripe from the plan on the upper cockpit.
            if panel==115 and 'auto1' in regions:
                use=(cols>1000)&(rows<1100)
                top=reference(source,'auto1',regions['auto1'],options['offsets']['auto1'],colors)
                tu,tv,tp,ta,th=camera_data(root,'auto1',isl,options['offsets']['auto1'])
                sel=(tp==115)&(tu>1000)&(tv>=1024)&(tv<1100)
                if sel.sum()>50 and use.any():
                    pts,gap=field(np.stack([tu[sel],tv[sel]],1),np.stack([ta[sel],th[sel]],1),rows[use],cols[use])
                    lab[use]=sample(top,*pts.T)
                    dist[use]=gap
            labels[rows,cols]=lab
            uncertain[rows,cols]=dist>32
            report['panels'][panel]=dict(samples=int(good.sum()),extrapolated=int((dist>32).sum()))
        report['seams'][key]=join(labels,data,ref,owned,protected)
    if 'side' in cameras:
        (u,v,p,a,h),ref=cameras['side']
        sel=p==162
        if sel.sum()>50:
            # Side-visible deck bridges the sill and fin. Stay close to the measured strip.
            rr,cc=np.where((isl==162)&(np.indices(isl.shape)[0]>1410)&(np.indices(isl.shape)[1]>830))
            pts,gap=field(np.stack([u[sel],v[sel]],1),np.stack([a[sel],h[sel]],1),rr,cc)
            use=(gap<48)&(rr>1490)
            labels[rr[use],cc[use]]=sample(ref,*pts[use].T)
    # Recover solid fenders where the reference contains a tyre, headlight or vent.
    # Only consolidate if one paint clearly dominates visible reference pixels.
    if 'auto1' in cameras:
        ref=cameras['auto1'][1]
        band=ref[int(.72*len(ref)):int(.90*len(ref)),:int(.19*ref.shape[1])]
        counts=np.bincount(band.ravel(),minlength=3)
        dominant=counts.argmax()
        if counts[dominant]>.58*band.size:
            yy,xx=np.indices(isl.shape)
            front=(isl==158)|((isl==208)&(xx>1450))
            labels[front]=dominant
            tip=ref[int(.95*len(ref)):int(.99*len(ref)),int(.04*ref.shape[1]):int(.13*ref.shape[1])]
            tipcolor=np.bincount(tip.ravel(),minlength=3).argmax()
            if tipcolor!=dominant and (tip==tipcolor).mean()>.5:
                labels[front&(((isl==158)&(xx>1910))|((isl==208)&(xx>1720)))]=tipcolor
            report['fender_fill']=int(dominant)
    if 'auto1' in cameras and 'side' in cameras:
        report['scoop_taper']=fair_scoop(labels,isl)
    for panel,other in PAIRS.items():
        y,x=np.where((isl==other)&(np.arange(len(isl))[:,None]<1024))
        src=2047-y
        valid=isl[src,x]==panel
        labels[y[valid],x[valid]]=labels[src[valid],x[valid]]
        uncertain[y[valid],x[valid]]=uncertain[src[valid],x[valid]]
    if nose is not None:
        y,x,c=nose
        sel=isl[y,x]==125
        labels[y[sel],x[sel]]=c[sel]
    if 'fender_fill' in report:
        report['nose_inlay']=nose_inlay(labels,isl,cameras['auto1'][1],report['fender_fill'])
    for group,ids in TRIM.items():
        labels[np.isin(isl,ids)]=options['trim'][group]
    # Suppress isolated colour fragments below the reliable camera resolution.
    for k in (1,2):
        parts,count=nd.label(labels==k)
        labels[(labels==k)&(np.bincount(parts.ravel())[parts]<55)]=0
    labels=nd.median_filter(labels,size=3)
    labels[protected]=0
    labels,weights,report['edge_cleanup']=clean_edges(labels,isl,protected)
    for key,(data,ref) in cameras.items():
        u,v,p,a,h=data
        expect=sample(ref,np.where((p==125)&(v<1024),1-a,a),h)
        actual=labels[v,u]
        valid=np.isin(p,SIDE if key=='side' else [*TOP,*[PAIRS[k] for k in TOP]])&~protected[v,u]
        mismatch=valid&(actual!=expect)
        missing=valid&(actual==0)&(expect!=0)
        report['views'][key]=dict(mapped=int(valid.sum()),mismatch=int(mismatch.sum()),missing_graphic=int(missing.sum()),
            low_confidence=int((valid&uncertain[v,u]).sum()))
        comparison(d,key,colors,valid,expect,actual,mismatch,uncertain[v,u])
        report['views'][key]['seam_checks']='before final filtering and symmetry'
    Image.fromarray(np.where(uncertain[:,:,None],[255,85,80],np.asarray(colors)[labels]).astype('uint8')).save(d/'inspect-confidence.png')
    report['unselected_views']=sorted(set(KEYS)-set(regions))
    (d/'inspection.json').write_text(json.dumps(report,indent=2))
    misses=sum(v['missing_graphic'] for v in report['views'].values())
    return write_materials(d,name,options,colors,isl,labels,weights,protected,
        f'Intelligent Transfer • {misses:,} expected graphic samples show base paint. See Inspection views and inspection.json.')

def write_materials(d,name,options,colors,isl,labels,weights,protected,about):
    # Bleed paint beyond island boundaries for texture filtering.
    rim=nd.distance_transform_edt(isl==0,return_distances=False,return_indices=True)
    filled=labels[tuple(rim)]
    filled[protected]=0
    coverage=weights[tuple(rim)]
    coverage[protected]=[255,0,0]
    Image.fromarray(coverage).save(d/'art/coverage.png')
    steps=[]
    for i in (1,2):
        file='art/'+ROLES[i]+'.png'
        Image.fromarray((filled==i).astype('uint8')*255).save(d/file)
        steps.append(dict(op='fill',material=ROLES[i],image=file))
    specs=[[188,69,16],[30,54,25],[62,42,20]] if options['pearl'] else [[32,68,32]]*3
    mats={role:dict(colour=rgb,spec=spec) for role,rgb,spec in zip(ROLES,colors,specs)}

    return dict(car=cal.P217,name=name,materials=mats,steps=steps,edge_weights=dict(file='art/coverage.png',roles=ROLES),template_decals=False,native_resolution=True,
        about=about)

def comparison(d,key,colors,valid,expected,actual,mismatch,weak):
    palette=np.array(colors,'uint8')
    h,w=valid.shape
    canvas=Image.new('RGB',(3*w,h+40),'#131823')
    draw=ImageDraw.Draw(canvas)
    for i,(title,labels) in enumerate([('Reference on mapped panels',expected),('Projected paint',actual),('Pink = difference   /   cyan = uncertain',actual)]):
        rgb=palette[labels]
        rgb[~valid]=[32,38,51]
        if i==2:
            rgb[weak&valid]=[44,219,224]
            rgb[mismatch]=[255,55,140]
        canvas.paste(Image.fromarray(rgb),(w*i,35))
        draw.text((w*i+12,10),title,fill='white')
    canvas.save(d/('inspect-'+key+'.png'))

