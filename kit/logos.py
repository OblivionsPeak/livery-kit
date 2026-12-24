"""Reusable transparent artwork and calibration-specific P217 placements."""
import hashlib,json,io,re
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from PIL import Image,ImageOps

ROLES=('crest','fin','nose')
def normalize(pic):
    if pic.width*pic.height>24_000_000:raise ValueError('Use artwork under 24 megapixels.')
    im=pic.convert('RGBA')
    box=im.getchannel('A').getbbox()
    if not box:raise ValueError('Logo is fully transparent.')
    im=im.crop(box)
    im.thumbnail((2048,2048),Image.Resampling.LANCZOS)
    return im

def store(root,source):
    with Image.open(source,formats=['PNG']) as img:pic=normalize(img)
    buf=io.BytesIO()
    pic.save(buf,'PNG')
    data=buf.getvalue()
    key=hashlib.sha256(data).hexdigest()
    folder=Path(root)/'logo-library'
    folder.mkdir(exist_ok=True)
    file=folder/(key+'.png')
    if not file.exists():file.write_bytes(data)
    return key

def fetch(root,key):
    if not isinstance(key,str) or not re.fullmatch('[0-9a-f]{64}',key):raise ValueError('Invalid artwork identifier')
    data=(Path(root)/'logo-library'/(key+'.png')).read_bytes()
    if hashlib.sha256(data).hexdigest()!=key:raise ValueError('Artwork changed. Import the PNG again.')
    with Image.open(io.BytesIO(data)) as im:return normalize(im)

def crest_image(src):
    # Infer the two ink colours independently of the body palette.
    light=src.mean(2)
    shade=np.median(src[light<=np.percentile(light,45)],axis=0)
    shade=np.clip(shade*1.24-16,0,255)
    hi=np.percentile(light,93)
    opacity=np.clip((light-shade.mean()-13)/max(40,hi-shade.mean()-20),0,1)
    ink=shade+(255-shade)*opacity[:,:,None]
    h,w=light.shape
    y,x=np.indices((h,w))
    radius=max(1,min(h,w)*.11)
    dist=np.hypot(np.maximum(0,abs(x-(w-1)/2)-w/2+radius),np.maximum(0,abs(y-(h-1)/2)-h/2+radius))
    return Image.fromarray(np.dstack([ink,255*np.clip(radius+.5-dist,0,1)]).astype('uint8'))

def fin_image(src):
    light=src.mean(2)
    bright=(light>102)&(np.ptp(src,axis=2)<72)
    cc,n=nd.label(nd.binary_closing(bright,iterations=1))
    if not n:return None
    groups=np.bincount(cc.ravel())[1:]
    main=cc==groups.argmax()+1
    y,x=np.where(main)
    if np.ptp(x)<.4*light.shape[1] or np.ptp(y)<5:return None
    mask=nd.binary_dilation(main,iterations=2)
    # Exclude brightly coloured trim connected to the crop boundary.
    vivid=np.ptp(src,axis=2)>67
    edge=np.zeros_like(mask)
    edge[[0,-1],:]=True
    edge[:,[0,-1]]=True
    trim=nd.binary_propagation(edge&vivid,mask=vivid)
    alpha=np.clip((light-54)/70,0,1)*mask*~trim
    # A source car points left. The saved side asset points right.
    rgb=np.clip((src-28)*1.48,0,255)
    return ImageOps.mirror(normalize(Image.fromarray(np.dstack([rgb,alpha*255]).astype('uint8'))))

def extract(d,views,parts,colors,report):
    found={}
    if parts['side'][1] is not None:
        mask=np.array(Image.open(d/'art/side-classes.png'))==225
        y,x=np.where(mask)
        if y.size:
            found['crest']=crest_image(views['side'][y.min():y.max()+1,x.min():x.max()+1])
    if report['vector'].get('fin_mark'):
        a=views['side']
        h,w=a.shape[:2]
        mark=fin_image(a[round(.037*h):round(.19*h),round(.61*w):round(.745*w)])
        if mark is not None:found['fin']=mark
    for view,name in [('auto1','nose'),('side','side-badge')]:
        if parts[view][0] is None:continue
        labels=parts[view][0][1]
        if labels.any():
            found[name]=normalize(Image.fromarray(np.dstack([colors[labels],(labels>0).astype('uint8')*255])))
    return found

def plan(root,d,views,parts,colors,report,choices):
    found=extract(d,views,parts,colors,report)
    folder=d/'assets'
    folder.mkdir(exist_ok=True)
    for k,pic in found.items():pic.save(folder/(k+'.png'))
    records={}
    for role,key in choices.items():
        if role not in ROLES:raise ValueError('Unknown logo slot')
        found[role]=fetch(root,key)
        found[role].save(folder/(role+'-import.png'))
    for role,pic in found.items():
        records[role]=dict(source='library' if role in choices else 'sheet',
            file=role+('-import' if role in choices else '')+'.png',size=list(pic.size),placements=[])
    placements=[]
    def place(role,panel,cx,cy,w,h,turn=False,clear=False):
        pic=found[role]
        if role=='nose':pic=pic.transpose(Image.Transpose.ROTATE_180)
        if turn:pic=pic.transpose(Image.Transpose.ROTATE_90)
        factor=min(w/pic.width,h/pic.height)
        tw,th=max(1,round(factor*pic.width)),max(1,round(factor*pic.height))
        raster=np.asarray(pic.resize((tw,th),Image.Resampling.LANCZOS)).copy()
        # A narrow separation line keeps dark outlines legible on dark paint.
        if role=='fin':
            opaque=raster[:,:,3]>127
            border=opaque&~nd.binary_erosion(opaque)
            low=(np.linalg.norm(raster[:,:,:3].astype(float)-colors[0],axis=2)<95)&border
            if low.sum()>.22*border.sum():
                outline=nd.binary_dilation(opaque,iterations=2)&~opaque
                raster[outline]=[224,230,237,235]
        records[role]['placements'].append(dict(panel=panel,center=[cx,cy],size=[tw,th],paired=panel==115))
        placements.append((panel,cx,cy,w,h,raster,clear))
    if 'crest' in found:place('crest',115,502,1113,118,96,clear=parts['side'][1] is not None)
    if 'fin' in found:place('fin',115,730,1108,139,70,clear=bool(report['vector'].get('fin_mark')))
    if 'nose' in found:
        dest=report['reconstruction'].get('nose_badge')
        x,y,r=dest if isinstance(dest,list) else (1936,1024,36)
        place('nose',125,x,y,2*r,2*r,clear=isinstance(dest,list) or bool(report.get('nose_crest')))
    elif 'crest' in found and report.get('nose_crest'):
        place('crest',125,1936,1024,68,84,turn=True,clear=True)
    (folder/'manifest.json').write_text(json.dumps(records,indent=2))
    report['assets']=records
    return placements

def layers(placements,isl,blocked,clean,colors):
    """Return sparse overlays shared by paint and spec, preserving guard pixels."""
    result=[]
    for panel,cx,cy,w,h,im,clear in placements:
        th,tw=im.shape[:2]
        canvas=np.zeros((h+6,w+6,4),'uint8')
        x,y=(w+6-tw)//2,(h+6-th)//2
        canvas[y:y+th,x:x+tw]=im
        yy,xx=np.indices(canvas.shape[:2])
        row=cy+yy-h//2-3
        col=cx+xx-w//2-3
        for rr in ([row,2047-row] if panel==115 else [row]):
            use=(isl[rr,col]==panel)&~blocked[rr,col]
            if not clear:use&=canvas[:,:,3]>0
            ij=rr[use],col[use]
            rgba=canvas[use].astype('f')
            alpha=rgba[:,3:]/255
            solid=alpha[:,0]>=.5
            ids=cKDTree(colors).query(rgba[:,:3])[1]
            clean[ij]=np.where(solid,ids,0 if clear else clean[ij])
            result.append((ij,rgba[:,:3],alpha,clear))
    return result

def apply(pixels,overlays,table,paint):
    for ij,rgb,a,clear in overlays:
        under=table[0] if clear else pixels[ij]
        top=rgb if paint else np.array([32,54,22])
        pixels[ij]=under*(1-a)+top*a

