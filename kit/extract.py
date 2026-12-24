"""Local separation and registration of a flat, three-colour side elevation."""
from io import BytesIO
import base64,json
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from . import transfer_v5 as v5

GROUPS=('Off','Emblem','Rays')

def encode(im):
    f=BytesIO()
    im.save(f,format='PNG')
    return base64.b64encode(f.getvalue()).decode('ascii')

def decode(data):
    with Image.open(BytesIO(base64.b64decode(data))) as im:return np.array(im)

def extract(image,flip=False):
    im=image.convert('RGB')
    im.thumbnail((1800,1200))
    a=np.array(im,dtype='f')
    vivid=np.ptp(a,axis=2)>38
    # Find the first substantial elevation, skipping empty inter-view rows.
    runs=nd.find_objects(nd.label(nd.binary_closing(vivid.mean(1)>.035,iterations=3))[0])
    runs=[s[0] for s in runs if s[0].stop-s[0].start>im.height*.12]
    if not runs:raise ValueError('Load a flat, coloured side view on a neutral background.')
    y1,y2=runs[0].start-3,runs[0].stop+3
    im=im.crop((0,y1,im.width,y2))
    if flip:im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    colors=v5.palette(im)
    a=np.array(im,dtype='f')
    dist=np.stack([np.linalg.norm(a-c,axis=2) for c in colors])
    cls=dist.argmin(0)
    cls[(dist.min(0)>78)|(np.ptp(a,axis=2)<35)]=0
    h,w=cls.shape
    ids=np.zeros(cls.shape,'uint8')
    layers=[]
    for role in (1,2):
        labels,n=nd.label(cls==role)
        for i,box in enumerate(nd.find_objects(labels),1):
            local=labels[box]==i
            if local.sum()<max(30,h*w*.001):continue
            # Split narrow bridges between substantial colour masses.
            core=nd.binary_erosion(local,iterations=max(2,round(w*.006)))
            seeds,count=nd.label(core)
            good=np.where(np.bincount(seeds.ravel())>local.sum()*.09)[0]
            good=good[good!=0]
            if len(good)>1:
                keep=np.isin(seeds,good)
                nearest=nd.distance_transform_edt(~keep,return_distances=False,return_indices=True)
                parts=[local&(seeds[tuple(nearest)]==j) for j in good]
            else:parts=[local]
            for part in parts:
                if len(layers)>=100:raise ValueError('Too many regions. Crop to a simpler side view.')
                y,x=np.where(part)
                l,r=int(x.min()+box[1].start),int(x.max()+box[1].start+1)
                t,b=int(y.min()+box[0].start),int(y.max()+box[0].start+1)
                mid=(l+r)/2/w
                group='Off'
                if b>.15*h and .32<mid<.66 and (r-l)>.055*w:group='Emblem'
                elif .60<mid<.91 and r-l>.13*w and b-t>.10*h and part.sum()/((r-l)*(b-t))>.14:group='Rays'
                idx=len(layers)+1
                ids[box][part]=idx
                layers.append(dict(id=idx,role=role,original=role,box=[l,t,r,b],group=group,dx=0,dy=0,size=100))
    if not layers:raise ValueError('No separate graphic regions found.')
    from .adaptive import distribution
    return dict(reference=distribution(cls[:,::-1]),mask=encode(Image.fromarray(ids)),layers=layers,palette=colors,flip=flip)

def bounds(layers):
    l,t,r,b=zip(*(p['box'] for p in layers))
    return min(l),min(t),max(r),max(b)

def atlas(data,selected=None):
    ids=decode(data['mask'])
    h,w=ids.shape
    result=np.zeros_like(ids)
    for part in data['layers']:
        if selected is not None and part['id']!=selected:continue
        l,t,r,b=part['box']
        size=part['size']/100
        tile=Image.fromarray((ids[t:b,l:r]==part['id']).astype('uint8')*255)
        tile=tile.resize((max(1,round((r-l)*size)),max(1,round((b-t)*size))),Image.Resampling.LANCZOS)
        temp=Image.new('L',(w,h))
        temp.paste(tile,((l+r-tile.width)//2+part['dx'],(t+b-tile.height)//2+part['dy']))
        result[np.array(temp)>=128]=part['role']
    return result

def renderer(data):
    groups=[]
    for name in GROUPS[1:]:
        layers=[k for k in data['layers'] if k['group']==name]
        if not layers:
            if name=='Emblem':raise ValueError('Assign at least one region to Emblem.')
            continue
        a=atlas(dict(data,layers=layers))
        l,t,r,b=bounds(layers)
        # Remove small spurs left at a colour bridge without eroding thin stripes.
        for part in layers:
            l0,t0,r0,b0=part['box']
            if name=='Emblem' and min(r0-l0,b0-t0)>.25*(r-l):
                mask=a==part['role']
                region=nd.binary_opening(mask,iterations=max(2,round((r-l)*.045)))
                keep=nd.binary_dilation(region,iterations=2)
                a[mask&~keep&(decode(data['mask'])==part['id'])&(np.arange(a.shape[0])[:,None]<t0+.78*(b0-t0))]=0
        fields=[nd.gaussian_filter((a==k).astype('f'),1.35) for k in (1,2)]
        groups.append((l,t,r,b,fields))
    def sample(x,y,cx,cy,radius,style,spread):
        result=np.zeros(x.shape,'uint8')
        for n,(left,top,right,bottom,fields) in reversed(list(enumerate(groups))):
            if n==0:
                px=(left+right)/2-(x-cx)*(right-left)/(2*radius)
                py=(top+bottom)/2+(y-cy)*(bottom-top)/(2*radius)
            else:
                px=right-(x-232)*(right-left)/(cx-232-.12*radius)
                py=top+(y-45)*(bottom-top)/(cy-45+spread-11)
            use=(px>=0)&(px<fields[0].shape[1])&(py>=0)&(py<fields[0].shape[0])
            if n:use&=(x-cx)**2+(y-cy)**2>(radius+3)**2
            for k,field in enumerate(fields,1):
                result[use&(nd.map_coordinates(field,[py,px],order=1)>.5)]=k
        return result
    return sample

def export(d,data,colors):
    folder=d/'art/extracted'
    folder.mkdir(exist_ok=True)
    ids=decode(data['mask'])
    Image.fromarray(ids).save(folder/'region-ids.png')
    (folder/'layers.json').write_text(json.dumps({k:v for k,v in data.items() if k!='mask'},indent=2))
    for part in data['layers']:
        rgba=np.zeros((*ids.shape,4),'uint8')
        rgba[atlas(data,part['id'])>0]=[*colors[part['role']],255]
        Image.fromarray(rgba).save(folder/f"region-{part['id']:02}.png")

