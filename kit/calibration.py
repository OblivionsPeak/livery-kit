"""Shared camera and panel profiles for Calibration Studio and Concept Studio."""
import json
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import Delaunay, QhullError

P217 = 'dallarap217'
GTP = 'cadillacvseriesrgtp'
CARS = {P217:'Dallara P217', GTP:'Cadillac V-Series.R GTP'}
LABELS = {'auto3':'Front 3/4','auto2':'Front','auto4':'Rear 3/4','auto1':'Overhead','side':'Side'}
ORDER = ['Overhead','Front','Front 3/4','Rear 3/4','Side']   # F9 order prompted by tools/studio_capture.py
ROOT = Path(__file__).resolve().parents[1]
EXTRA = {
    P217: {'cap faces':[17,37,219,229,47,216], 'cap returns':[21,223]},
    GTP: {'mirror assemblies':[140,82], 'wing plane':[176], 'wing flap':[173]}
}
FIELDS = {
    P217: [(1776,952,1892,1096),(1260,1692,1400,1822),(1260,226,1400,356)],
    GTP: [(384,1050,512,1190),(384,1536,512,1664),(384,576,512,704),
          (1480,1930,1560,2000),(1480,240,1560,310)]
}


def manifest(folder):
    """views.json: [{key, label}] in capture order. Empty when the car has none."""
    path = folder/'local/views/views.json'
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else []


def views(folder):
    """Label -> key. Legacy keys keep their order; manifest keys follow in capture order."""
    base = folder/'local/views'
    named = {v['key']:v['label'] for v in manifest(folder)}
    keys = list(LABELS) + list(named) + sorted(p.stem for p in base.glob('angle-*.npz'))
    keys += sorted(p.stem for p in base.glob('capture-*.npz'))
    result = {}
    for k in dict.fromkeys(keys):
        if not ((base/(k+'.npz')).exists() and (base/(k+'.png')).exists()):continue
        label = named.get(k) or LABELS.get(k)
        if not label or label in result:
            label = 'F9 / '+k[8:] if k.startswith('capture-') else 'Custom / '+k[6:]
        result[label] = k
    return result


def record(folder, keys, first=1, replace=False):
    """Append new F9 keys (capture-<stamp>-<n>) to views.json, labelled by ORDER from position `first`.
    replace: a retaken angle takes the old one's place; the old files move to views/replaced."""
    entries = manifest(folder)
    if replace:
        gone = {ORDER[int(k.rsplit('-',1)[1])-2+first] for k in keys}
        for e in [e for e in entries if e['label'] in gone]:
            entries.remove(e)
            for ext in ('.npz','.png'):
                old = folder/'local/views'/(e['key']+ext)
                if old.exists():
                    (old.parent/'replaced').mkdir(exist_ok=True)
                    old.replace(old.parent/'replaced'/old.name)
        dump(folder/'local/views/views.json',entries)
    used = set(views(folder)) | {e['label'] for e in entries}
    for k in keys:
        n = int(k.rsplit('-',1)[1])
        i = n-1+first-1
        label = ORDER[i] if i<len(ORDER) else f'View {n}'
        if label in used:label += ' / '+k[8:]
        used.add(label)
        entries.append(dict(key=k,label=label))
    dump(folder/'local/views/views.json',entries)


def read(folder):
    profile = folder/'local/calibration.json'
    if profile.exists():
        return json.loads(profile.read_text(encoding='utf8'))
    return dict(names={}, boxes=[])


def write(folder, profile):
    dump(folder/'local/calibration.json',profile)


def dump(path, data):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf8') as stream:
        json.dump(data,stream,indent=2)
    Path(stream.name).replace(path)


def zones(folder, profile=None):
    meta = json.loads((folder/'car.json').read_text(encoding='utf8'))
    result = dict(meta['zones'])
    result.update(EXTRA.get(folder.name,{}))
    for panel, name in (profile or read(folder))['names'].items():
        result[name] = [int(panel)]
    return result


def clearance(car, size, boxes=()):
    if car in FIELDS:
        if size != 2048:raise ValueError('This profile requires a supported 2048 px template.')
        fields = FIELDS[car]
    else:   # other cars: car.json "number_fields" [[x0,y0,x1,y1]], else nothing reserved
        meta = ROOT/'cars'/car/'car.json'
        fields = json.loads(meta.read_text(encoding='utf8')).get('number_fields',[]) if meta.exists() else []
    mask = np.zeros((size,size),bool)
    for x,y,r,b in [*fields,*boxes]:
        if not (0<=x<r<=size and 0<=y<b<=size):
            raise ValueError('Clearance rectangle is outside the template.')
        mask[y:b,x:r] = True
    return mask


def projected(view, islands):
    n = len(islands)
    uv = view['uv'].astype('float32')
    valid = (view['mask']>128) & np.isfinite(uv).all(2)
    x,y = np.rint(np.nan_to_num(uv)).clip(-1,n).astype(int).transpose(2,0,1)
    valid &= (x>=0)&(y>=0)&(x<n)&(y<n)
    x[~valid] = y[~valid] = 0
    panels = np.where(valid,islands[y,x],0)
    return x,y,panels


def stretch(view, panels):
    """Ratio of principal scales from local UV derivatives, excluding seams."""
    uv = view['uv'].astype(float)
    a,b = (np.roll(uv,-1,axis)-uv for axis in (0,1))
    ok = (panels>0) & (panels==np.roll(panels,-1,0)) & (panels==np.roll(panels,-1,1))
    ok[-1,:] = False
    ok[:,-1] = False
    det = np.abs(a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0])
    trace = (a*a+b*b).sum(2)
    # r + 1/r > 3 + 1/3 when the principal scale ratio exceeds three.
    return ok & (trace>0.05) & (trace>det*(3+1/3))


def interpolate(size, pairs, islands):
    """Fit separate triangles per connected template island, never across panel gaps."""
    w,h = size
    if w*h>17000000:
        raise ValueError('Crop the screenshot below 17 megapixels first.')
    groups = {}
    for (x,y),(u,v) in pairs:
        if not (0<=x<w and 0<=y<h and 0<=u<len(islands) and 0<=v<len(islands)):
            raise ValueError('Point outside image.')
        panel = int(islands[v,u])
        if not panel:
            raise ValueError('Choose a painted panel on the template.')
        groups.setdefault(panel,[]).append(((x,y),(u,v)))
    if not groups:
        raise ValueError('Mark at least three pairs on one panel.')
    uv = np.zeros((h,w,2),'float32')
    mask = np.zeros((h,w),'uint8')
    for panel, group in groups.items():
        a,b = np.asarray(group,float).transpose(1,0,2)
        if len(group)<3 or any(len(np.unique(p,axis=0))!=len(p) for p in (a,b)):
            raise ValueError(f'Panel {panel} needs at least three distinct pairs. Undo duplicate points.')
        try:
            tri = Delaunay(a)
        except QhullError:
            raise ValueError(f'Spread the points on panel {panel} away from a single line.') from None
        t = b[tri.simplices]
        det = np.linalg.det(t[:,1:]-t[:,0:1])
        if (det==0).any() or det.min()*det.max()<0:
            raise ValueError(f'Folded or flat triangles on panel {panel}. Check the point order.')
        x0,y0 = a.min(0).astype(int)
        x1,y1 = a.max(0).astype(int)+1
        for start in range(y0,y1,64):
            yy,xx = np.mgrid[start:min(y1,start+64),x0:x1]
            q = np.column_stack((xx.ravel(),yy.ravel()))
            ix = tri.find_simplex(q)
            q,ix = q[ix>=0],ix[ix>=0]
            f = tri.transform[ix]
            wt = np.einsum('nij,nj->ni', f[:,:2], q-f[:,2])
            mapped = np.einsum('ni,nij->nj', np.c_[wt,1-wt.sum(1)], t[ix])
            u,v = np.rint(mapped).astype(int).T
            keep = islands[v,u]==panel
            x,y = q[keep].T
            if mask[y,x].any():
                raise ValueError('Two panels overlap on the screenshot. Use smaller outlines.')
            mask[y,x] = 255
            uv[y,x] = mapped[keep]
    if not mask.any():raise ValueError("No paintable surface in these triangles.")
    return dict(uv=uv, mask=mask, shade=np.ones((h,w),'float16'))


def save_angle(folder, name, image, pairs, islands):
    slug = re.sub('[^a-z0-9]+','-',name.lower()).strip('-')[:42]
    if not slug:
        raise ValueError('Enter a name with letters or numbers.')
    key = 'angle-'+slug
    path = folder/'local/views'
    path.mkdir(parents=True,exist_ok=True)
    if any(path.glob(key+'.*')):
        raise ValueError('Choose a new angle name to keep existing sessions intact.')
    data = interpolate(image.size,pairs,islands)
    y,x = np.where(data['mask'])
    box = (max(0,x.min()-40),max(0,y.min()-40),min(image.width,x.max()+41),min(image.height,y.max()+41))
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        work = Path(tmp)
        image.crop(box).save(work/(key+'.png'))
        shifted = [[[a-box[0],b-box[1]],[u,v]] for (a,b),(u,v) in pairs]
        # Keep landmarks in cropped camera coordinates for later refinement.
        np.savez_compressed(work/(key+'.npz'),pairs=np.asarray(shifted,dtype=int),
                            **{k:v[box[1]:box[3],box[0]:box[2]] for k,v in data.items()})
        for ext in ('.png','.npz'):
            (work/(key+ext)).rename(path/(key+ext))
    return key

