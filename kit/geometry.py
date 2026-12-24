"""Procedural concepts for the calibrated Dallara P217. All distances in side camera pixels."""
import json
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from . import concept, calibration as cal, transfer_v5 as v5

SOLAR=[[89,11,100],[255,60,18],[255,205,4]]
STYLES=('Solar Rift','Orbit','Chevron')

def fit(safe,margin,scale):
    # Leave enough room behind the emblem for three diverging ribbons.
    y,x=np.indices(safe.shape)
    room=nd.distance_transform_edt(safe)
    score=room-.16*abs(x-310)-.06*abs(y-78)
    cy,cx=np.unravel_index(score.argmax(),score.shape)
    r=int((room[cy,cx]-margin)*scale/100)
    if r<22 or r>=room[cy,cx]:
        raise ValueError('No clear space for a readable emblem. Check clearance or reduce margin.')
    return int(cx),int(cy),r,float(room[cy,cx]-r)

def emblem(x,y,r,style):
    disk=x*x+y*y<=r*r
    a=np.zeros(x.shape,'uint8')
    if style=='Solar Rift':
        a[disk&(y<=.12*r)]=2
        for start in (.21,.49,.77):
            a[disk&(y>=r*start)&(y<r*(start+.18))]=1
    elif style=='Orbit':
        a[disk]=2
        a[x*x+y*y<(.74*r)**2]=0
        a[x*x+y*y<(.53*r)**2]=1
    elif style=='Chevron':
        for i,k in enumerate([1,2]):
            a[disk&(abs(x+.58*abs(y)-r*(.55-.82*i))<.27*r)]=k
    else:raise ValueError('Unknown layout')
    return a

def plan(root,isl,protected,style,margin,scale,mode=None,reference=None,choice=1,split=False,extraction=None):
    if not 2<=margin<=14 or not 70<=scale<=100:raise ValueError('Invalid geometry settings')
    cam=concept.camera(root,cal.P217,'side')
    u,v,p=cal.projected(cam,isl)
    if p.shape!=(327,1014):raise ValueError('This profile needs the original P217 side calibration.')
    y,x=np.indices(p.shape)
    # Measured fuel filler and cockpit hardware are on painted island 115.
    hardware=((x-450)**2+(y-130)**2<39**2)|(x>409)|(y>116)
    clear=~(protected[v,u]|protected[2047-v,u])
    safe=nd.binary_closing((p==115)&(v>=1024),iterations=2)&clear&~hardware
    if split:
        from . import decompose
        a,report=decompose.compose(isl,protected,(u,v,p),style,margin,scale,mode or 'Balanced',reference,choice,extraction)
    else:
        a,report=single_panel(isl,protected,u,v,p,safe,style,margin,scale,mode,reference,choice)
    a=finish(a,isl,protected)
    if extraction and extraction.get('views'):
        from . import multiview
        report['views']=multiview.apply(root,a,isl,protected,extraction['views'])
    return a,report

def single_panel(isl,protected,u,v,p,safe,style,margin,scale,mode,reference,choice):
    ranking={}
    if mode:
        from . import adaptive
        pick,ranking=adaptive.rank(safe,isl,protected,(u,v,p),margin,scale,style,mode,reference,choice)
        cx,cy=pick['center']
        r,pad=pick['radius'],pick['pad']
    else:
        cx,cy,r,pad=fit(safe,margin,scale)
    a=np.zeros_like(isl,dtype='uint8')
    row,col=np.where((isl==115)&(np.arange(2048)[:,None]>=1024))
    # The planar fin has uniform scale above the transition to the engine cover.
    sy,sx=np.where((p==115)&(np.indices(p.shape)[0]<97)&(np.indices(p.shape)[1]<400))
    x,y=[np.polyval(np.polyfit(values,target,1),dest) for values,target,dest in
         [(u[sy,sx],sx,col),(v[sy,sx],sy,row)]]
    dx,dy=x-cx,y-cy
    ink=emblem(dx,dy,r,style)
    t=np.clip((-dx-r)/(cx-r-190),0,1)
    for j,k in enumerate((1,2,1)):
        axis=cy+(j-1)*(13+pick['spread']*t) if mode else cy+(j-1)*(13+16*t)-4*t
        ink[(dx<-r-5)&(abs(y-axis)<4+4*t)]=k
    a[row,col]=ink
    row,col=np.where(isl==208)
    # Repeated sill bands taper toward the number recess.
    t=(col-714)/357
    # Fit a smooth baseline to the sill at a constant screen height.
    keep=(p[228:235]==208)&(u[228:235]>=710)&(u[228:235]<=1080)
    ux=u[228:235][keep]
    vy=v[228:235][keep]
    if len(ux)<100:raise ValueError('Insufficient calibrated sill samples.')
    from scipy.interpolate import UnivariateSpline
    bins=np.arange(720,1071,12)
    heights=[np.median(vy[abs(ux.astype(float)-b)<10]) if np.any(abs(ux.astype(float)-b)<10) else np.nan for b in bins]
    ok=np.isfinite(heights)
    base=UnivariateSpline(bins[ok],np.asarray(heights)[ok],s=80,ext=3)
    y=(row-base(col))/1.9+231
    for j,k in enumerate((1,2,1)):
        band=(t>0)&(t<1)&(abs(y-(232-4*t+13*(j-1)))<5*(1-.55*t))
        a[row[band],col[band]]=k
    if mode:
        a[row,col]=adaptive.sweep(row,col,pick['end'],pick['depth'])
        row,col=np.where(isl==200)
        a[row,col]=adaptive.arch(row,col,pick['width'])
    return a,dict(style=style,side_center=[cx,cy],radius=r,clearance_px=pad,panel=115,**ranking)

def finish(a,isl,protected):
    yy,xx=np.ogrid[:2048,:2048]
    offset=abs(yy-1023.5)
    # Rear deck ribbons follow the panel's measured cross-section.
    for panel in (162,):
        row,col=np.where(isl==panel)
        low=np.full(2048,2048)
        high=np.zeros(2048,int)
        np.minimum.at(low,col,row)
        np.maximum.at(high,col,row)
        span=high-low
        ok=span>55
        if not ok.any():continue
        center=nd.gaussian_filter1d(np.interp(np.arange(2048),np.where(ok)[0],((low+high)*.5)[ok]),22)
        t=(1060-col)/710
        for j,k in enumerate((1,2,1)):
            stripe=(t>0)&(abs(row-center[col]-(j-1)*(16+34*t))<5+11*t)
            a[row[stripe],col[stripe]]=k
    a[(isl==222)&(xx>485)&(xx<934)&(abs(yy-1853-.10*(xx-715))<14)]=1
    front=(isl==158)|((isl==208)&(xx>1450))
    a[front]=1
    a[front&(((isl==158)&(xx>1910))|((isl==208)&(xx>1720)))]=2
    nose=(isl==125)|((isl==130)&(xx>1540))
    span=117*np.sqrt(1-np.clip((xx-1690)/281,0,1)**2.45)
    a[nose&(offset>=span)&(xx>1610)]=1
    a[nose&(xx>1960)&(offset>155)]=2
    t=np.clip((xx-879)/220,0,1)
    a[(isl==115)&(offset<39*t*t*(3-2*t))]=1
    for panel,other in v5.PAIRS.items():
        match=(isl==other)&(isl[::-1]==panel)&(yy<1024)
        a[match]=a[::-1][match]
    for ids in v5.TRIM.values():a[np.isin(isl,ids)]=2
    a[protected]=0
    return a

def generate(root,name,style=STYLES[0],margin=5,scale=100,palette=SOLAR,decal=None,pearl=True,mode='Balanced',reference=None,choice=1,split=False,extraction=None,original=None):
    folder=root/'cars'/cal.P217
    isl=np.load(folder/'islands.npz')['islands']
    guard=cal.clearance(cal.P217,2048,cal.read(folder)['boxes'])|concept.fp.reserve(cal.P217,2048,False,decal)
    params=dict(style=style,margin=margin,scale=scale,mode=mode,reference=reference,choice=choice,split=split,extraction=extraction)
    a,_=plan(root,isl,guard,**params)
    view=concept.camera(root,cal.P217,'auto3')
    source=original if original is not None else concept.preview(view,np.asarray(palette,'uint8')[a])
    opt=dict(version=5,geometry=params,palette=palette,pearl=pearl,regions={},offsets=v5.DEFAULT,
             trim={k:2 for k in v5.TRIM})
    return concept.create(root,cal.P217,name,source,'auto3',[],numbers=True,decal=decal,starter=opt)

def build(root,d,name,options,protected,isl):
    a,report=plan(root,isl,protected,**options['geometry'])
    data=options['geometry'].get('extraction')
    if data:
        from . import extract
        extract.export(d,data,options['palette'])
        if data.get('views'):
            from . import multiview
            multiview.export(d/'art/extracted',data['views'],options['palette'])
        report['extracted_regions']=len(data['layers'])
        report['placed_regions']=sum(p['group']!='Off' for p in data['layers'])
    labels,weights,stats=v5.clean_edges(a,isl,protected,procedural=True)
    report['edges']=stats
    (d/'geometry.json').write_text(json.dumps(report,indent=2))
    Image.fromarray(labels).save(d/'art/geometry-target.png')
    return v5.write_materials(d,name,options,options['palette'],isl,labels,weights,protected,
                              'Geometry-aware P217 • See geometry.json for emblem placement.')

