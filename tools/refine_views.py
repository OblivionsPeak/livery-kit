"""Refine iRacing camera maps from the five F9 colour plates. All images use RGB."""
import cv2
import numpy as np

def tri(x,p):
 t=x%p
 return np.minimum(t,p-1-t)/(p/2-1)
def coords(shots,orig,isl):
 g,r,m,f,k=[p.astype('float32') for p in shots]
 changed=np.maximum.reduce([np.abs(p-g).max(2) for p in (r,m,f)])>9
 blue=np.maximum.reduce([np.abs(p[:,:,2]-g[:,:,2]*.843) for p in (r,m,f)])
 active=orig|(changed & (blue<12) & (g.mean(2)>12))
 y,x=np.where(active)
 def fit(ch):
  gray=g[y,x,ch,None]
  obs=np.stack([p[y,x,ch] for p in (r,m,f)],axis=-1)
  delta=150*(obs-gray)/np.maximum(gray,16)
  # invert illumination for every 128px segment of the colour code
  t=np.arange(0,2048,128,dtype=np.float32)
  def codes(x):return np.stack([x/2047,tri(x,512),tri(x,256)],1)*215-110
  a=codes(t)
  d=(codes(t+127)-a)
  aa=(a*a).sum(1)
  ad=(a*d).sum(1)
  dd=(d*d).sum(1)
  # linear least squares, weak prior on the contrast multiplier
  reg=28**2
  da=delta@a.T + reg*.94
  db=delta@d.T
  u=np.clip(((aa+reg)*db-ad*da)/np.maximum(da*dd-db*ad,1),0,1)
  gg=(da+u*db)/(aa+reg+u*(2*ad+u*dd))
  gg=np.clip(gg,.25,1.3)
  u=np.clip((db/gg-ad)/dd,0,1)
  loss=np.maximum(0,(delta*delta).sum(1)[:,None]+reg*.94**2-2*gg*(da+u*db)+gg**2*(aa+reg+u*(2*ad+u*dd)))
  ix=np.arange(len(y)),loss.argmin(1)
  return t[ix[1]]+127*u[ix],np.sqrt(loss[ix]),gg[ix]
 xx,a,gx=fit(0)
 yy,b,gy=fit(1)
 uv=np.zeros((*orig.shape,2),'float32')
 uv[y,x]=np.column_stack([xx,yy])
 err=np.full(orig.shape,100,'float32')
 err[y,x]=np.maximum(a,b)
 return uv,err,active
def stats(uv,mask,shots,isl,grid):
 g,k=shots[0],shots[-1]
 obs=k.astype('float32')/np.maximum(g.astype('float32'),8)*150
 pred=cv2.remap(grid,uv,None,cv2.INTER_NEAREST).astype('float32')
 ok=mask&(g.mean(-1)>40)
 e=np.abs(pred-obs).mean(2)
 exact=np.mean(e[ok]<45)
 for dy in range(-2,3):
  for dx in range(-2,3):
   e=np.minimum(e,np.abs(np.roll(pred,(dy,dx),(0,1))-obs).mean(2))
 ids=cv2.remap(isl.astype('float32'),uv,None,cv2.INTER_NEAREST)
 return np.round([exact*100,np.mean(e[ok]<45)*100,np.mean(ids[mask]>0)*100],2),e
def phase(uv,err,active,orig,old,isl,shots,grid):
 g=shots[0].astype('float32')
 obs=shots[4].astype('float32')/np.maximum(g,8)*150
 ids=isl.astype('float32')
 def blur(a,n=5):return cv2.blur(a,(n,n))
 def score(v):
  p=cv2.remap(grid,v,None,cv2.INTER_LINEAR).astype('float32')
  e=np.minimum(np.abs(p-obs).mean(-1),95)
  inside=cv2.remap(ids,v,None,cv2.INTER_NEAREST)>0
  return blur(e,5)+blur((~inside).astype('float32'),5)*16
 def med(v):return cv2.medianBlur(v,5)
 for i in range(2):
  mid=med(uv)
  near=(np.abs(uv-mid).max(2)<18)
  support=blur(near.astype('float32'))
  uv=np.where((~near&(support>.5)&active)[:,:,None],mid,uv)
 # Reflect triangle stripes at the 256 and 128 boundaries
 alt=old.copy()
 alt[~orig]=uv[~orig]
 def flip(a):
  return np.clip(512*np.rint((a+.5)/256)-1-a,0,2047)
 reflected=flip(uv)
 candidates=[uv,alt,np.dstack((reflected[:,:,0],uv[:,:,1])),np.dstack((uv[:,:,0],reflected[:,:,1])),reflected]
 arr=np.stack(candidates)
 losses=np.stack([score(v) for v in candidates])
 delta=np.abs(arr-uv).max(-1)
 losses+=np.minimum(delta*.12,12)
 losses[1]+=np.where(delta[1]<17,0,8)
 losses[2:]+=3
 idx=np.argmin(losses,axis=0)
 y,x=np.indices(active.shape)
 for i in range(2):
  cur=arr[idx,y,x]
  smooth=med(cur)
  # Penalize flips near a continuous surface
  jump=np.minimum(np.abs(arr-smooth).max(-1)*.48,22)
  idx=np.argmin(losses+jump,axis=0)
 result=arr[idx,y,x]
 for i in range(2):
  mid=med(result)
  diff=np.abs(result-mid).max(2)
  support=blur(((diff<20)&active).astype('float32'))
  move=(support>.54)&active
  result[move]=np.where((diff[move]>10)[:,None],mid[move],result[move]*.4+mid[move]*.6)
 new=active&((err<13)|orig)
 new=orig|(cv2.morphologyEx(new.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),'uint8'))>0)
 return result,new
def polish(uv,active,isl):
 # Detect reflected folds at multiple scales, only within a single continuous sheet region.
 panel=cv2.remap(isl.astype('float32'),uv,None,cv2.INTER_NEAREST)
 out=uv.copy()
 for j in (0,1):
  a=out[:,:,j].copy()
  for k in (35,19,11):
   # coarse order statistic to reject spikes without swallowing edges
   b=np.clip(np.rint(a/8),0,255).astype('uint8')
   med=cv2.medianBlur(b,k).astype('float32')*8
   alt=512*np.rint((a+.5)/256)-1-a
   choose=active&(np.abs(a-med)>19)&(np.abs(alt-med)+12<np.abs(a-med))&(np.abs(alt-med)<21)
   trial=out.copy()
   trial[:,:,j]=alt
   pi=cv2.remap(isl.astype('float32'),trial,None,cv2.INTER_NEAREST)
   choose &= (pi>0)&((pi==panel)|(panel==0))
   a[choose]=alt[choose]
  out[:,:,j]=a
 # Fill short gaps in the derivatives where a stripe reverses.
 panel=cv2.remap(isl.astype('float32'),out,None,cv2.INTER_NEAREST)
 for radius in (14,8,4,2):
  total=np.zeros_like(out)
  wt=np.zeros_like(panel)
  for dy,dx in [(0,radius),(radius,0),(radius,radius),(radius,-radius)]:
   f=np.roll(out,(dy,dx),(0,1))
   b=np.roll(out,(-dy,-dx),(0,1))
   ok=(panel>0)&(np.roll(panel,(dy,dx),(0,1))==panel)&(np.roll(panel,(-dy,-dx),(0,1))==panel)
   dif=np.abs(f-b).max(-1)
   mid=(f+b)*.5
   gap=np.abs(out-mid).max(-1)
   ok &= (dif<radius*5+6)&(gap<radius*2+5)&active
   w=ok.astype('float32')/(1+dif/(radius*3))
   total+=mid*w[:,:,None]
   wt+=w
  mid=total/np.maximum(wt,.01)[:,:,None]
  bend=np.abs(mid-out)
  factor=np.clip((bend-2)/max(radius,3),.02,.85)
  out+=np.where((wt>.55)[:,:,None],(mid-out)*factor,0)
 return out
def continuous(uv,new,isl):
 # Directional chord interpolation across narrow turns. Reject seams and foreshortened edges.
 ids=cv2.remap(isl.astype('float32'),uv,None,cv2.INTER_NEAREST)
 ids[~new]=0
 out=uv.copy()
 for r in (16,10,6,3,2):
  total=np.zeros_like(out)
  weight=np.zeros_like(out)
  for axis in [0,1]:
   a,b=np.roll(out,r,axis),np.roll(out,-r,axis)
   valid=(ids>0)&(np.roll(ids,r,axis)==ids)&(np.roll(ids,-r,axis)==ids)
   valid&=np.max(np.abs(a-b),2)<r*7
   mid=.5*(a+b)
   delta=np.abs(mid-out)
   mid2=.5*(np.roll(out,r//2,axis)+np.roll(out,-r//2,axis))
   # Smooth straight runs and leave high curvature alone.
   factor=valid[:,:,None]*np.clip(1-np.abs(mid-mid2)/(.27*r+1.3),0,1)
   factor*=np.clip((np.abs(a-b)-delta*.75+2)/(r+2),.04,1)
   factor*=np.clip(1-delta/(r+2),0,1)
   total+=mid*factor
   weight+=factor
  mix=np.minimum(weight,.9)
  out+=(total/np.maximum(weight,1e-6)-out)*mix
 reject=cv2.remap(isl.astype('float32'),out,None,cv2.INTER_NEAREST)!=ids
 out[reject]=uv[reject]
 return out

def improve(data,shots,isl,grid_rgb):
 # Crop with guard space. Preserve the pixel frame used by saved landmark pairs.
 grid=grid_rgb
 mask=data['mask']>128
 yy,xx=np.where(mask)
 y0,y1=int(yy.min()),int(yy.max()+1)
 x0,x1=int(xx.min()),int(xx.max()+1)
 sl=np.s_[max(0,y0-40):y1+40,max(0,x0-40):x1+40]
 old=data['uv'][sl]
 mask=mask[sl]
 shots=[p[sl] for p in shots]
 orig,_=stats(old,mask,shots,isl,grid)
 uv,err,active=coords(shots,mask,isl)
 uv,new=phase(uv,err,active,mask,old,isl,shots,grid)
 uv=continuous(polish(uv,active,isl),new,isl)
 inside=cv2.remap(isl.astype('float32'),uv,None,cv2.INTER_NEAREST)>0
 # Recover missing samples only within the existing outline's bounding rectangle.
 bounds=np.zeros_like(mask)
 bounds[y0-sl[0].start:y1-sl[0].start,x0-sl[1].start:x1-sl[1].start]=True
 new=mask|(new&inside&bounds)
 same,_=stats(uv,mask,shots,isl,grid)
 full,e=stats(uv,new,shots,isl,grid)
 good=new&inside&(e<40)
 good=cv2.morphologyEx(good.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),'uint8'))>0
 report=dict(before=orig.tolist(),fixed=same.tolist(),expanded=full.tolist(),
             count=int(mask.sum()),now=int(new.sum()),trusted=int(good.sum()),previous=int((data['verified']>128).sum()))
 if not np.isfinite([orig,same,full]).all() or same[0]<orig[0] or same[1]<orig[1] or same[2]<orig[2] or not np.isfinite(uv[new]).all():
  return data,report
 out=dict(data)
 for key,v in [('uv',uv),('mask',new.astype('uint8')*255),('verified',good.astype('uint8')*255)]:
  out[key]=data[key].copy()
  out[key][sl]=v
 out['score']=full[1]/100
 return out,report

