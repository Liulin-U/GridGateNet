"""Scene-independent geometric/color grid proposal generator, CPU only."""
import os,sys,json,argparse,time,hashlib
from pathlib import Path
APP=Path(__file__).resolve().parent

import numpy as np,cv2,rhino3dm as rh
from scipy.signal import find_peaks
from scipy.ndimage import distance_transform_edt,label,gaussian_filter1d
from PIL import Image
from obj_bridge import read_obj, export_labels
from beam_refinement import refine
from beam_ranges import export_ranges

COLORS=np.array([[100,100,100],[228,174,64],[120,184,138],[73,125,86],[113,132,153],[163,104,190]],np.uint8)
NAMES={0:'待识别表面',1:'框架梁候选',2:'框格内表面',3:'框架外表面',4:'下部附属区域候选',5:'排水沟候选'}

def slope_plane(v,f,c):
 # Area sampling avoids bias from densely tessellated drainage structures.
 p=v[f[:,:3]].mean(1);fc=c[f[:,:3]].mean(1)/255
 normals=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
 area=np.linalg.norm(normals,axis=1);normals/=np.maximum(area[:,None],1e-15)
 bright=(fc.mean(1)>.55)&(np.ptp(fc,axis=1)<.20)&(area>0)
 scale=float(np.linalg.norm(np.ptp(v,axis=0)));tol=scale*.003
 if bright.sum()<30:bright=area>0
 rng=np.random.RandomState(42);pool=np.flatnonzero(bright)
 ix=rng.choice(pool,6000,replace=True,p=area[pool]/area[pool].sum());s=p[ix];best=-1
 for _ in range(500):
  a,b,d=s[rng.choice(len(s),3,replace=False)];n=np.cross(b-a,d-a);n/=max(np.linalg.norm(n),1e-15)
  score=(np.abs((s-a)@n)<tol).sum()
  if score>best:best=score;point=a;normal=n
 for _ in range(3):
  hit=np.abs((s-point)@normal)<tol*3
  point=s[hit].mean(0);_,_,axes=np.linalg.svd(s[hit]-point,full_matrices=False);normal=axes[-1]
 residual=np.abs((p-point)@normal);alignment=np.abs(normals@normal)
 # Reconstruction noise is allowed, but every beam face shares this plane test.
 tolerance=tol*3
 support=(residual<=tolerance)&(alignment>=.85)
 return support,residual,alignment,dict(point=point.tolist(),normal=normal.tolist(),distance_tolerance=float(tolerance),minimum_normal_alignment=.85,ransac_support=float(best/len(s)))

def plane_binary(binary,xy,f,support):
 mask=np.zeros_like(binary)
 for face in f[support]:
  cv2.fillConvexPoly(mask,xy[face[:3]],1)
  if face[2]!=face[3]:cv2.fillConvexPoly(mask,xy[face[[0,2,3]]],1)
 return binary*mask
def say(s):print(s,flush=True)

def read_mesh(path,metadata=None):
 if path.suffix.lower()=='.obj':
  v,f,c,oi,fi,info=read_obj(path)
  if metadata is not None:metadata.update(info)
  model=rh.File3dm()
  # OBJ has no unit metadata; values remain unchanged in all outputs.
  model.Settings.ModelUnitSystem=rh.UnitSystem.Meters
  return model,v,f,c,oi,fi
 if path.suffix.lower()!='.3dm':raise ValueError('仅支持 .3dm 或 .obj')
 model=rh.File3dm.Read(str(path))
 if model is None:raise ValueError('无法读取3dm文件')
 verts=[];faces=[];colors=[];objects=[];indices=[];offset=0
 for oi,obj in enumerate(model.Objects):
  g=obj.Geometry
  if not isinstance(g,rh.Mesh):raise ValueError('当前自动版本支持纯网格3dm；请先将曲面/实体转换为网格。')
  vv=np.array([[p.X,p.Y,p.Z] for p in g.Vertices]);ff=np.array(list(g.Faces),dtype=np.int32)
  if not len(ff):continue
  vc=np.array(list(g.VertexColors))
  if len(vc)==len(vv):cc=vc[:,:3]
  else:
   # Sample original texture if the model has UVs but no vertex colors.
   tex=None
   mi=obj.Attributes.MaterialIndex
   if 0<=mi<len(model.Materials):
    mat=model.Materials[mi];bt=mat.GetBitmapTexture()
    candidates=([Path(bt.FileName),path.parent/Path(bt.FileName).name] if bt else [])+[path.parent/(mat.Name+ext) for ext in ['.jpg','.png']]
    tex=next((x for x in candidates if x.is_file()),None)
   if tex is None or len(g.TextureCoordinates)!=len(vv):raise ValueError('网格缺少顶点颜色，也找不到可读取的对应纹理。请将原纹理与3dm放在同一文件夹。')
   im=np.array(Image.open(tex).convert('RGB'));uv=np.array([[p.X,p.Y] for p in g.TextureCoordinates]);uv[:,0]-=np.floor(np.median(uv[:,0]));uv=np.clip(uv,0,1)
   xy=np.round(np.c_[uv[:,0]*(im.shape[1]-1),(1-uv[:,1])*(im.shape[0]-1)]).astype(int);cc=im[xy[:,1],xy[:,0]]
  verts.append(vv);faces.append(ff+offset);colors.append(cc);objects.extend([oi]*len(ff));indices.extend(range(len(ff)));offset+=len(vv)
 if not faces:raise ValueError('模型中没有可分割的网格面')
 return model,np.concatenate(verts),np.concatenate(faces),np.concatenate(colors),np.array(objects),np.array(indices)

def render(v,f,colors,uv,step):
 origin=uv.min(0)-step*4;xy=np.round((uv-origin)/step).astype(np.int32);size=xy.max(0)+5
 if size.prod()>12000000:raise ValueError('投影栅格过大，模型长宽比异常')
 im=np.zeros((size[1],size[0],3),np.uint8);domain=np.zeros(im.shape[:2],np.uint8)
 fc=colors[f[:,:3]].mean(1).astype(np.uint8)
 for idx,face in enumerate(f):
  cv2.fillConvexPoly(im,xy[face[:3]],tuple(int(x) for x in fc[idx]));cv2.fillConvexPoly(domain,xy[face[:3]],1)
  if face[2]!=face[3]:
   cv2.fillConvexPoly(im,xy[face[[0,2,3]]],tuple(int(x) for x in fc[idx]));cv2.fillConvexPoly(domain,xy[face[[0,2,3]]],1)
 return im,domain,origin,xy

def concrete(im,domain):
 rgb=im.astype(np.float32)/255;value=rgb.mean(2);chroma=rgb.max(2)-rgb.min(2)
 threshold=max(.40,min(.68,float(np.percentile(value[domain>0],65))))
 score=np.clip((value-threshold+.07)/.25,0,1)*np.clip(1-chroma/.30,0,1)
 return score,(score>.32).astype(np.uint8)

def line_tracks(binary):
 H,W=binary.shape
 hlen=max(18,int(W*.025));vlen=max(18,int(H*.025));gap=max(3,int(min(H,W)*.010))
 hh=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((1,gap),np.uint8));hh=cv2.morphologyEx(hh,cv2.MORPH_OPEN,np.ones((1,hlen),np.uint8))
 vv=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((gap,1),np.uint8));vv=cv2.morphologyEx(vv,cv2.MORPH_OPEN,np.ones((vlen,1),np.uint8))
 def peaks(a):
  profile=gaussian_filter1d(a.astype(float),2)
  centered=np.maximum(profile-np.median(profile),0);acf=np.correlate(centered,centered,mode='full')[len(profile)-1:]
  low=max(16,int(min(H,W)*.03));high=max(low+2,int(len(profile)*.18));lags,_=find_peaks(acf[low:high]);lags=lags+low
  spacing=0
  if len(lags):
   strongest=acf[lags].max();good=lags[acf[lags]>=max(strongest*.72,acf[0]*.12)]
   if len(good):spacing=int(good[0])
  separation=max(9,int(spacing*.60),int(min(H,W)*.018))
  p,_=find_peaks(np.r_[0.,profile,0.],prominence=max(5,profile.max()*.08),distance=separation);p=p-1;p=p[(p>=0)&(p<len(profile))]
  return p
 ys=peaks(hh.sum(1));xs=peaks(vv.sum(0));tracks=[]
 # Fit gently sloping tracks to supported bright pixels in each peak band.
 for direction,coords,mask in [('h',ys,hh),('v',xs,vv)]:
  for center in coords:
   band=max(4,int(min(H,W)*.012));y,x=np.nonzero(mask)
   a,b=(x,y) if direction=='h' else (y,x);sel=abs(b-center)<band;a=a[sel];b=b[sel]
   if len(a)<25:continue
   lo,hi=np.percentile(a,[.2,99.8]);slope,intercept=np.polyfit(a,b,1)
   if abs(slope)>.15:continue
   tracks.append(dict(direction=direction,lo=float(lo),hi=float(hi),slope=float(slope),intercept=float(intercept)))
 # Retain a grid network only: isolated road stripes do not have crossings.
 def intersection(h,v):
  x=(v['slope']*h['intercept']+v['intercept'])/(1-v['slope']*h['slope']);y=h['slope']*x+h['intercept'];tol=12
  return (x,y) if h['lo']-tol<x<h['hi']+tol and v['lo']-tol<y<v['hi']+tol else None
 for _ in range(3):
  degree=[0]*len(tracks)
  for i,a in enumerate(tracks):
   for j,b in enumerate(tracks):
    if a['direction']=='h' and b['direction']=='v' and intersection(a,b) is not None:degree[i]+=1;degree[j]+=1
  keep=[a for a,n in zip(tracks,degree) if n>=2]
  if len(keep)==len(tracks):break
  tracks=keep
 # Do not extrapolate plant highlights far beyond the supported crossing grid.
 for t in tracks:
  crossing=[]
  for other in tracks:
   if other['direction']==t['direction']:continue
   p=intersection(t,other) if t['direction']=='h' else intersection(other,t)
   if p is not None:crossing.append(p[0] if t['direction']=='h' else p[1])
  if crossing and t['direction']=='v':
   t['lo']=max(t['lo'],min(crossing)-8);t['hi']=min(t['hi'],max(crossing)+8)
 return tracks,intersection,hh,vv

def process(source,out,beam_close_radius=4,beam_dilate_radius=1,beam_min_alignment=0.35,
            beam_extend_up=0.3,beam_extend_down=0.3,beam_extend_left=0.3,beam_extend_right=0.3):
 extensions=dict(up=beam_extend_up,down=beam_extend_down,left=beam_extend_left,right=beam_extend_right)
 if any(not np.isfinite(value) or value<0 for value in extensions.values()):
  raise ValueError('四向扩展距离必须为非负有限数值')
 started=time.time();out.mkdir(parents=True,exist_ok=False)
 say('1/5 读取网格及颜色')
 input_info={}
 model,v,f,c,oi,fi=read_mesh(source,input_info)
 if input_info:
  vertex_mapping=input_info.pop('source_vertex_index')
  np.save(out/'obj_source_vertex_index.npy',np.asarray(vertex_mapping,np.int32))
  input_info['asset_sha256']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                             for p in input_info['material_files']+input_info['texture_files']}
  manifest=source.with_name('blender_export.json')
  if manifest.is_file():input_info['blender_export']=json.loads(manifest.read_text(encoding='utf-8'))
  (out/'input_metadata.json').write_text(json.dumps(input_info,ensure_ascii=False,indent=2),encoding='utf-8')
 plane_support,plane_residual,plane_alignment,plane_info=slope_plane(v,f,c)
 center=np.median(v,axis=0);sample=v[::max(1,len(v)//60000)]-center
 _,_,axes=np.linalg.svd(sample,full_matrices=False);basis=axes[:2].T
 if basis[2,1]<0:basis[:,1]*=-1
 if basis[np.argmax(abs(basis[:,0])),0]<0:basis[:,0]*=-1
 uv=(v-center)@basis;step=float(np.ptp(uv,axis=0).max()/1800)
 if step<=0:raise ValueError('模型尺寸为零')
 say('2/5 自动估计坡面方向与梁方向')
 im,domain,origin,xy=render(v,f,c,uv,step);score,binary=concrete(im,domain)
 binary=plane_binary(binary,xy,f,plane_support)
 lines=cv2.HoughLinesP(binary*255,1,np.pi/360,threshold=35,minLineLength=40,maxLineGap=10)
 rotation=0.
 if lines is not None:
  lines=lines[:,0];delta=lines[:,2:]-lines[:,:2];length=np.linalg.norm(delta,axis=1);angle=np.arctan2(delta[:,1],delta[:,0]);fold=(angle+np.pi/4)%(np.pi/2)-np.pi/4
  hist,edges=np.histogram(fold,bins=90,range=(-np.pi/4,np.pi/4),weights=length**1.5);winner=np.argmax(hist);chosen=(fold>=edges[winner])&(fold<=edges[winner+1]);rotation=float(np.average(fold[chosen],weights=length[chosen]**1.5))
  R=np.array([[np.cos(rotation),-np.sin(rotation)],[np.sin(rotation),np.cos(rotation)]]);basis=basis@R;uv=(v-center)@basis
  im,domain,origin,xy=render(v,f,c,uv,step);score,binary=concrete(im,domain)
  binary=plane_binary(binary,xy,f,plane_support)
 tracks,intersect,hh,vv=line_tracks(binary)
 hs=[t for t in tracks if t['direction']=='h'];vs=[t for t in tracks if t['direction']=='v']
 grid_ok=len(hs)>=3 and len(vs)>=3
 say('检测到横向轨迹 %d，纵向轨迹 %d'%(len(hs),len(vs)))
 H,W=domain.shape;barriers=np.zeros_like(domain);edge_ids=np.zeros((H,W),np.int32);edges=[]
 distance=cv2.distanceTransform(binary,cv2.DIST_L2,3);radii=[]
 for t in tracks:
  a=np.linspace(t['lo'],t['hi'],max(2,int(t['hi']-t['lo'])));b=t['slope']*a+t['intercept'];xx,yy=(a,b) if t['direction']=='h' else (b,a)
  xx=np.clip(np.round(xx).astype(int),0,W-1);yy=np.clip(np.round(yy).astype(int),0,H-1);rr=distance[yy,xx];radii.extend(rr[rr>0].tolist())
 width=max(3,int(min(H,W)*.007)) if not radii else int(np.clip(np.percentile(radii,75),3,min(H,W)*.03))
 if grid_ok:
  for t in tracks:
   cross=[]
   for other in tracks:
    if other['direction']==t['direction']:continue
    p=intersect(t,other) if t['direction']=='h' else intersect(other,t)
    if p is not None:cross.append(p[0] if t['direction']=='h' else p[1])
   cuts=sorted([t['lo']]+cross+[t['hi']]);cuts=np.array(cuts);cuts=cuts[np.r_[True,np.diff(cuts)>3]]
   minimum_span=max(5,width*2,float(np.median(np.diff(sorted(cross))))*.12 if len(cross)>1 else 5)
   for a,b in zip(cuts[:-1],cuts[1:]):
    if b-a<minimum_span:continue
    p=np.array([[a,t['slope']*a+t['intercept']],[b,t['slope']*b+t['intercept']]])
    if t['direction']=='v':p=p[:,::-1]
    edges.append(p);cv2.line(edge_ids,tuple(np.round(p[0]).astype(int)),tuple(np.round(p[1]).astype(int)),len(edges),width*2)
    cv2.line(barriers,tuple(np.round(p[0]).astype(int)),tuple(np.round(p[1]).astype(int)),1,max(3,width))
 say('3/5 划分梁段和封闭框格')
 fc=c[f[:,:3]].mean(1)/255;q=uv[f[:,:3]].mean(1);px=np.clip(np.round((q-origin)/step).astype(int),[0,0],[W-1,H-1]);mapped=edge_ids[px[:,1],px[:,0]]
 contrast=fc.max(1)-fc.min(1);beam=(mapped>0)&(fc.mean(1)>.42)&(contrast<.27)&plane_support
 classes=np.full(len(f),3 if grid_ok else 0,np.uint8);ids=np.zeros(len(f),np.int32);records=[]
 def assign(mask,cls,name):
  mask=mask&(ids==0)
  if mask.sum()<1:return
  iid=len(records)+1;ids[mask]=iid;classes[mask]=cls;records.append(dict(instance_id=iid,class_id=cls,name=name,face_count=int(mask.sum()),needs_review=True))
 if grid_ok:
  # A bright elongated strip below the inclined grid is a drainage proposal.
  # Detect independently so it cannot close cells or become a beam row.
  _,raw=concrete(im,domain)
  foot=min(t['intercept']+t['slope']*W/2 for t in hs)
  excluded=np.zeros_like(raw)
  candidate=(~plane_support)&(fc.mean(1)>.42)&(contrast<.27)
  for face in f[candidate]:
   cv2.fillConvexPoly(excluded,xy[face[:3]],1)
   if face[2]!=face[3]:cv2.fillConvexPoly(excluded,xy[face[[0,2,3]]],1)
  strip=raw*excluded;strip[int(max(0,foot-width*2)):]=0
  rows=sorted(t['intercept']+t['slope']*W/2 for t in hs)
  spacing=float(np.median(np.diff(rows)))
  strip[:int(max(0,foot-spacing*.75))]=0
  strip=cv2.morphologyEx(strip,cv2.MORPH_CLOSE,np.ones((3,max(3,int(W*.015))),np.uint8))
  components,count=label(strip);ditch=np.zeros_like(raw)
  for k in range(1,count+1):
   yy,xx=np.nonzero(components==k)
   if len(xx) and np.ptp(xx)>W*.20 and np.ptp(xx)>np.ptp(yy)*8:
    ditch[components==k]=1
  ditch=cv2.dilate(ditch,np.ones((5,5),np.uint8))
  assign((ditch[px[:,1],px[:,0]]>0)&(~plane_support),5,'drainage_channel')
 for k in range(1,len(edges)+1):
  mask=beam&(mapped==k)
  if mask.sum()>=5:assign(mask,1,'beam_%03d'%k)
 cells,n=label(barriers==0);border=np.unique(np.r_[cells[0],cells[-1],cells[:,0],cells[:,-1]]);sizes=np.bincount(cells.ravel());cellcount=0
 if grid_ok:
  for k in range(1,n+1):
   if k in border or sizes[k]<width**2*8 or sizes[k]>domain.size*.12:continue
   region=cells==k
   if np.mean(domain[region])<.7:continue
   hit=cells[px[:,1],px[:,0]]==k
   if hit.sum()<10:continue
   cellcount+=1;assign(hit,2,'cell_%03d'%cellcount)
  miny=min(min(p[:,1]) for p in edges)
  assign(px[:,1]<miny-width*2,4,'lower_region_review')
 assign(ids==0,3 if grid_ok else 0,'other_surface' if grid_ok else 'unrecognized_surface')
 # Failure is explicit; a model with no reliable grid is not a success claim.
 quality='review_required' if grid_ok and cellcount>=4 else 'grid_detection_insufficient'
 np.savez_compressed(out/'raw_face_labels.npz',vertices=v,faces=f,face_instance_id=ids,face_class_id=classes,source_object_index=oi,source_face_index=fi)
 classes,ids,raw_beam,refined_beam,refinement=refine(v,f,classes,ids,uv,xy,px,edge_ids,
     plane_residual,plane_alignment,plane_info['distance_tolerance'],step,
     beam_close_radius,beam_dilate_radius,beam_min_alignment)
 Image.fromarray(np.flipud(raw_beam*255)).save(out/'beam_projection_raw.png')
 Image.fromarray(np.flipud(refined_beam*255)).save(out/'beam_projection_refined.png')
 for record in records:record['face_count']=int((ids==record['instance_id']).sum())
 records=[record for record in records if record['face_count']>0]
 cellcount=sum(record['class_id']==2 for record in records)
 say('4/5 导出同类同色模型与标签')
 export=rh.File3dm();export.Settings.ModelUnitSystem=model.Settings.ModelUnitSystem
 for r in records:
  ix=np.flatnonzero(ids==r['instance_id']);used,remap=np.unique(f[ix],return_inverse=True);ff=remap.reshape(-1,4);g=rh.Mesh()
  for p in v[used]:g.Vertices.Add(*p)
  for a,b,cc,dd in ff:
   if cc==dd:g.Faces.AddFace(int(a),int(b),int(cc))
   else:g.Faces.AddFace(int(a),int(b),int(cc),int(dd))
  rgb=tuple(int(x) for x in COLORS[r['class_id']]);color=rgb+(255,)
  for _ in used:g.VertexColors.Add(*rgb)
  g.Normals.ComputeNormals();layer=rh.Layer();layer.Name='%03d_%s'%(r['instance_id'],r['name']);layer.Color=color;li=export.Layers.Add(layer)
  attr=rh.ObjectAttributes();attr.Name=layer.Name;attr.LayerIndex=li;attr.ObjectColor=color;attr.ColorSource=rh.ObjectColorSource.ColorFromObject
  for key in ['class_id','instance_id']:attr.SetUserString(key,str(r[key]))
  export.Objects.AddMesh(g,attr)
 assert export.Write(str(out/'auto_segmented.3dm'),8)
 np.savez_compressed(out/'face_labels.npz',vertices=v,faces=f,face_instance_id=ids,face_class_id=classes,source_object_index=oi,source_face_index=fi)
 (out/'instances.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'classes.json').write_text(json.dumps({str(k):dict(name=NAMES[k],rgb=COLORS[k].tolist()) for k in NAMES},ensure_ascii=False,indent=2),encoding='utf-8')
 obj_validation=export_labels(out,v,f,classes,ids,COLORS)
 range_report=export_ranges(out,v,f,classes,xy,px,domain.shape,plane_residual,
     plane_info['distance_tolerance'],step,basis,center,COLORS,im,**extensions)
 # Project labels on identical geometry; pure mask has exact class RGB values.
 mask=np.zeros_like(im);valid=np.zeros_like(domain)
 for i,face in enumerate(f):
  rgb=tuple(int(x) for x in COLORS[classes[i]]);cv2.fillConvexPoly(mask,xy[face[:3]],rgb);cv2.fillConvexPoly(valid,xy[face[:3]],1)
  if face[2]!=face[3]:cv2.fillConvexPoly(mask,xy[face[[0,2,3]]],rgb)
 overlay=(im*.40+mask*.60).astype(np.uint8);overlay[domain==0]=255
 Image.fromarray(np.flipud(im)).save(out/'source_projection.png');Image.fromarray(np.flipud(mask)).save(out/'class_color_mask.png');Image.fromarray(np.flipud(overlay)).save(out/'overlay.png')
 dbg=im.copy()
 for p in edges:cv2.line(dbg,tuple(np.round(p[0]).astype(int)),tuple(np.round(p[1]).astype(int)),(255,30,30),2)
 Image.fromarray(np.flipud(dbg)).save(out/'detected_network.png')
 say('5/5 校验几何与分区')
 check=rh.File3dm.Read(str(out/'auto_segmented.3dm'));maxerr=0;facecount=0
 for obj in check.Objects:
  iid=int(obj.Attributes.GetUserString('instance_id'));vv=np.array([[p.X,p.Y,p.Z] for p in obj.Geometry.Vertices]);ff=np.array(list(obj.Geometry.Faces));orig=f[ids==iid]
  assert len(ff)==len(orig);maxerr=max(maxerr,float(np.abs(vv[ff]-v[orig]).max()));facecount+=len(ff)
 # Rhino meshes store float32 vertices; OBJ input may contain float64 positions.
 tolerance=0.0 if source.suffix.lower()=='.3dm' else max(1.0,float(np.abs(v).max()))*np.finfo(np.float32).eps
 assert facecount==len(f) and maxerr<=tolerance and np.all(ids>0)
 report=dict(status=quality,method='automatic_RANSAC_plane_PCA_Hough_no_SAM',slope_plane=plane_info,drainage_faces=int((classes==5).sum()),beam_plane_violations=int(((classes==1)&~plane_support).sum()),source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),faces=len(f),instances=len(records),beam_instances=sum(r['class_id']==1 for r in records),frame_cells=cellcount,horizontal_tracks=len(hs),vertical_tracks=len(vs),unassigned_faces=0,unknown_class_faces=int((classes==0).sum()),coordinate_error=maxerr,projection_origin=center.tolist(),projection_basis=basis.tolist(),raster_step_model_units=step,units=str(model.Settings.ModelUnitSystem),elapsed_seconds=round(time.time()-started,2),accuracy_metrics=None,warnings=['自动候选分割，未经过现场真值验证。','排水沟依据坡脚长条形状和偏离主坡面推定，需复核。','倾斜/弯曲/遮挡梁可能漏检；请查看detected_network.png和overlay.png。'])
 report.update(obj_validation=obj_validation,coordinate_tolerance_3dm=tolerance,
               beam_search_range=range_report,
               beam_refinement=refinement,
               beam_strict_seed_plane_exceptions=int(((classes==1)&~plane_support).sum()),
               beam_plane_violations=int(((classes==1)&((plane_residual>plane_info['distance_tolerance'])|(plane_alignment<min(0.85,beam_min_alignment)))).sum()),
               input_format=source.suffix.lower(),coordinate_policy='No axis, origin or scale change; OBJ values have no inherent units',
               blender_output='beam_mask_scene.obj',class_color_output='segmented_scene.obj')
 if source.suffix.lower()=='.obj':report['units']='OBJ numeric units; use OBJ roundtrip, 3dm unit label is nominal meters'
 if refinement['added_beam_faces']:
  report['warnings'].append('梁连续性修补已开启：新增面使用较宽松法向阈值并限制在梁走廊/坡面范围内；连续不等于真实梁边界准确，请复核新增覆盖。')
 if range_report['added_faces']:
  report['warnings'].append('已另存四向扩展搜索范围；扩展区可包含非梁表面，不是真实梁标签，不保证全部裂缝覆盖。')
 (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');say(json.dumps(report,ensure_ascii=False))
 return report

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
 ap.add_argument('--beam-close-radius',type=int,default=4,help='Slope projection closing radius in pixels (0..32)')
 ap.add_argument('--beam-dilate-radius',type=int,default=1,help='Slope projection dilation radius in pixels (0..16)')
 ap.add_argument('--beam-min-alignment',type=float,default=0.35,help='Normal alignment required for added faces')
 for direction in ('up','down','left','right'):
  ap.add_argument('--beam-extend-'+direction,type=float,default=0.3,help='Search-region margin in model units along slope-preview '+direction)
 args=ap.parse_args()
 try:process(args.input.resolve(),args.output.resolve(),args.beam_close_radius,args.beam_dilate_radius,args.beam_min_alignment,
             args.beam_extend_up,args.beam_extend_down,args.beam_extend_left,args.beam_extend_right)
 except Exception as e:say('ERROR: '+str(e));sys.exit(1)
