from pathlib import Path
import json
import numpy as np
import pandas as pd
from pyquaternion import Quaternion

from project_paths import DATA_DIR, KITTI_ROOT as KITTI, NUSCENES_METADATA as NUSC
OUT = DATA_DIR
OUT.mkdir(parents=True, exist_ok=True)
cols=["frame","track_id","type","truncated","occluded","alpha","bbox_left","bbox_top","bbox_right","bbox_bottom","height","width","length","x","y","z","rotation_y"]
def count_inside(points,center,size,rotation):
 local=(points-center)@rotation.rotation_matrix
 size=np.asarray(size,float)
 return int(np.all(np.abs(local)<=size[None,:]/2+1e-6,axis=1).sum())
def kitti_counts(row):
 calib={}
 for line in (KITTI/"data_tracking_calib/training/calib"/f"{row.scene}.txt").read_text().splitlines():
  v=line.split()
  try:calib[v[0]]=np.array([float(x) for x in v[1:]]).reshape(3,4)
  except ValueError:pass
 T=np.vstack([calib["Tr_velo_cam"],[0,0,0,1]]);inv=np.linalg.inv(T)
 df=pd.read_csv(KITTI/"data_tracking_label_2/training/label_02"/f"{row.scene}.txt",sep=" ",names=cols);df=df[(df.track_id==row.track_id)&(df.type==row.category)&(df.frame>=row.start_frame)].sort_values("frame").iloc[:row.length]
 counts=[]
 for _,a in df.iterrows():
  c=(inv@np.array([a.x,a.y-a.height/2,a.z,1.]))[:3];q=Quaternion(axis=[0,0,-1],radians=a.rotation_y)*Quaternion(axis=[0,0,-1],degrees=90)
  p=np.fromfile(KITTI/"data_tracking_velodyne/training/velodyne"/row.scene/f"{int(a.frame):06d}.bin",dtype=np.float32).reshape(-1,4)[:,:3]
  counts.append(count_inside(p,c,[a.width,a.length,a.height],q))
 return counts
js=lambda n:json.loads((NUSC/f"{n}.json").read_text());amap={a['token']:a for a in js('sample_annotation')};smap={s['token']:s for s in js('sample_data')};csmap={c['token']:c for c in js('calibrated_sensor')};epmap={e['token']:e for e in js('ego_pose')}
instmap={i['token']:i for i in js('instance')}
def nusc_counts(row):
 inst=instmap[row.instance_token];anns=[];t=inst['first_annotation_token']
 while t:anns.append(amap[t]);t=amap[t]['next']
 counts=[]
 for a in anns:
  sd=next(s for s in smap.values() if s['sample_token']==a['sample_token'] and 'LIDAR_TOP' in s['filename'])
  p=np.fromfile(NUSC/sd['filename'],dtype=np.float32).reshape(-1,5)[:,:3].T
  cs=csmap[sd['calibrated_sensor_token']];p=Quaternion(cs['rotation']).rotation_matrix@p+np.array(cs['translation'])[:,None];ep=epmap[sd['ego_pose_token']];p=(Quaternion(ep['rotation']).rotation_matrix@p+np.array(ep['translation'])[:,None]).T
  counts.append(count_inside(p,np.array(a['translation']),a['size'],Quaternion(a['rotation'])))
 return counts
records=[]
for i,row in manifest.iterrows():
 counts=kitti_counts(row) if row.dataset=='KITTI' else nusc_counts(row)
 records.append({'tracklet_key':row.tracklet_key,'mean_inbox_points':float(np.mean(counts)),'median_inbox_points':float(np.median(counts)),'min_inbox_points':int(np.min(counts)),'max_inbox_points':int(np.max(counts)),'frames_counted':len(counts)})
 if (i+1)%10==0:print(i+1,'of',len(manifest),flush=True)
dens=pd.DataFrame(records);merged=manifest.merge(dens,on='tracklet_key',how='left');merged.to_csv(OUT/"manifest_enriched.csv",index=False,encoding='utf-8-sig')
print(merged.groupby(['dataset','category'])[['mean_inbox_points','min_inbox_points']].mean().to_string())
