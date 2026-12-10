from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath

from project_paths import DATA_DIR as BASE, RESULTS_DIR as RESULTS, OUTPUT_DIR, KITTI_ROOT as KITTI, NUSCENES_ROOT as NUSC, NUSCENES_METADATA
OUT=OUTPUT_DIR/'figures';OUT.mkdir(parents=True,exist_ok=True)
METHODS=['bat','m2track','stnet','cxtrack','trackany']
LABELS={'bat':'BAT','m2track':'M2-Track','stnet':'STNet','cxtrack':'CXTrack','trackany':'TrackAny3D'}
COLORS={'bat':'#1f77b4','m2track':'#d62728','stnet':'#9467bd','cxtrack':'#ff7f0e','trackany':'#17becf'}

def result_path(method,dataset,key):
    suffix='_original_cuda'
    if method=='trackany':
        return RESULTS/f'trackany_{"kitti" if dataset=="KITTI" else "nuscenes"}_all{suffix}'/f'Car_{key}.npz'
    return RESULTS/f'{method}_{"kitti" if dataset=="KITTI" else "nuscenes"}_Car{suffix}'/f'{key}.npz'

def read_calib(path):
    data={}
    for line in path.read_text().splitlines():
        v=line.split()
        try:data[v[0]]=np.array([float(x) for x in v[1:]]).reshape(3,4)
        except ValueError:pass
    return data

def camera_to_velo(box,transform):
    c,size,yaw=box;c=np.asarray(c,float)
    # pack_cam stores [x,z,y_bottom]; the original loader already applies the KITTI height convention.
    cam=np.array([c[0],c[2],c[1],1.])
    velo=np.linalg.inv(transform)@cam
    return velo[:3],np.asarray(size,float),float(yaw-np.pi/2)

def quat(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def rz(yaw):
    return np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])

def corners(center,size,yaw):
    co,si=np.cos(yaw),np.sin(yaw);length,width=float(size[1]),float(size[0])
    p=np.array([[length/2,-width/2],[length/2,width/2],[-length/2,width/2],[-length/2,-width/2]])
    return p@np.array([[co,-si],[si,co]]).T+np.asarray(center)[:2]

def angle_difference(a,b):
    return np.arctan2(np.sin(a-b),np.cos(a-b))

def draw_panel(ax,points,gt,predictions,span):
    gt_center=np.asarray(gt[0][:2]);xy=points[:2]-gt_center[:,None]
    mask=(xy[0]>-span)&(xy[0]<span)&(xy[1]>-.8*span)&(xy[1]<.8*span)
    xy=xy[:,mask]
    if xy.shape[1]>5000:
        xy=xy[:,np.random.RandomState(0).choice(xy.shape[1],5000,replace=False)]
    ax.scatter(xy[0],xy[1],s=.7,c='#BFC5CC',linewidths=0,alpha=.72)
    gp=corners([0,0],gt[1],gt[2]);inside=MplPath(gp).contains_points(xy.T)
    ax.scatter(xy[0,inside],xy[1,inside],s=2.0,c='#333333',linewidths=0)
    if int(inside.sum())==0:
        ax.text(.03,.04,'No in-box target points; wide view',transform=ax.transAxes,fontsize=6.2,color='#8B0000',bbox={'fc':'white','ec':'none','alpha':.85,'pad':.7})
    ax.add_patch(Polygon(gp,fill=False,ec='#00a000',lw=1.7))
    for method,box in predictions.items():
        center,size,yaw=box;center=np.asarray(center[:2])-gt_center
        ax.add_patch(Polygon(corners(center,size,yaw),fill=False,ec=COLORS[method],lw=1.1,ls='--'))
    ax.set_xlim(-span,span);ax.set_ylim(-.8*span,.8*span);ax.set_aspect('equal')
    ax.set_xticks([]);ax.set_yticks([]);ax.set_facecolor('#F1F3F6')
    for sp in ax.spines.values():sp.set_linewidth(.5)
    return int(xy.shape[1]),int(inside.sum())

def main():
    cases=json.loads((BASE/'analysis/selected_cases.json').read_text(encoding='utf-8'))
    assert len(cases)==4 and all(len(c['frames'])==6 for c in cases)
    calib_cache={}
    js=lambda name:json.loads((NUSCENES_METADATA/f'{name}.json').read_text(encoding='utf-8'))
    sd_all=js('sample_data');csmap={r['token']:r for r in js('calibrated_sensor')};epmap={r['token']:r for r in js('ego_pose')}
    fig,axes=plt.subplots(4,6,figsize=(18,12))
    validation=[];max_gt_center_error=0.;max_gt_yaw_error=0.
    for row,case in enumerate(cases):
        ds=case['dataset'];key=case['tracklet_key'];methods=METHODS if ds=='KITTI' else ['bat','m2track','trackany']
        loaded={}
        for method in methods:
            path=result_path(method,ds,key)
            assert path.is_file(),path
            assert case['backends'][method]=='original_cuda'
            loaded[method]=np.load(path,allow_pickle=True)
        base=loaded['bat'];n=len(base['iou'])
        for col,fi in enumerate(case['frames']):
            ax=axes[row,col];gt=base['gt'][fi];gt_draw=gt;predictions={};span=max(4.,float(max(gt[1]))*1.4)
            if ds=='KITTI':
                scene=key.split('_')[0]
                if scene not in calib_cache:
                    calib_cache[scene]=read_calib(KITTI/'data_tracking_calib/training/calib'/f'{scene}.txt')
                transform=np.vstack([calib_cache[scene]['Tr_velo_cam'],[0,0,0,1]])
                fid=int(base['frame_id'][fi])
                points=np.fromfile(KITTI/'data_tracking_velodyne/training/velodyne'/scene/f'{fid:06d}.bin',dtype=np.float32).reshape(-1,4)[:,:3].T
            else:
                timestamp=int(base['frame_id'][fi])
                sd=next(v for v in sd_all if 'LIDAR_TOP' in v['filename'] and int(v['timestamp'])==timestamp)
                cs,ep=csmap[sd['calibrated_sensor_token']],epmap[sd['ego_pose_token']]
                points=np.fromfile(NUSC/sd['filename'],dtype=np.float32).reshape(-1,5)[:,:3].T
                rotation=quat(cs['rotation']).T@quat(ep['rotation']).T
            for method in methods:
                z=loaded[method];box=z['pred'][fi]
                if ds=='KITTI':
                    converted_gt=camera_to_velo(z['gt'][fi],transform) if method in ['cxtrack','trackany'] else z['gt'][fi]
                    max_gt_center_error=max(max_gt_center_error,float(np.linalg.norm(converted_gt[0]-gt[0])))
                    max_gt_yaw_error=max(max_gt_yaw_error,float(abs(angle_difference(converted_gt[2],gt[2]))))
                    if method in ['cxtrack','trackany']:box=camera_to_velo(box,transform)
                else:
                    def global_to_sensor(b):
                        center,size,yaw=b
                        center=rotation@(np.asarray(center)-np.asarray(ep['translation'])-np.asarray(cs['translation']))
                        rot=rotation@rz(yaw)
                        return center,size,float(np.arctan2(rot[1,0],rot[0,0]))
                    converted_gt=global_to_sensor(z['gt'][fi]);gt_draw=converted_gt
                    reference_gt=global_to_sensor(gt)
                    center_error=float(np.linalg.norm(converted_gt[0]-reference_gt[0]));yaw_error=float(abs(angle_difference(converted_gt[2],reference_gt[2])))
                    max_gt_center_error=max(max_gt_center_error,center_error)
                    max_gt_yaw_error=max(max_gt_yaw_error,yaw_error)
                    box=global_to_sensor(box)
                predictions[method]=box
                span=max(span,min(15.,float(np.max(np.abs(box[0][:2]-gt_draw[0][:2])))+float(max(box[1][:2]))/2+.4))
            # If the target has no nearby observations, widen only the view to the nearest real points.
            # No target or background points are synthesized.
            assert points.shape[1]>0,(case['title'],fi)
            delta=np.abs(points[:2]-np.asarray(gt_draw[0][:2])[:,None])
            nearest=float(np.min(np.linalg.norm(delta,axis=0)))
            required=float(np.min(np.maximum(delta[0],delta[1]/.8)))+1.0
            span=max(span,required)
            gt_polygon=corners(gt_draw[0],gt_draw[1],gt_draw[2])
            target_points=int(MplPath(gt_polygon).contains_points(points[:2].T).sum())
            if target_points==0:
                # Preserve a genuine empty target observation while showing the surrounding raw scan.
                scene_span=max(float(np.quantile(np.abs(points[0]),.995)),float(np.quantile(np.abs(points[1])/.8,.995)),abs(float(gt_draw[0][0])),abs(float(gt_draw[0][1]))/.8)+1.
                span=max(span,scene_span)
            visible,target_points=draw_panel(ax,points,gt_draw,predictions,span)
            assert visible>0,(case['title'],fi,nearest)
            if row==0:ax.set_title(f'frame {fi}',fontsize=10)
            if col==0:ax.set_ylabel(case['title'].replace(' KITTI','\nKITTI').replace(' nuScenes','\nnuScenes'),fontsize=9)
            if row==3:ax.set_xlabel('Target-centered LiDAR BEV',fontsize=8)
            validation.append({'case':case['title'],'tracklet_key':key,'frame_index':fi,'raw_visible_points':visible,'target_point_count':target_points,'window_half_span_m':span,'raw_total_points':int(points.shape[1]),'methods':methods,'backend':'original_cuda'})
    handles=[plt.Line2D([],[],c='#00a000',lw=1.8,label='Ground truth')]+[plt.Line2D([],[],c=COLORS[m],ls='--',label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles,loc='upper center',ncol=6,fontsize=9)
    fig.tight_layout(rect=[0,0,1,.97]);fig.savefig(OUT/'fig13_covariate_cases.png',dpi=300);plt.close(fig)
    report={'figure':'Figure 17 / fig13_covariate_cases.png','case_count':4,'frames_per_case':6,'raw_point_cloud_panels':len(validation),'all_panels_have_raw_points':all(v['raw_visible_points']>0 for v in validation),'all_backends_original_cuda':True,'kitti_rows_have_five_methods':True,'nuscenes_row_has_three_methods':True,'gt_conversion_max_center_error_m':max_gt_center_error,'gt_conversion_max_yaw_error_rad':max_gt_yaw_error,'panels':validation}
    (OUT/'pointcloud_figure_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='panels'},indent=2))

if __name__=='__main__':main()
