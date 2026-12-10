from pathlib import Path
import importlib.util
import os
import sys
import torch

from project_paths import CUDA_BIN
if os.name=="nt":
    os.add_dll_directory(str(Path(torch.__file__).parent/"lib"))
    cuda_home=os.environ.get("CUDA_HOME")
    if cuda_home and (Path(cuda_home)/"bin").is_dir():os.add_dll_directory(str(Path(cuda_home)/"bin"))
def load_pyd(name,path=None):
    if path is None:
        matches=sorted(CUDA_BIN.glob(name+'*.pyd' if os.name=='nt' else name+'*.so'))
        if not matches:raise FileNotFoundError(f'Build the original CUDA extensions and set PCSOT_CUDA_BIN. Expected {name} in {CUDA_BIN}')
        path=matches[0]
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
pointnet=load_pyd("_ext")

def enable_open3dsot(env_setup):
    import pointnet2.utils.pointnet2_utils as p2u
    def fps(xyz,n):return pointnet.furthest_point_sampling(xyz,n)
    def gather(features,idx):return pointnet.gather_points(features,idx.int().contiguous())
    def group(features,idx):return pointnet.group_points(features,idx.int().contiguous())
    def ball(radius,nsample,xyz,new):return pointnet.ball_query(new,xyz,radius,nsample)
    def three(u,k):
        d,i=pointnet.three_nn(u,k);return d.sqrt(),i
    def interpolate(features,idx,weight):return pointnet.three_interpolate(features,idx.int().contiguous(),weight)
    for module in [env_setup,p2u]:
        module.furthest_point_sample=fps;module.gather_operation=gather;module.grouping_operation=group;module.ball_query=ball;module.three_nn=three;module.three_interpolate=interpolate
    return pointnet

def enable_pointnet_ops():
    ext=sys.modules.get("pointnet2_ops._ext")
    if ext is not None:
        for name in ["furthest_point_sampling","gather_points","group_points","three_nn","three_interpolate","ball_query"]:setattr(ext,name,getattr(pointnet,name))
    p2u=sys.modules.get("pointnet2_ops.pointnet2_utils")
    if p2u is not None:
        def fps(xyz,n):return pointnet.furthest_point_sampling(xyz,n)
        def gather(features,idx):return pointnet.gather_points(features,idx.int().contiguous())
        def group(features,idx):return pointnet.group_points(features,idx.int().contiguous())
        def ball(radius,nsample,xyz,new):return pointnet.ball_query(new,xyz,radius,nsample)
        def three(u,k):
            d,i=pointnet.three_nn(u,k);return d.sqrt(),i
        def interpolate(features,idx,weight):return pointnet.three_interpolate(features,idx.int().contiguous(),weight)
        p2u.furthest_point_sample=fps;p2u.gather_operation=gather;p2u.grouping_operation=group;p2u.ball_query=ball;p2u.three_nn=three;p2u.three_interpolate=interpolate
    p3d=sys.modules.get("pytorch3d.ops")
    if p3d is not None:
        def sample(points,K,**kw):
            idx=pointnet.furthest_point_sampling(points,K).long();B,N,C=points.shape;sampled=points.gather(1,idx.view(B,K,1).expand(-1,-1,C));return sampled,idx
        p3d.sample_farthest_points=sample
    return pointnet

def enable_stnet_voxel():
    backend=load_pyd("_backend4")
    import modules.voxel_utils.voxelization as vox
    def favg(features,indices,X,Y,Z):
        out,ind,cnt=backend.favg_voxelize_forward(features,indices,X,Y,Z)
        return out.reshape(features.shape[0],features.shape[1],X,Y,Z)
    vox.favg_voxelize=favg
    return backend
