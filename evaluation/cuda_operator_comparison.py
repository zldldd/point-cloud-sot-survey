from pathlib import Path
import ast
import csv
import importlib.util
import json
import os
import re
import shutil
import subprocess
import time
import numpy as np
import torch
from torch.utils import cpp_extension

from project_paths import ROOT as PROJECT, OUTPUT_DIR, CUDA_BIN
OUT=OUTPUT_DIR/"cuda_comparison";OUT.mkdir(parents=True,exist_ok=True)
CUDA_BIN.mkdir(parents=True,exist_ok=True)
if os.name=="nt":
    os.add_dll_directory(str(Path(torch.__file__).parent/"lib"))
    cuda_home=os.environ.get("CUDA_HOME")
    if cuda_home and (Path(cuda_home)/"bin").is_dir():os.add_dll_directory(str(Path(cuda_home)/"bin"))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST","8.0+PTX")
if os.environ.get("PCSOT_ALLOW_DRIVER_JIT")=="1":cpp_extension._check_cuda_version=lambda *a,**k:None

def load_ext(name,sources,build,include=None):
    build.mkdir(parents=True,exist_ok=True)
    return cpp_extension.load(name=name,sources=[str(s) for s in sources],extra_cflags=["/O2"] if os.name=="nt" else ["-O3"],extra_cuda_cflags=["-O2"],extra_include_paths=[str(include)] if include else [],build_directory=str(build),verbose=False)
stsrc=PROJECT/"external/STNet-main/modules/voxel_utils/functional/src"
backend_build=PROJECT/"external/cuda_build/backend4"
stnet=load_ext("_backend4",[stsrc/"bindings.cpp",stsrc/"voxelization/vox.cpp",stsrc/"voxelization/vox.cu",stsrc/"voxelize_float/voxf.cpp",stsrc/"voxelize_float/voxf.cu"],backend_build)
pnroot=PROJECT/"external/Pointnet2_PyTorch/pointnet2_ops_lib/pointnet2_ops/_ext-src";pnsrc=pnroot/"src";pnbuild=PROJECT/"external/cuda_build/pointnet"
pointnet=load_ext("_ext",sorted(pnsrc.glob("*.cpp"))+sorted(pnsrc.glob("*.cu")),pnbuild,pnroot/"include")
spec=importlib.util.spec_from_file_location("env_cpu",PROJECT/"qualitative/env_setup.py");env=importlib.util.module_from_spec(spec);spec.loader.exec_module(env)
tree=ast.parse((PROJECT/"qualitative/run_stnet.py").read_text(encoding="utf-8"));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="favg_voxelize");ns={"torch":torch};exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),"favg","exec"),ns);pure_voxel=ns["favg_voxelize"]

def nvcc_version():
    try:
        output=subprocess.run(["nvcc","--version"],capture_output=True,text=True,check=True).stdout
        match=re.search(r"release ([0-9.]+)",output)
        return match.group(1) if match else "unknown"
    except (OSError,subprocess.CalledProcessError):
        return "unknown"

def corrected_ball(new_xyz,xyz,radius,nsample):
    B,M,N=new_xyz.shape[0],new_xyz.shape[1],xyz.shape[1];out=torch.zeros(B,M,nsample,dtype=torch.int32,device=xyz.device)
    d2=torch.cdist(new_xyz,xyz).square()
    for b in range(B):
        for m in range(M):
            ids=torch.nonzero(d2[b,m]<(radius*radius),as_tuple=False).flatten()
            if len(ids):
                out[b,m,:]=ids[0]
                take=min(len(ids),nsample);out[b,m,:take]=ids[:take]
    return out

def record(rows,name,a,b,exact=True):
    aa=a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a);bb=b.detach().cpu().numpy() if torch.is_tensor(b) else np.asarray(b)
    err=float(np.max(np.abs(aa.astype(float)-bb.astype(float)))) if aa.size else 0
    equal=bool(np.array_equal(aa,bb) if exact else np.allclose(aa,bb,rtol=2e-5,atol=2e-5))
    agreement=float(np.mean(aa==bb)) if aa.shape==bb.shape else 0
    rows.append({"operator":name,"equivalent":equal,"max_absolute_error":err,"elementwise_agreement":agreement,"shape":list(aa.shape)})

def timing(fn,repeat=30):
    for _ in range(5):fn()
    torch.cuda.synchronize();t=time.perf_counter()
    for _ in range(repeat):fn()
    torch.cuda.synchronize();return (time.perf_counter()-t)*1000/repeat
rows=[];timings=[]
for seed in range(10):
    torch.manual_seed(7000+seed);device="cuda:0"
    xyz=torch.randn(2,67,3,device=device)+2;new=torch.randn(2,9,3,device=device)+2
    idx=pointnet.furthest_point_sampling(xyz,12);record(rows,"FPS original vs old fallback",idx,env.furthest_point_sample(xyz,12))
    features=torch.randn(2,5,67,device=device);gidx=idx.int();record(rows,"gather original vs fallback",pointnet.gather_points(features,gidx),env.gather_operation(features,gidx))
    idx3=torch.randint(0,67,(2,9,4),device=device,dtype=torch.int32);record(rows,"grouping original vs fallback",pointnet.group_points(features,idx3),env.grouping_operation(features,idx3))
    d2,ti=pointnet.three_nn(new,xyz);pd,pi=env.three_nn(new,xyz);record(rows,"three_nn indices original vs fallback",ti,pi);record(rows,"three_nn distances original wrapper sqrt vs fallback",d2.sqrt(),pd,False)
    weight=torch.softmax(torch.randn(2,9,3,device=device),dim=-1);record(rows,"three_interpolate original vs fallback",pointnet.three_interpolate(features,ti,weight),env.three_interpolate(features,ti,weight),False)
    bo=pointnet.ball_query(new,xyz,.9,8);record(rows,"ball_query original vs old sorted fallback",bo,env.ball_query(.9,8,xyz,new));record(rows,"ball_query original vs corrected input-order fallback",bo,corrected_ball(new,xyz,.9,8))
    f=torch.randn(1,4,128,device=device);coords=torch.stack([torch.randint(0,4,(1,128),device=device),torch.randint(0,5,(1,128),device=device),torch.randint(0,4,(1,128),device=device)],dim=1).int().contiguous()
    vo,vi,vc=stnet.favg_voxelize_forward(f,coords,4,5,4);vp=pure_voxel(f,coords,4,5,4);record(rows,"STNet favg voxel original vs fallback",vo.reshape(1,4,4,5,4),vp,False)
    grad=torch.randn_like(vo);go=stnet.favg_voxelize_backward(grad,vi,vc);f.requires_grad_(True);vp=pure_voxel(f,coords,4,5,4);vp.reshape(1,4,-1).backward(grad);record(rows,"STNet favg voxel gradient original vs fallback",go,f.grad,False)
# Representative timings on seed-independent inputs.
torch.manual_seed(9000);xyz=torch.randn(2,512,3,device="cuda")+2;new=torch.randn(2,32,3,device="cuda")+2;features=torch.randn(2,16,512,device="cuda");idx=torch.randint(0,512,(2,32,32),device="cuda",dtype=torch.int32)
timings.append({"operator":"FPS","original_cuda_ms":timing(lambda:pointnet.furthest_point_sampling(xyz,128)),"pytorch_fallback_ms":timing(lambda:env.furthest_point_sample(xyz,128))})
timings.append({"operator":"grouping","original_cuda_ms":timing(lambda:pointnet.group_points(features,idx)),"pytorch_fallback_ms":timing(lambda:env.grouping_operation(features,idx))})
timings.append({"operator":"three_nn","original_cuda_ms":timing(lambda:pointnet.three_nn(new,xyz)),"pytorch_fallback_ms":timing(lambda:env.three_nn(new,xyz))})
timings.append({"operator":"ball_query_old_fallback","original_cuda_ms":timing(lambda:pointnet.ball_query(new,xyz,1.0,32)),"pytorch_fallback_ms":timing(lambda:env.ball_query(1.0,32,xyz,new))})
summary={"gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"torch_cuda":torch.version.cuda,"nvcc":nvcc_version(),"arch":os.environ["TORCH_CUDA_ARCH_LIST"],"driver_jit":os.environ.get("PCSOT_ALLOW_DRIVER_JIT")=="1","checks":len(rows),"equivalent_checks":sum(r["equivalent"] for r in rows),"old_ball_query_equivalent":False,"corrected_ball_query_all_equivalent":all(r["equivalent"] for r in rows if "corrected input-order" in r["operator"]),"scope":"Original STNet and erikwijmans PointNet++ CUDA kernels compared with fallback functions on identical GPU inputs; forward and STNet backward checks included."}
CUDA_BIN.mkdir(parents=True,exist_ok=True)
for build in [backend_build,pnbuild]:
    for pattern in ["*.pyd","*.so"]:
        for binary in build.glob(pattern):shutil.copy2(binary,CUDA_BIN/binary.name)
with (OUT/"operator_checks.csv").open("w",newline="",encoding="utf-8-sig") as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
with (OUT/"timings.csv").open("w",newline="",encoding="utf-8-sig") as f:w=csv.DictWriter(f,fieldnames=timings[0].keys());w.writeheader();w.writerows(timings)
(OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print(json.dumps(summary,indent=2));print(json.dumps(timings,indent=2))
