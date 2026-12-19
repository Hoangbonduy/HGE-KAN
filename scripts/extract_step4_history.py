"""Step 4: augment existing C0 cache with frozen history-wavelet coordinates.
Only u_hist sidecars are written. The original cache arrays/manifest stay intact.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from step23_wave_matrix_calibration import sha,dump
from models.MultiScaleSpectralKAEM_MSE_RevIN_nobaseline import Model
from utils.directml import acquire_directml_device

@torch.no_grad()
def main():
 torch.set_num_threads(4)
 cache=ROOT/'results/step1_wave_position_calibration/cache'
 original=cache/'manifest.json';manifest=json.loads(original.read_text());original_sha=sha(original)
 for name,digest in manifest['files'].items():assert sha(cache/name)==digest,name
 inputs={}
 for old,digest in manifest['provenance'].items():
  suffix=old.replace('\\','/').split('/HGE-KAN/',1)[1];assert sha(ROOT/suffix)==digest
  inputs[suffix]=digest
 hist_manifest=cache/'u_hist_manifest.json'
 if hist_manifest.exists():
  saved=json.loads(hist_manifest.read_text());assert saved['original_manifest_sha256']==original_sha
  for name,digest in saved['files'].items():assert sha(cache/name)==digest
  print('Verified u_hist sidecars already exist; no GPU forward repeated',flush=True);return
 ck=next(ROOT/p for p in inputs if p.endswith('checkpoint.pth'))
 cfg=json.loads((ck.parent/'config.json').read_text())
 device,adapter=acquire_directml_device(0)
 m=Model(active_bands=len(cfg['active_bands']),basis_type=cfg['basis_type'],legendre_degree=cfg['basis_count'],
  conditioner_type='two_stream',hidden=cfg['hidden'],dropout=cfg['dropout'],cmax=cfg['cmax'],order=cfg['order'],
  radius=cfg['radius'],intervals=cfg['intervals'],revin_affine=cfg['revin_affine'],**cfg['two_stream_config']).float()
 m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
 m.to(device).eval().requires_grad_(False);assert m.residual_ridge is None
 before={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
 frame=pd.read_csv(ROOT/'dataset/ETTh2.csv',nrows=14400)
 assert list(frame.columns[1:])==manifest['channels']
 scaler=json.loads((cache/'scaler.json').read_text());raw=frame.iloc[:,1:].to_numpy(dtype=np.float64)
 captures=[]
 handle=m.history_wavelet.register_forward_hook(lambda module,args,value:captures.append(value.detach().cpu().double().numpy()))
 audits={};files={}
 print('HISTORY EXTRACTION GPU',adapter,'float32 forward -> float64 storage',flush=True)
 try:
  for split,(start,end) in dict(Train=(0,8640),Val=(8544,11520),Test=(11424,14400)).items():
   values=((raw[start:end]-np.array(scaler['mean']))/np.array(scaler['scale'])).astype(np.float32)
   windows=np.lib.stride_tricks.sliding_window_view(values,192,axis=0).transpose(0,2,1)
   with np.load(cache/(split+'.npz')) as f:pred=f['pred'];truth=f['true']
   captures.clear();gap=0.
   for i in range(0,len(windows),64):
    batch=torch.from_numpy(windows[i:i+64].copy()).to(device)
    details=m.forward_details(batch[:,:96])
    current=details['prediction'].transpose(1,2).cpu().double().numpy()
    gap=max(gap,float(np.max(abs(current-pred[i:i+64]))))
    assert np.array_equal(batch[:,96:].transpose(1,2).cpu().double().numpy(),truth[i:i+64])
   assert gap<1e-5,(split,gap)
   history=np.concatenate(captures);assert history.shape==pred.shape and history.dtype==np.float64
   path=cache/(split+'_u_hist.npy');np.save(path,history);files[path.name]=sha(path)
   audits[split]=dict(windows=len(history),shape=history.shape,max_prediction_gap=gap)
   print('HISTORY',split,len(history),'C0 prediction max gap',gap,flush=True)
 finally:handle.remove()
 assert all(torch.equal(v.cpu(),before[k]) for k,v in m.state_dict().items())
 assert sha(original)==original_sha
 assert all(sha(ROOT/p)==digest for p,digest in inputs.items())
 dump(hist_manifest,dict(files=files,inputs=inputs,original_manifest_sha256=original_sha,backend='directml',adapter=adapter,
  forward_dtype='float32',stored_dtype='float64',audits=audits,frozen=True,
  extraction='forward_details hook on model.history_wavelet(model.normalization(x.transpose(1,2))[0])'))
 print('HISTORY CACHE PASS',hist_manifest,flush=True)

if __name__=='__main__':main()
