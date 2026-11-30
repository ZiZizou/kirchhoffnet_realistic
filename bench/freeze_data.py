"""Create canonical train/val plus independently seeded held-out test arrays."""
import hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from scipy.stats.qmc import LatinHypercube

ROOT=Path(__file__).resolve().parent

def lhs(n,d,seed=42):
    return torch.from_numpy(LatinHypercube(d=d,seed=seed).random(n=n)).float()
def f1(x):
    return 10*torch.sin(math.pi*x[...,0]*x[...,1])+20*(x[...,2]-.5)**2+10*x[...,3]+5*x[...,4]
def f2(x):
    v=x[...,1]*x[...,2]-1/(x[...,1]*x[...,3])
    return torch.sqrt(x[...,0]**2+v**2)
def franke(x,y):
    t1=-((9*x-2)**2)/4-((9*y-2)**2)/4
    t2=-(9*x+1)**2/49-(9*y+1)/10
    t3=-((9*x-7)**2)/4-((9*y-3)**2)/4
    t4=-(9*x-4)**2-(9*y-7)**2
    return .75*t1.exp()+.75*t2.exp()+.5*t3.exp()-.2*t4.exp()
def run(name):
    n=20000
    torch.manual_seed(42)
    if name=='friedman1':
        d=10; tr=lhs(n,d); yr=f1(tr)[:,None]; gen=f1; val_x=torch.rand(4000,d); test_x=torch.rand(4000,d,generator=torch.Generator().manual_seed(2027)); noise=1.
    elif name=='friedman2':
        d=4; ranges=[(0.,100.),(40*math.pi,560*math.pi),(0.,1.),(1.,11.)]
        scale=lambda u: torch.tensor([a for a,b in ranges])+u*torch.tensor([b-a for a,b in ranges])
        tr=scale(lhs(n,d)); yr=f2(tr)[:,None]; gen=lambda x:f2(x)
        val_x=scale(torch.rand(4000,d)); test_x=scale(torch.rand(4000,d,generator=torch.Generator().manual_seed(2027))); noise=1.
    else:
        d=2; tr=lhs(n,d); yr=franke(tr[:,0],tr[:,1])[:,None]; gen=lambda x:franke(x[:,0],x[:,1]); noise=.01
        torch.manual_seed(42); val_x=torch.rand(4000,d); test_x=torch.rand(4000,d,generator=torch.Generator().manual_seed(2027))
    vx_raw=gen(val_x)[:,None]; tx_raw=gen(test_x)[:,None]
    yr=yr+noise*torch.randn_like(yr)
    u_min=tr.amin(0); u_range=(tr.amax(0)-u_min).clamp(min=1e-8)
    if name!='smooth2d': tr=(tr-u_min)/u_range; val_x=(val_x-u_min)/u_range; test_x=(test_x-u_min)/u_range
    else: u_min=torch.zeros(d); u_range=torch.ones(d)
    mean=yr.mean(); std=yr.std().clamp(min=1e-6)
    arrays={'X_train':tr,'y_train':(yr-mean)/std,'X_val':val_x,'y_val':(vx_raw-mean)/std,'X_test':test_x,'y_test':(tx_raw-mean)/std,
            'y_mean':mean.reshape(1),'y_std':std.reshape(1),'input_min':u_min,'input_range':u_range}
    p=ROOT/'data'/f'{name}.npz'; np.savez_compressed(p,**{k:v.numpy().astype(np.float32) for k,v in arrays.items()})
    hashes={k:hashlib.sha256(v.numpy().astype(np.float32).tobytes()).hexdigest() for k,v in arrays.items()}
    return {'file':p.name,'sha256_file':hashlib.sha256(p.read_bytes()).hexdigest(),'array_sha256':hashes,
            'stats':{'y_mean':float(mean),'y_std':float(std),'input_min':u_min.tolist(),'input_range':u_range.tolist()},
            'shapes':{k:list(v.shape) for k,v in arrays.items()}}
if __name__=='__main__':
    torch.set_num_threads(1)
    result={'format':'float32 arrays; SHA-256 of contiguous array bytes','test_seed':2027,'datasets':{n:run(n) for n in ('friedman1','friedman2','smooth2d')}}
    (ROOT/'data'/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
