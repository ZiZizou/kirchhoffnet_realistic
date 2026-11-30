"""Compare frozen train/val tensors against canonical refactor generators."""
import sys, torch
sys.path.insert(0,"/home/annaik/Documents/kirchhoffnet_refactor")
import train_script as canonical
from datasets import load

torch.set_num_threads(1)
for name,fn in (("friedman1",canonical.make_data_friedman1),("friedman2",canonical.make_data_friedman2),("smooth2d",canonical.make_data_smooth2d)):
    d=load(name); train,val,_,stats=fn(4096)
    tx,ty=train.dataset.tensors; vx,vy=val.dataset.tensors
    print(name, "train X/Y",torch.equal(tx,d["X_train"]),torch.equal(ty,d["y_train"]),"val X/Y",torch.equal(vx,d["X_val"]),torch.equal(vy,d["y_val"]),"stats",stats["y_mean"]==d["stats"]["y_mean"],stats["y_std"]==d["stats"]["y_std"])
