
import os
import gc
import torch
import optuna
from functools import partial
import numpy as np

from load_data import load_dataloader
from unet_training import training
from params import *


def free_gpu(pinns_object):
    pinns_object.cpu()
    gc.collect()
    torch.cuda.empty_cache()



def sample_hp(hp, trial):
    # keys = [k for k in hp.losses.keys() if not hp.losses[k]["loss_balancing"]]
    hp["LR"] = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

    return hp

def objective_optuna(trial, param, data_fn, device):

    param = sample_hp(param, trial)
    pth_name = f"multiple/optuna_{trial.number}.pth"
    npz_name = f"multiple/optuna_{trial.number}.npz"


    np.savez(
        npz_name,
        **param,
    )
    scores, model = training(data_fn, param, pth_name, npz_name, device)
    try:
        scores = min(scores)
    except:
        scores = np.finfo(float).max

    free_gpu(model)
    return scores

def main():

    opt = parser_f()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataloader = load_dataloader(opt.data, param["BS"], device)
    val_dataloader = load_dataloader(opt.data_validation, param["BS"], device)
    
    study = optuna.create_study(
        study_name=opt.name,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(),
        pruner=optuna.pruners.HyperbandPruner(),
    )
    try:
        os.mkdir("multiple")
    except:
        pass
    objective = partial(objective_optuna, param=param, data_fn=data_fn, device=device)
    study.optimize(objective, n_trials=param["TRIALS"])



if __name__ == "__main__":
    main()
