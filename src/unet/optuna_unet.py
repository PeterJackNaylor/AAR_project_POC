
import os
import gc
import shutil
import torch
import optuna
from functools import partial
import numpy as np
import pandas as pd
import pickle

from read_data import load_data as data_load_fn
from load_data import return_dataloader, transform_strategy
from unet_training import training, evaluate
from unet_model import load_model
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
    score, model = training(data_fn, param, pth_name, npz_name, device)
    free_gpu(model)
    return score

def get_n_best_trials(study):
    all_trials = study.trials 
    sorted_trials = sorted(all_trials, key=lambda trial: trial.value, reverse=True)
    out = [[el.number, el.values[0]] for el in sorted_trials]
    return out

def plot_optuna(study, name):
    try:
        os.mkdir(f"optuna")
    except:
        pass
    fig = optuna.visualization.plot_intermediate_values(study)
    fig.write_image(f"optuna/{name}" + "_inter_optuna.png")
    fig = optuna.visualization.plot_parallel_coordinate(study)
    fig.write_image(f"optuna/{name}" + "_searchplane.png")
    fig = optuna.visualization.plot_param_importances(study)
    fig.write_image(f"optuna/{name}" + "_important_params.png")



def save(name, scaler, pca, params, transform, train_s, val_s, test_s):

    with open(f'{name}_{transform}_scaler.pkl','wb') as f:
        pickle.dump(scaler, f)
    if pca is not None:
        with open(f'{name}_{transform}_pca.pkl','wb') as f:
            pickle.dump(pca, f)
    df = pd.DataFrame()
    for scores, fold in [(train_s , "train"), (val_s , "val"), (test_s , "test")]:
        itera = zip(scores, ("f1", "acc", "prec", "recall", "cm"))
        for score, s_name in itera:
            if s_name == "cm":
                df.loc[0, fold + "_" + s_name + "[0,0]"] = score[0,0]
                df.loc[0, fold + "_" + s_name + "[0,1]"] = score[0,1]
                df.loc[0, fold + "_" + s_name + "[1,0]"] = score[1,0]
                df.loc[0, fold + "_" + s_name + "[1,1]"] = score[1,1]
            else:
                df.loc[0, fold + "_" + s_name] = score
    df.loc[0, "best_params"] = str(params)
    df.loc[0, "transform"] = transform
    df.loc[0, "name"] = name
    df.to_csv(f"{name}_{transform}.csv")


def main():

    opt = parser_f()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    (x_train, y_train, featnames0), (x_val, y_val, _), (x_test, y_test, _) = data_load_fn(opt.data)

    x_train, x_val, x_test, scaler, pca = transform_strategy(x_train, x_val, x_test, opt.transform)
    train_dataloader = return_dataloader(x_train, y_train, param["BS"], True)
    val_dataloader = return_dataloader(x_val, y_val, param["BS"], False)
    test_dataloader = return_dataloader(x_test, y_test, param["BS"], False)

    def data_fn():
        return train_dataloader, val_dataloader
    

    study = optuna.create_study(
        study_name=opt.name,
        direction="maximize", #f1 score
        sampler=optuna.samplers.TPESampler(),
        pruner=optuna.pruners.HyperbandPruner(),
    )
    try:
        os.mkdir("multiple")
    except:
        pass

    objective = partial(objective_optuna, param=param, data_fn=data_fn, device=device)
    study.optimize(objective, n_trials=param["TRIALS"])
    best_trial = study.best_trial
    best_params = best_trial.params
    pd.DataFrame([{**best_params, 'value': best_trial.value}]). to_csv(
        f"{opt.name}__best_params.csv"
    )
    scores_id = get_n_best_trials(study)
    id_trial = scores_id[-1][0]
    print("Best trial is trial ", id_trial)
    weights = f"multiple/optuna_{id_trial}.pth"
    pd.DataFrame(scores_id, columns=["number", "value"]).to_csv(
        f"{opt.name}__trial_scores.csv"
    )
    model = load_model('unet', device, train_dataloader)
    model.load_state_dict(torch.load(weights, weights_only=False))

    train_s = evaluate(model, train_dataloader, device, report=True)
    val_s = evaluate(model, val_dataloader, device, report=True)
    test_s = evaluate(model, test_dataloader, device, report=True)

    save(opt.name, scaler, pca, best_params, opt.transform, train_s, val_s, test_s)
    shutil.move(weights, f"{opt.name}_{opt.transform}.pth")
    plot_optuna(study, opt.name)

if __name__ == "__main__":
    main()
