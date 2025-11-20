import os
import argparse
from read_data import load_data
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import RandomizedSearchCV
from models import load_params

def parser_f():
    parser = argparse.ArgumentParser(
        description="Predicting AAR",
    )
    parser.add_argument("--data", type=str, help="Data path folder")
    parser.add_argument("--model", type=str, help="Model key to use")
    
    args = parser.parse_args()

    return args


def train(X_train, y_train, X_val, y_val, X_test, y_test, key, n_target = 1000000, n_iter=100): #n_target = 1000000, n_iter=100. n_target = 1000, n_iter=10

    # Downsample the majority class in the training set
    idx0 = np.where(y_train == 0)[0]
    idx1 = np.where(y_train == 1)[0]
    
    np.random.shuffle(idx0)
    np.random.shuffle(idx1)

    n0 = len(idx0)
    n1 = len(idx1)

    idx0 = idx0[:2*n1]
    idx = np.concatenate([idx0, idx1])

    np.random.shuffle(idx)
    idx = idx[:n_target]  
    X_train = X_train[idx]
    y_train = y_train[idx]
    
    scaler = StandardScaler()

    # Fit only on the training data to avoid data leakage
    X_train_scaled = scaler.fit_transform(X_train)
    # Use the fitted scaler to transform the test set
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    params = load_params(key, weight_scaler=(y_train.shape[0] - y_train.sum()) / y_train.sum())
    X = np.concatenate([X_train_scaled, X_val_scaled])
    y = np.concatenate([y_train, y_val])
    n_train = X_train.shape[0]
    n_val = X_val.shape[0]
    iterat = np.array(range(n_train + n_val))
    cv_iter = iter([(iterat[:n_train], iterat[n_train:])])
    
    grid = RandomizedSearchCV(params['model'], params["params"], n_iter=n_iter, cv=cv_iter, scoring='f1', verbose=2, n_jobs=-1)
    grid.fit(X, y)
    
    # best_model = grid.best_estimator_
    best_parameters = grid.best_params_
    best_model = params['model']
    best_model.set_params(**best_parameters)
    best_model.fit(X_train_scaled, y_train)

    train_scores = evaluate_model(best_model, X_train_scaled, y_train)
    val_scores = evaluate_model(best_model, X_val_scaled, y_val)
    test_scores = evaluate_model(best_model, X_test_scaled, y_test)

    return best_model, scaler, best_parameters, train_scores, val_scores, test_scores
    
def evaluate_model(model, X, y):
    y_pred = model.predict(X)
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)
    return f1, accuracy, precision, recall, cm

def save(name, model, scaler, params, train_s, val_s, test_s):
    # save
    with open(f'{name}.pkl','wb') as f:
        pickle.dump(model, f)
    with open(f'{name}_scaler.pkl','wb') as f:
        pickle.dump(scaler, f)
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
    df.loc[0, "name"] = name
    df.to_csv(f"{name}.csv")

def main():
    opt = parser_f()
    data_dir = Path(opt.data)
    X_train, y_train = np.load(data_dir / "X_training.npy"), np.load(data_dir / "y_training.npy")
    X_val, y_val = np.load(data_dir / "X_validation.npy"), np.load(data_dir / "y_validation.npy")
    X_test, y_test = np.load(data_dir / "X_test.npy"), np.load(data_dir / "y_test.npy")
    model, scale, best_parameters, train_scores, val_scores, test_scores = train(X_train, y_train, X_val, y_val, X_test, y_test, opt.model)
    save(opt.model, model, scale, best_parameters, train_scores, val_scores, test_scores)


if __name__ == "__main__":
    main()
