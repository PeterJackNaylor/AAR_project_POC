



import os
import argparse
from read_data import load_data
import numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter

def parser_f():
    parser = argparse.ArgumentParser(
        description="Predicting AAR",
    )
    parser.add_argument("--data", type=str, help="Data path folder")
    parser.add_argument(
        "--key", default="key", type=str, help="key to use"
    )
    args = parser.parse_args()
    return args

def convert_to_tabular(X, y, feats, window_size=3):
    X = np.nan_to_num(X, nan=0.0)


    feature_names = []
    feature_data = []

    for i, base_name in enumerate(feats):
        data = X[:, i, :, :]
        feature_names.append(base_name)
        feature_data.append(data)
        local_mean = uniform_filter(
            data, size=(1, window_size, window_size), mode='reflect')
        local_mean_name = f"{base_name}_localmean"
        feature_names.append(local_mean_name)
        feature_data.append(local_mean)
            
        # Compute local mean of squares
        local_mean_sq = uniform_filter(
            data**2, size=(1, window_size, window_size), mode='reflect')
        # Compute local std deviation
        variance = local_mean_sq - local_mean**2
        variance = np.clip(variance, a_min=0, a_max=None)  # avoid negative values from float errors
        local_std = np.sqrt( variance )
        local_std_name = f"{base_name}_localstd"
        feature_names.append(local_std_name)
        feature_data.append(local_std)
        
    X = np.stack(feature_data).transpose((1, 0, 2, 3))
    n_samples = X.shape[0] * X.shape[2] * X.shape[3]
    n_features = X.shape[1]

    X_flat = X.reshape((n_samples, n_features))
    y_flat = y.reshape(n_samples)

    return X_flat, y_flat, feature_names

def main():
    opt = parser_f()

    if opt.key[0] == "s":
        window_size = int(opt.key[1:])

    (x_train, y_train, featnames0), (x_val, y_val, _), (x_test, y_test, _) = load_data(opt.data)

    x_train, y_train, featnames = convert_to_tabular(x_train, y_train, featnames0, window_size)
    x_val, y_val, _ = convert_to_tabular(x_val, y_val, featnames0, window_size)
    x_test, y_test, _ = convert_to_tabular(x_test, y_test, featnames0, window_size)

    out = Path("data_" + opt.key)
    os.mkdir(out)
    np.save(os.path.join(out, "X_training.npy"), x_train)
    np.save(os.path.join(out, "y_training.npy"), y_train)
    np.save(os.path.join(out, "X_validation.npy"), x_val)
    np.save(os.path.join(out, "y_validation.npy"), y_val)
    np.save(os.path.join(out, "X_test.npy"), x_test)
    np.save(os.path.join(out, "y_test.npy"), y_test)
    np.save(os.path.join(out, "featnames.npy"), np.array(featnames))


if __name__ == "__main__":
    main()