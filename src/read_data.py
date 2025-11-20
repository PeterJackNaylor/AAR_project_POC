
import os
from pathlib import Path
from glob import glob
import xarray as xr
import numpy as np

def from_nc_to_npy(Xnc):
    output = []
    keys = list(Xnc)
    features_names = []
    for k in keys:
        if k not in ['shape', 'axis', 'lfloc', 'islnd', 'iscst']:
            data = Xnc[k].values
            output.append(data)
            features_names.append(k)
        elif k == 'shape':
            y = Xnc[k].values
    
    x = np.stack(output)
    x = x.transpose((1, 0, 2, 3))  # (time, lat, lon, features)
    y = np.nan_to_num(y, nan=0.0)
    y[y > 0] = 1
    return x, y, features_names

def load_data(data_path):
    p = os.path.join(Path(data_path), "{}*.nc")
    train, validation, test = glob(p.format("train"))[0], glob(p.format("validation"))[0], glob(p.format("test"))[0]
    train = xr.open_dataset(train)
    validation = xr.open_dataset(validation)
    test = xr.open_dataset(test)
    return from_nc_to_npy(train), from_nc_to_npy(validation), from_nc_to_npy(test)
