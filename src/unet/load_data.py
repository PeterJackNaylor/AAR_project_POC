import os
import xarray as xr
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


class AARDataset(Dataset):
    """
    PyTorch dataset for AAR prediction
    X_tensor: (T, C, H, W)
    y_tensor: (T, H, W)
    Returns flattened images: each pixel is a sample
    """
    def __init__(self, X_tensor, y_tensor):
        super().__init__()
        self.X_tensor = X_tensor  # (T, C, H, W)
        self.y_tensor = y_tensor  # (T, H, W)

        # Flatten time and spatial dimensions for pixel-wise classification
        self.n_samples = X_tensor.shape[0]

        # Flatten X: (T, C, H, W) -> (N_pixels, C)
        # self.X_flat = X_tensor.permute(0, 2, 3, 1).reshape(-1, X_tensor.shape[1])
        # # Flatten y: (T, H, W) -> (N_pixels,)
        # self.y_flat = y_tensor.reshape(-1)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return self.X_tensor[idx], self.y_tensor[idx]


# def subset_region(ds, lon_min, lon_max, lat_min, lat_max):
#     return ds.sel(
#         lon=slice(lon_min, lon_max),
#         lat=slice(lat_min, lat_max)
#     )

# def pressure_levels(PASM):
#     # array([1000.,  975.,  950.,  925.,  900.,  875.,  850.,  825.,  800.,
#     #         775.,  750.,  725.,  700.,  650.,  600.,  550.,  500.,  450.,
#     #         400.,  350.,  300.,  250.,  200.,  150.,  100.])
#     levels_to_keep = [400,450,500,550,600,650,700,750,800, 850]
#     subset = PASM.sel(lev=levels_to_keep)
#     U_sel = subset['U']
#     V_sel = subset['V']
#     OMEGA_sel = subset['OMEGA']

#     # Initialize empty dictionary to hold all variables for different pressure levels
#     combined_dict = {}

#     # Loop over each pressure level in U_sel (assumes U_sel, V_sel, OMEGA_sel have the same lev coordinates)
#     for lev in U_sel.lev.values:
#         level_int = int(lev)  # Convert the pressure level to an integer (e.g., 400.0 -> 400) for naming

#         # Add the U wind component at this pressure level to the dictionary
#         # .sel(lev=lev) selects this level
#         # .squeeze('lev') removes the 'lev' dimension since we're now treating it as a separate variable
#         combined_dict[f'U{level_int}'] = U_sel.sel(lev=lev, drop=True)

#         # Add the V wind component at this pressure level in the same way
#         combined_dict[f'V{level_int}'] = V_sel.sel(lev=lev, drop=True)

#         # Add the vertical velocity (OMEGA) at this pressure level
#         combined_dict[f'OMEGA{level_int}'] = OMEGA_sel.sel(lev=lev, drop=True)

#     # Convert the dictionary of DataArrays into a single xarray Dataset
#     # Now each key in the dictionary becomes a variable in the dataset
#     PASM_separate = xr.Dataset(combined_dict)
#     return PASM_separate

# def load_from_memory(input_folder_path):
#     # Convert longitudes from 0-360 to (-180)-180
#     lon_min = -50   # 330 in -180 to 180 system (just add 360 to go back to 0 to 360 system)
#     lon_max = 70    
#     lat_min = -7      
#     lat_max = 70
#     start_date = "2023-12-01"
#     end_date   = "2023-12-02"
#     print("CHECK WITH GIULIA about 2023, or datarelated")
#     # --- Select only 2023 ---

#     merra2_du_aar_path = os.path.join(input_folder_path, "out_du_AAR_MERRA2_2023_December.nc")
#     XASM_2023_path = os.path.join(input_folder_path, "XASM_2023_December.nc")
#     XFLX_2023_path = os.path.join(input_folder_path, "XFLX_2023_December.nc")
#     XLND_2023_path = os.path.join(input_folder_path, "XLND_2023_December.nc")
#     PASM_2023_path = os.path.join(input_folder_path, "PASM_2023_December.nc")

#     merra2_du_aar = xr.open_dataset(merra2_du_aar_path)
#     merra2_2023 = merra2_du_aar.sel(time=slice("2023-12-01", "2023-12-31"))
#     XASM_2023 = xr.open_dataset(XASM_2023_path)
#     XFLX_2023 = xr.open_dataset(XFLX_2023_path)
#     XLND_2023 = xr.open_dataset(XLND_2023_path)
#     PASM_2023 = xr.open_dataset(PASM_2023_path)


#     # Subset each dataset
#     merra2_2023 = subset_region(merra2_2023, lon_min, lon_max, lat_min, lat_max)
#     XASM_2023 = subset_region(XASM_2023, lon_min, lon_max, lat_min, lat_max)
#     XFLX_2023 = subset_region(XFLX_2023, lon_min, lon_max, lat_min, lat_max)
#     XLND_2023 = subset_region(XLND_2023, lon_min, lon_max, lat_min, lat_max)
#     PASM_2023 = subset_region(PASM_2023, lon_min, lon_max, lat_min, lat_max)
#     PASM_2023_separate = pressure_levels(PASM_2023)

#     merra2_2023 = merra2_2023.sel(time = slice(start_date, end_date))
#     XASM_2023 = XASM_2023.sel(time = slice(start_date, end_date))
#     XFLX_2023 = XFLX_2023.sel(time = slice(start_date, end_date))
#     XLND_2023 = XLND_2023.sel(time = slice(start_date, end_date))
#     PASM_2023_separate = PASM_2023_separate.sel(time = slice(start_date, end_date))

#     shape = merra2_2023['shape']
#     y = (~np.isnan(shape)).astype(int)  # 1 if AAR present, else 0 (background) 


#     # ------------------------------------------
#     # 0.2. Features: all input variables
#     #    Replace NaNs with 0 (background)
#     # ------------------------------------------
#     predictor_datasets = [XASM_2023, XFLX_2023, XLND_2023, PASM_2023_separate]  # Add more if needed

#     feature_names = []
#     feature_data = []

#     for ds in predictor_datasets:
#         for var in ds.data_vars:
#             base_name = var
#             data = ds[var].values  # Shape: (time, lat, lon)
#             data = np.nan_to_num(data, nan=0.0)  # Replace NaNs with 0

#             # Add raw feature
#             feature_names.append(base_name)
#             feature_data.append(data)

#     # Sanity check: shapes should match
#     feature_shapes = [d.shape for d in feature_data]
#     assert all(shape == feature_shapes[0] for shape in feature_shapes), "Inconsistent feature shapes!"

#     # Stack all features into single array: (time, lat, lon, n_features)
#     X = np.stack(feature_data, axis=-1)
#     print(f"Feature array shape: {X.shape} -> (time, lat, lon, {len(feature_names)} features)")

#     return X, y.values

# def load_dataloader(path, batch_size, shuffle=True):
#     X_images, y_images = load_from_memory(path)
#     if key == "pca":
#         X_images, scaler = pca_fit(X_images)
#     elif key == "C_PCA":
#         X_images = categorical_pca_fit(X_images)
#     elif key == "raw":
#         scaler = scale_fit(X_images)
#         pass
#     dataloader = return_dataloader(X_images, y_images, batch_size, shuffle)
#     return dataloader, scaler

def pca_fit(X):
    X_t = X.transpose(0,2,3,1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_t.reshape(-1, X_t.shape[-1]))
    pca = PCA(n_components=0.90)
    X_pca = pca.fit(X_scaled)
    return pca, scaler

def apply_pca(X, pca, scaler):
    X = X.transpose(0,2,3,1)
    X_scaled = scaler.transform(X.reshape(-1, X.shape[-1]))
    X_pca = pca.transform(X_scaled)
    X_images = X_pca[:, :3].reshape(X.shape[0], X.shape[1], X.shape[2], 3)
    X_images = X_images.transpose(0,3,1,2)
    return X_images

def scale_fit(X):
    X_t = X.transpose(0,2,3,1)
    scaler = StandardScaler()
    scaler.fit(X_t.reshape(-1, X_t.shape[-1]))
    return scaler

def scale_transform(X, scaler):
    X = X.transpose(0,2,3,1)
    X_scaled = scaler.transform(X.reshape(-1, X.shape[-1]))
    X_images = X_scaled.reshape(X.shape[0], X.shape[1], X.shape[2], X.shape[3])
    X_images = X_images.transpose(0,3,1,2)
    return X_images


def transform_strategy(x_train, x_val, x_test, key):

    x_train = np.nan_to_num(x_train, nan=0.0)
    x_val = np.nan_to_num(x_val, nan=0.0)
    x_test = np.nan_to_num(x_test, nan=0.0)

    if key == "pca":
        pca, scaler = pca_fit(x_train)
        x_train = apply_pca(x_train, pca, scaler)
        x_val = apply_pca(x_val, pca, scaler)
        x_test = apply_pca(x_test, pca, scaler)
    elif key == "C_PCA":
        x_train = categorical_pca_convert(x_train)
        x_val = categorical_pca_convert(x_val)
        x_test = categorical_pca_convert(x_test)
    elif key == "raw":
        scaler = scale_fit(x_train)
        pca = None
        x_train = scale_transform(x_train, scaler)
        x_val = scale_transform(x_val, scaler)
        x_test = scale_transform(x_test, scaler)
        pass
    return x_train, x_val, x_test, scaler, pca

def return_dataloader(X_images, y_images, batch_size, shuffle):
    """
    Create DataLoader from image and label tensors.
    X_images: (T, H, W, C) numpy array
    y_tensor: (T, H, W) numpy array
    Returns DataLoader for AARDataset.
    """

    # Convert numpy arrays to tensors if not done
    X_tensor = torch.tensor(X_images, dtype=torch.float32)                    # (T, C, H, W)
    y_tensor = torch.tensor(y_images, dtype=torch.float32)                    # (T, H, W)

    ntot, c, h, w = X_tensor.shape

    one_hot = torch.zeros((ntot, 2, h, w))
    one_hot[:, 1, :, :] = y_tensor
    one_hot[:, 0, :, :] = 1 - y_tensor

    dataset = AARDataset(X_tensor, one_hot)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    return dataloader





