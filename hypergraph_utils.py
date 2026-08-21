import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler
from config import Config


def construct_H_with_KNN(X, K_neigs=[10], is_probH=True, m_prob=1):
    if len(X.shape) != 2:
        X = X.reshape(-1, X.shape[-1])
    if isinstance(X, np.ndarray):
        X_tensor = torch.from_numpy(X).float()
    else:
        X_tensor = X.float()


    X_norm = F.normalize(X_tensor, p=2, dim=1)
    sim_mat = torch.mm(X_norm, X_norm.t())
    dis_mat = 1.0 - sim_mat
    dis_mat.fill_diagonal_(0.0)
    dis_mat = torch.clamp(dis_mat, min=0.0)


    n_obj = dis_mat.shape[0]
    H = torch.zeros((n_obj, n_obj))
    k_neig = K_neigs[0] if isinstance(K_neigs, list) else K_neigs

    for center_idx in range(n_obj):

        dis_vec = dis_mat[center_idx]
        nearest_idx = torch.argsort(dis_vec)
        avg_dis = torch.mean(dis_vec)
        # Extract indices of the top-k nearest neighbors
        indices = nearest_idx[:k_neig]
        for node_idx in indices:
            if is_probH:
                # Map distances to probability weights via Gaussian kernel
                H[node_idx, center_idx] = torch.exp(-dis_vec[node_idx] ** 2 / (m_prob * avg_dis + 1e-6) ** 2)
            else:
                H[node_idx, center_idx] = 1.0

    return H


def generate_G_from_H(H, variable_weight=False):
    if isinstance(H, torch.Tensor):
        H = H.cpu().numpy()
    n_edge = H.shape[1]
    W = np.ones(n_edge)
    DV = np.sum(H * W, axis=1)
    DE = np.sum(H, axis=0)
    invDE = np.asmatrix(np.diag(np.power(DE + 1e-6, -1)))
    DV2 = np.asmatrix(np.diag(np.power(DV + 1e-6, -0.5)))
    W = np.asmatrix(np.diag(W))
    H = np.asmatrix(H)
    HT = H.T
    if variable_weight:
        return DV2 * H, W, invDE * HT * DV2
    else:
        return torch.Tensor(DV2 * H * W * invDE * HT * DV2)


def load_data():
    print("Loading data...")
    path = Config.DATA_DIR
    files = Config.MODALITY_FILES
    # if not os.path.exists(path):
    #     print("Warning: Data path not found, generating random dummy data for structural verification.")
    #     dummy_x = [torch.rand(300, 1000) for _ in range(5)]
    #     dummy_y = torch.randint(0, 3, (300,))
    #     return dummy_x, dummy_y

    label_df = pd.read_csv(os.path.join(path, Config.LABEL_FILE), index_col=0)
    common = set(label_df.index)
    dfs = []
    for f in files:
        df = pd.read_csv(os.path.join(path, f), index_col=0)
        common = common.intersection(set(df.index))
        dfs.append(df)
    common = sorted(list(common))

    X_list = []
    scaler = MinMaxScaler()
    for df in dfs:
        data = df.loc[common].values
        # if np.isnan(data).any():
        #     from sklearn.impute import SimpleImputer
        #     data = SimpleImputer(strategy='mean').fit_transform(data)
        X_list.append(torch.FloatTensor(scaler.fit_transform(data)))

    y = label_df.loc[common].iloc[:, 0].values
    # if y.dtype == 'object':
    #     from sklearn.preprocessing import LabelEncoder
    #     y = LabelEncoder().fit_transform(y)
    return X_list, torch.LongTensor(y)