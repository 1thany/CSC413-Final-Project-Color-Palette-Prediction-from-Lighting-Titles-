import config

import numpy as np


def bin_indices(colors):
    idx = np.floor((colors - np.array(config.LAB_LO)) / (np.array(config.LAB_HI) - np.array(config.LAB_LO)) * config.BINS).astype(int)
    idx = np.clip(idx, 0, config.BINS-1)
    return idx


def to_class(idx):
    b = config.BINS
    return idx[:,0]*b*b + idx[:,1]*b + idx[:,2]


def center_table():
    edges = np.linspace(config.LAB_LO, config.LAB_HI, config.BINS+1)
    centers = (edges[:-1] + edges[1:]) / 2
    
    g0, g1, g2 = np.meshgrid(centers[:,0], centers[:,1], centers[:,2], indexing="ij")    # every combination
    table = np.stack([g0, g1, g2], axis=-1).reshape(-1, 3)  # (n*n*n, 3) = (8, 3)
    return table


def apply_soft_labels(colors):
    centers = center_table()
    d = np.linalg.norm(colors[:, None, :] - centers[None, :, :], axis=2)
    w = np.exp(-d**2 / (2 * config.SIGMA**2))          # Gaussian with σ=5
    w = w / w.sum(axis=1, keepdims=True)   
    return w