import config
import targets
import model

import torch
import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment


def cost(pred, true):
    cost = np.linalg.norm(pred[:, None, :] - true[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    return cost[rows, cols].mean()


def cost_per_work(preds, trues):
    pal_preds = np.array(preds).reshape(-1, 5, 3)
    pal_trues = np.array(trues).reshape(-1, 5, 3)
    
    c = []
    for i in range(len(pal_preds)):
        c.append(cost(pal_preds[i], pal_trues[i]))
    return np.array(c)


def model_scores(enc, dec, dl, device, temp, n_samples=10):
    torch.manual_seed(config.SEED)
    centers = targets.center_table()
    results = []
    sampled_classes = []
    
    for t, l, s, c, col in dl:
        t = t.to(device)
        s = s.to(device)
        scores = []
        classes_per = []
        for n in range(n_samples):
            classes = model.sample(enc, dec, t, l, s, temp).cpu().numpy()
            pred = centers[classes]
            scores.append(cost_per_work(pred, col.numpy()))
            classes_per.append(classes)
        results.append(np.stack(scores))
        sampled_classes.append(np.stack(classes_per))
    results = np.concatenate(results, axis=1)
    sampled_classes = np.concatenate(sampled_classes, axis=1)
    return results, sampled_classes # results.mean(axis=0) gives dE, results.min(axis=0) gives best-of-10 painting score


def mean_chroma(colors):
    c = np.asarray(colors).reshape(-1, 3)
    return np.sqrt(c[:,1]**2 + c[:,2]**2).mean()


def retrieval(preds, trues, n_cand=100):
    rng = np.random.default_rng(config.SEED)
    n = preds.shape[1]
    neg = (np.arange(n)[:, None] + rng.integers(1, n, size=(n, n_cand - 1))) % n
    own = []
    other = []
    
    for s in range(preds.shape[0]):
        own.append(cost_per_work(preds[s], trues))
    own = np.stack(own).mean(axis=0)
    
    for k in range(n_cand - 1):
        each = []
        for s in range(preds.shape[0]):
            each.append(cost_per_work(preds[s], trues[neg[:, k]]))
        each = np.stack(each).mean(axis=0)
        other.append(each)
    other = np.stack(other, axis=1)
    auc = (other > own[:, None]).mean(axis=1) + 0.5 * (other == own[:, None]).mean(axis=1)
    top1 = (other > own[:, None]).all(axis=1)
    return auc, top1
        


# ---------- Baselines ----------
def style_average_base(train, val):
    style_avg = train.groupby("style")[config.COLOR_COLS].mean()
    return style_avg.loc[val["style"]]


def style_sample_base(train, val, n_samples=10):
    rng = np.random.default_rng(config.SEED)
    out = np.zeros((n_samples, len(val), 15))
    for style in val["style"].unique():
        palettes = train.loc[train["style"] == style, config.COLOR_COLS].to_numpy()
        rows = np.where(val["style"].to_numpy() == style)[0]
        draw = rng.integers(0, len(palettes), size=(n_samples, len(rows)))
        out[:, rows] = palettes[draw]
    return out


def random_base(train, val):
    rng = np.random.default_rng(config.SEED)
    idx = rng.integers(0, len(train), size=len(val))
    return train[config.COLOR_COLS].to_numpy()[idx]

