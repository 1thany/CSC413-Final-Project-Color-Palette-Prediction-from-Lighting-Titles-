import config

import pandas as pd
import numpy as np


def color_stats(df):
    out = df.loc[:, "dark_L":"light_b"].copy()
    out["dark_C"] = np.sqrt(out["dark_a"]**2 + out["dark_b"]**2)
    out["light_C"] = np.sqrt(out["light_a"]**2 + out["light_b"]**2)
    return out


def style_residuals(df, stats):
    style_mean = stats.groupby(df["style"]).transform("mean")
    return stats - style_mean


def style_genre_residuals(df, stats):
    style_genre_mean = stats.groupby([df["style"], df["genre"]]).transform("mean")
    return stats - style_genre_mean


def word_flags(df, words):
    flags = {}
    for word in words:
        flags[word] = df["title"].str.contains(rf"\b{word}\b", case=False)
    return pd.DataFrame(flags)
    

def word_shifts(resid, flags):
    rows = []
    for word in flags.columns:
        sub = resid[flags[word]]
        n = len(sub)
        d = {"word": word, "n": n}
        for c in resid.columns:
            d[c] = sub[c].mean()
            d[c + "_se"] = sub[c].std() / np.sqrt(n)
        rows.append(d)
    return pd.DataFrame(rows)