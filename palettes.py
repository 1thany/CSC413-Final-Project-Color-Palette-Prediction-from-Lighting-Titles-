import config
import io

import numpy as np
import pandas as pd
from PIL import Image

from skimage.color import rgb2lab
from sklearn.cluster import KMeans
from tqdm import tqdm


def resize_raw(raw):
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    c = config.CROP
    
    l = int(c*w)
    t = int(c*h)
    r = w - l
    d = h - t
    cropped = img.crop((l, t, r, d)) # cropped 5% from each edge
    c_w, c_h = cropped.size
    
    scale = 128 / max(c_w, c_h)
    new_size = (round(c_w*scale), round(c_h*scale))
    small = cropped.resize(new_size, Image.LANCZOS)
    
    arr = np.asarray(small)
    return arr


def extract_palette(arr):
    lab = rgb2lab(arr)
    lab_m = lab.reshape(-1, 3)
    km = KMeans(n_clusters=config.K, n_init=3, random_state=config.SEED).fit(lab_m)

    shares = np.bincount(km.labels_, minlength=config.K) / len(lab_m)
    order = np.argsort(km.cluster_centers_[:, 0])   # sort by column 0 = L* (darkest first)
    
    d = {}
    d["centers"] = km.cluster_centers_[order]
    d["shares"] = shares[order]
    
    lo, hi = np.quantile(lab_m[:, 0], [config.TAIL, 1 - config.TAIL])
    shadow = lab_m[:, 0] <= lo
    light = lab_m[:, 0] >= hi
    dark = lab_m[shadow].mean(axis=0)
    bright = lab_m[light].mean(axis=0)
    
    row = {}
    for i in range(len(d["centers"])):
        row[f"L{i}"] = d["centers"][i, 0]       # f"L{i}" -> "L0", "L1", "L2"
        row[f"a{i}"] = d["centers"][i, 1]
        row[f"b{i}"] = d["centers"][i, 2]
        row[f"share{i}"] = d["shares"][i]

    for name, value in zip(["L", "a", "b"], dark):
        row[f"dark_{name}"] = value        # "dark_L", "dark_a", "dark_b"
    for name, value in zip(["L", "a", "b"], bright):
        row[f"light_{name}"] = value        # "light_L", "light_a", "light_b"
        
    return row


def run_all(limit=None):
    works = pd.read_parquet(config.DATA / "works_filtered.parquet")
    keep = set(works["filename"])
    rows = []
    bad = []
    for i in range(4):
        print(f"shard {i + 1}/4: loading...", flush=True)
        shard = pd.read_parquet(config.SHARDS[i], columns=["filename", "image"])
        shard = shard[shard["filename"].isin(keep)]
        if limit is not None:
            shard = shard.head(limit)
        pairs = zip(shard["filename"], shard["image"])
        for (filename, image) in tqdm(pairs, total=len(shard), desc=f"shard {i + 1}/4"):
            try:
                arr = resize_raw(image["bytes"])
                row = extract_palette(arr)
                row["filename"] = filename
                rows.append(row)
            except Exception as e:
                bad.append((filename, repr(e)))

    print(f"done: {len(rows)} palettes, {len(bad)} failed (of {len(keep)} works kept)")
    if bad:
        name = "palettes_limit_failed.csv" if limit is not None else "palettes_failed.csv"
        pd.DataFrame(bad, columns=["filename", "error"]).to_csv(config.DATA / name, index=False)
        print(f"failures listed in data/{name}")

    if limit is not None:
        pd.DataFrame(rows).to_parquet(config.DATA / "palettes_limit.parquet", index=False)
        return
    pd.DataFrame(rows).to_parquet(config.DATA / "palettes.parquet", index=False)
    return 


if __name__ == "__main__":   # True only when run directly: python thisfile.py
    run_all()