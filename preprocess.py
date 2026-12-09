import config
import re
import numpy as np
import pandas as pd


def load_works():
    parts = []
    for i in range(4):
        parts.append(pd.read_parquet(config.SHARDS[i], columns=["title", "date", "style", "artist", "filename"]))
    df = pd.concat(parts, ignore_index=True)
    df["style"] = df["style"].fillna("unknown")
    df.to_parquet(config.DATA / "works.parquet", index=False)
    return df


def filter_works(df):
    df = df.copy()
    n_start = len(df)

    # dates -> years
    df["date"] = df["date"].replace("None", pd.NA)
    df["year"] = pd.to_numeric(df["date"], errors="coerce").astype("Int64")
    failed = df["year"].isna() & df["date"].notna()
    recovered = df.loc[failed, "date"].str.extract(r"(\d{4})")[0]
    df.loc[failed, "year"] = pd.to_numeric(recovered)

    n_nodate = df["year"].isna().sum()
    df = df[df["year"].notna()]
    df = df[df["year"] < 1900]
    df = df.reset_index(drop=True)

    print(f"start:          {n_start}")
    print(f"no year:        {n_nodate}")
    print(f"before 1900:    {len(df)}")
    return df


def split_works(df):
    df = df.copy()
    clean_title = df["title"].str.lower().str.replace(r"\(detail\)", "", regex=True).str.strip()
    df["group"] = df["artist"].str.lower() + " | " + clean_title
    keys = df["group"].unique()
    keys = np.random.default_rng(config.SEED).permutation(keys)

    n = len(keys)
    a = int(config.SPLIT_RATIO[0] * n)
    b = a + int(config.SPLIT_RATIO[1] * n)

    d = {}
    for i, key in enumerate(keys):
        if i < a:
            d[key] = "train"
        elif i < b:
            d[key] = "val"
        else:
            d[key] = "test"
    df["split"] = df["group"].map(d)
    return df


def get_lighting(df):
    df = df.copy()
    
    time_pat = r"\b(?:" + "|".join(config.TIME_WORDS) + r")\b"
    weather_pat = r"\b(?:" + "|".join(config.WEATHER_WORDS) + r")\b"
    season_pat = r"\b(?:" + "|".join(config.SEASON_WORDS) + r")\b"
    
    df["has_time"] = df["title"].str.contains(time_pat, case=False)
    df["has_weather"] = df["title"].str.contains(weather_pat, case=False)
    df["has_season"] = df["title"].str.contains(season_pat, case=False)
    df["has_lighting"] = df["has_time"] | df["has_weather"] | df["has_season"]
    return df