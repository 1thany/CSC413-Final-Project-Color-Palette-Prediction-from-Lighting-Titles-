from pathlib import Path

# Folders
ROOT = Path(__file__).resolve().parent          # project_v2
DATA = ROOT / "data"                             # my processed files
RESULTS = ROOT / "results"                       # scores, logs, figures

# Raw inputs (read only, never modified)
WIKIART = Path(r"D:\Download\WikiArt")
SHARDS = sorted((WIKIART / "hf_cache" / "hub" / "datasets--Artificio--WikiArt"
                 / "snapshots" / "b9190341f1939b12ce99c0b3120590e9d24033dc" / "data").glob("*.parquet"))
GLOVE_DIR = Path(r"D:\UOFT\CSC\CSC413\project\data\external\glove")

DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# Settings
SEED = 0
K = 5
# palette colour columns in reshape order: L0, a0, b0, L1, a1, b1, ...
COLOR_COLS = [f"{ch}{i}" for i in range(K) for ch in ["L", "a", "b"]]
SPLIT_RATIO = [0.8, 0.1, 0.1]

CROP = 0.05

# RQ1
TAIL = 0.25

# Lighting keywords (whole-word, case-insensitive match on titles)
TIME_WORDS = ["sunset", "sunrise", "dawn", "dusk", "evening", "morning", "night", "moonlight", "twilight"]
WEATHER_WORDS = ["snow", "fog", "mist", "rain", "storm"]
SEASON_WORDS = ["winter", "summer", "autumn", "spring"]

# loss calc
BINS = 16
SIGMA = 5

# grid range: train colours, 0.5-99.5 percentiles per axis (explore.ipynb floor check)
LAB_LO = [3.29958937, -18.04480992, -25.45855548]   # L, a, b
LAB_HI = [96.74243775, 42.60001451, 55.82640716]

# encoder
STYLE_DIM = 32
COL_DIM = 64

# train
BATCH = 64
# final model = sweep winner (results/sweep.csv): lowest best val loss, frozen GloVe
HIDDEN = 128
EPOCHS = 20
LR = 4e-3
DROPOUT = 0.5
WD = 1e-4
PATIENCE = 3

# word embeddings: False = frozen GloVe (final model), True = learned from scratch (comparison run)
SCRATCH = False

RUN = "sw_h128_d0.5_lr0.004_s0"
# RUN = "scratch_h128_d0.5_lr0.004_s0"
LOG_PATH = RESULTS / f"train_log_{RUN}.csv" # one row per epoch
CKPT_PATH = RESULTS / f"best_{RUN}.pt" # best checkpoint by val loss