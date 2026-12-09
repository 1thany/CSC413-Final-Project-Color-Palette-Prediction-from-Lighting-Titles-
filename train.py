import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
import text
import targets
import model
import csv


def setup():
    works = pd.read_parquet(config.DATA / "works_filtered.parquet")
    pal = pd.read_parquet(config.DATA / "palettes.parquet")
    glove = np.load(config.DATA / "glove_matrix.npy")
    df = works.merge(pal, on="filename")

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]

    vocab = text.build_vocab(train["title"])

    style_ids = {}
    for s in sorted(train["style"].unique()):
        style_ids[s] = len(style_ids)

    ds_train = model.PaletteData(train, vocab, style_ids)
    ds_val = model.PaletteData(val, vocab, style_ids)
    dl_train = DataLoader(ds_train, batch_size=config.BATCH, shuffle=True, collate_fn=model.collate)
    dl_val =  DataLoader(ds_val, batch_size=config.BATCH, shuffle=False, collate_fn=model.collate)

    enc = model.Encoder(glove, len(style_ids), config.HIDDEN, scratch=config.SCRATCH)
    dec = model.Decoder(config.HIDDEN)
    return dl_train, dl_val, enc, dec, vocab, style_ids


def one_epoch(dl, enc, dec, opt, device, is_train):
    if is_train:
        enc.train()
        dec.train()
    else:
        enc.eval()
        dec.eval()
    
    losses = []
    with torch.set_grad_enabled(is_train):
        for t, l, s, c, col in dl:
            t = t.to(device)
            s = s.to(device)
            c = c.to(device)
            
            start = torch.full((c.shape[0], 1), config.BINS ** 3).to(device)
            prev = torch.cat([start, c[:, :-1]], dim=1)
            
            soft = targets.apply_soft_labels(col.reshape(-1, 3).numpy())
            soft = torch.from_numpy(soft).float().reshape(-1, 5, config.BINS ** 3).to(device)
            
            scores = dec(enc(t,l,s), prev)
            loss = model.soft_ce(scores, soft)
            
            if is_train:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0)
                opt.step()
            losses.append(loss.item())
            
    return np.mean(losses)


def log_epoch(row):
    new = not config.LOG_PATH.exists()
    with open(config.LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["epoch", "train_loss", "val_loss", "seconds"])
        w.writerow(row)


def main():
    torch.manual_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dl_train, dl_val, enc, dec, vocab, style_ids = setup()
    enc.to(device)
    dec.to(device)
    config.LOG_PATH.unlink(missing_ok=True)
    
    best = {"loss": float("inf")}
    count = 0
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=config.LR, weight_decay=config.WD)
    for ep in range(config.EPOCHS):
        t0 = time.time()
        train_loss = one_epoch(dl_train, enc, dec, opt, device, is_train=True)
        val_loss = one_epoch(dl_val, enc, dec, opt, device, is_train=False)
        print(ep, "train loss: ", round(train_loss, 3), "val loss: ", round(val_loss, 3), f"{time.time() - t0:.0f}s")
        log_epoch([ep, train_loss, val_loss, time.time() - t0])
        
        if val_loss < best["loss"]:
            count = 0
            best["loss"] = val_loss
            best["enc"] = enc.state_dict()
            best["dec"] = dec.state_dict()
            best["style_ids"] = style_ids
            best["vocab"] = vocab
            best["epoch"] = ep
            torch.save(best, config.CKPT_PATH)
        else:
            count += 1
            if count >= config.PATIENCE:
                print("early stop at epoch: ", ep)
                break
    
    return best


if __name__ == "__main__":
    main()