import re
import config

import numpy as np


def tokenize(title):
    return re.findall(r"[^\W\d_]+", title.lower())
    

def build_vocab(titles):
    vocab = {"<pad>": 0, "<unk>": 1}
    for title in titles:
        for w in tokenize(title):
            if w not in vocab:
                vocab[w] = len(vocab)
    return vocab


def encode(title, vocab):
    return [vocab.get(w, 1) for w in tokenize(title)]


def glove_matrix(vocab):
    f = open(config.GLOVE_DIR / "glove.6B.300d.txt", encoding="utf8")
    m = np.random.default_rng(config.SEED).normal(0, 0.1, size=(len(vocab), 300))
    m[0] = 0
    i = 0
    for line in f:
        parts = line.rstrip().split(" ")
        if parts[0] not in vocab:
            continue
        word = parts[0]
        vec = np.array(parts[1:], dtype=np.float32)
        i += 1
        m[vocab[word]] = vec
    print(i / len(vocab))
    return m