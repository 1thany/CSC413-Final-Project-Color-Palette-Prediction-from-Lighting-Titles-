import torch
import config
import text
import targets

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from torch.nn.utils.rnn import pack_padded_sequence


class PaletteData(Dataset):
    def __init__(self, df, vocab, styles):
        self.df = df
        self.vocab = vocab
        self.styles = df["style"].map(styles).to_numpy()
        
        self.encoded = []
        for title in df["title"]:
            self.encoded.append(text.encode(title, self.vocab))
            
        self.colors = df[config.COLOR_COLS].to_numpy()
        self.colors = self.colors.reshape(-1, 5, 3)
        
        flat = self.colors.reshape(-1, 3)
        idx = targets.bin_indices(flat)
        self.classes = targets.to_class(idx)
        self.classes = self.classes.reshape(-1,5)
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, key):
        return torch.tensor(self.encoded[key]), torch.tensor(self.styles[key]), \
                torch.tensor(self.classes[key]), torch.tensor(self.colors[key], dtype=torch.float32)


class Encoder(nn.Module):
    def __init__(self, glove, n_styles, hidden, scratch=False):
        super().__init__()
        self.glove = glove
        self.n_styles = n_styles
        self.hidden = hidden
        
        if scratch:
            self.emb = nn.Embedding(self.glove.shape[0], self.glove.shape[1], padding_idx=0)
        else:
            self.emb = nn.Embedding.from_pretrained(torch.tensor(self.glove).float(), freeze=True, padding_idx=0)
        self.gru = nn.GRU(self.glove.shape[1], self.hidden, batch_first=True)
        self.drop = nn.Dropout(config.DROPOUT)
        
        self.style_emb = nn.Embedding(self.n_styles, config.STYLE_DIM)
        self.combine = nn.Linear(self.hidden + config.STYLE_DIM, self.hidden) 
        
        
        
    def forward(self, titles, lengths, styles):
        packed = pack_padded_sequence(self.emb(titles), lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, h = self.gru(packed)
        title_vec = h[-1]
        style_vec = self.style_emb(styles)
        
        both = torch.cat([title_vec, style_vec], dim=1)
        out = torch.tanh(self.combine(both))
        out = self.drop(out)
        return out


class Decoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        n_classes = config.BINS ** 3
        self.col_emb = nn.Embedding(n_classes + 1, config.COL_DIM)
        self.gru = nn.GRU(config.COL_DIM, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_classes)
        self.drop = nn.Dropout(config.DROPOUT)
        
    def forward(self, h0, prev):
        col_vec = self.col_emb(prev)
        outputs, h = self.gru(col_vec, h0.unsqueeze(0))
        outputs = self.drop(outputs)
        return self.out(outputs)
        


def collate(batch):
    titles, styles, classes, colors = zip(*batch)
    lengths = torch.tensor([len(t) for t in titles])
    titles = pad_sequence(titles, batch_first=True, padding_value=0)
    return titles, lengths, torch.stack(styles), torch.stack(classes), torch.stack(colors)


def soft_ce(scores, soft):
    logp = F.log_softmax(scores, dim=-1)
    loss = -(soft *logp).sum(dim=-1)
    return loss.mean()


def sample(enc, dec, t, l, s, temp):
    with torch.no_grad():
        h = enc(t, l, s)
        start = torch.full((t.shape[0], 1), config.BINS ** 3, device=t.device)
        prev = start
        
        for step in range(config.K):
            scores = dec(h, prev)
            last = scores[:, -1, :]
            probs = torch.softmax(last / temp, dim=1)
            pick = torch.multinomial(probs, 1)
            prev = torch.cat([prev, pick], dim=1)
    return prev[:, 1:]

