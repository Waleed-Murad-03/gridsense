"""Sequence-to-sequence load forecaster (LSTM or GRU) for all 12 feeders.

Encoder: reads the 168 past hours (10 features) plus a feeder embedding.
Decoder: steps through the 24 target hours with the known-future inputs
         (7 features), the load at the same hour yesterday and last week
         (taken from the past window), and the feeder embedding. It starts
         from the encoder's memory and outputs all 24 hours in one pass
         (direct: its own predictions are never fed back in).
"""
import torch
from torch import nn

N_FEEDERS = 12
LOAD = 0  # column of load_scaled in X_past


class Seq2SeqForecaster(nn.Module):
    def __init__(self, n_past=10, n_future=7, cell="lstm", hidden=64, layers=1,
                 dropout=0.1, emb_dim=8):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.embed = nn.Embedding(N_FEEDERS, emb_dim)
        drop = dropout if layers > 1 else 0.0
        self.encoder = rnn(n_past + emb_dim, hidden, layers, batch_first=True, dropout=drop)
        self.decoder = rnn(n_future + 2 + emb_dim, hidden, layers, batch_first=True, dropout=drop)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x_past, x_future, feeder):
        b, lp, _ = x_past.shape
        lf = x_future.shape[1]
        e = self.embed(feeder)                                   # (b, emb)
        enc_in = torch.cat([x_past, e[:, None, :].expand(b, lp, -1)], dim=2)
        _, state = self.encoder(enc_in)

        lag24 = x_past[:, lp - 24:lp - 24 + lf, LOAD:LOAD + 1]   # same hour yesterday
        lag168 = x_past[:, :lf, LOAD:LOAD + 1]                   # same hour last week
        dec_in = torch.cat([x_future, lag24, lag168, e[:, None, :].expand(b, lf, -1)], dim=2)
        out, _ = self.decoder(dec_in, state)
        return self.head(out).squeeze(-1)                        # (b, 24) scaled load
