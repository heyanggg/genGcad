"""Train or evaluate the device, time-slot and action reconstruction detector."""
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .models1 import TransformerAutoencoder


def encode(rows, field, padding):
    return torch.tensor([(row + [padding] * 40)[field:40:4] for row in rows], dtype=torch.long)


def fit(model, inputs, orders, det, pad, device):
    opt = torch.optim.Adam(model.parameters(), lr=det["learning_rate"], weight_decay=det["weight_decay"])
    if det["shuffle"] != bool(orders) or (orders and len(orders) != det["epochs"]):
        raise ValueError("Training order mismatch")
    model.train()
    for epoch in range(det["epochs"]):
        sampler = orders[epoch] if orders else None
        if sampler and sorted(sampler) != list(range(len(inputs))):
            raise ValueError("Bad training order")
        for x in DataLoader(inputs, batch_size=det["batch_size"], sampler=sampler):
            x = x.to(device)
            valid = x.ne(pad)
            logits = model(x, src_key_padding_mask=~valid)
            ce = torch.nn.functional.cross_entropy(logits.reshape(-1, pad + 1), x.flatten(), reduction="none")
            loss = (ce.view_as(x) * valid).sum() / valid.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()


def evaluate(train, cal, test, cfg, orders, checkpoint, retrain, device):
    det = cfg["detector"]
    seed = det["seed"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    vocab = {"SP": 235, "US": 269, "FR": 223}[cfg["scenario"][:2]]
    pad = vocab - 1
    field = {"hour": 1, "device": 2, "action": 3}[det["input_feature"]]
    model = TransformerAutoencoder(vocab).to(device)
    if retrain:
        fit(model, encode(train, field, pad), orders, det, pad, device)
        torch.save(model.state_dict(), checkpoint)
    else:
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    inputs, inverse = torch.unique(encode(cal + test, field, pad), dim=0, return_inverse=True)
    scores = []
    # Use the same single-sequence forward path for calibration and evaluation.
    with torch.enable_grad():
        for row in inputs:
            src = row.unsqueeze(0).to(device)
            valid = src.ne(pad)
            logits = model(src, src_key_padding_mask=~valid)
            losses = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab), src.flatten(), reduction="none")
            scores.append(float((losses.view_as(src) * valid).sum() / valid.sum()))
    values = np.asarray(scores, dtype=np.float64)[inverse.numpy()]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite reconstruction loss")
    return values[:len(cal)], values[len(cal):]
