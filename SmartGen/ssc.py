from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F


def compose_ssc_input(originals, augmented=(), *, mode="I"):
    if mode not in {"I", "I+J"}:
        raise ValueError("this augmentation-only protocol supports I or I+J, not regeneration")
    rows = list(originals)
    if any(r["origin"] != "I" for r in rows):
        raise ValueError("original SSC input must contain only real I records")
    if mode == "I+J":
        parents = {r["id"] for r in rows}
        for r in augmented:
            if r["origin"] != "J" or r["parent_id"] not in parents:
                raise ValueError("augmentation must reference a real source parent")
            rows.append(r)
    return rows


@torch.no_grad()
def compress_prefix(records, model, vocab_size, threshold, budget, *, batch_size=128):
    if budget <= 0:
        return [], {"scanned": 0, "eligible": len(records), "retained": 0}
    model.eval()
    device = next(model.parameters()).device
    selected, representations, scanned = [], [], 0
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        for r in batch:
            if not r["row"] or len(r["row"]) % 4 or len(r["row"]) > 40:
                raise ValueError("SSC requires complete quadruples of at most ten events")
        source = torch.full((len(batch), 40), vocab_size - 1, dtype=torch.long, device=device)
        for i, r in enumerate(batch):
            source[i, :len(r["row"])] = torch.tensor(r["row"], device=device)
        memory = model(source, src_key_padding_mask=source.eq(vocab_size - 1))
        vectors = F.normalize(memory.flatten(1), dim=1)
        for r, vector in zip(batch, vectors):
            scanned += 1
            if representations and bool((torch.stack(representations) @ vector > threshold).any()):
                continue
            selected.append(r)
            representations.append(vector)
            if len(selected) >= budget:
                return selected, {"scanned": scanned, "eligible": len(records), "retained": len(selected)}
    return selected, {"scanned": scanned, "eligible": len(records), "retained": len(selected)}


class TransformerAutoencoder(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_encoder_layers=2, num_decoder_layers=2):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)

        self.output_layer = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, src_key_padding_mask=None):
        src_emb = self.embedding(src)
        memory = self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        return memory
