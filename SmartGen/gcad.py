from __future__ import annotations

import hashlib
import json
import math
import pickle
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import dictionary

DEFAULT_SPARSITY_H = 0.50
METHOD_NAME = "GCAD lagged directional dependencies"


class MixerBlock(nn.Module):
    """A small TSMixer-style block over behavior positions and action channels."""

    def __init__(self, history: int, action_count: int, hidden_size: int):
        super().__init__()
        self.temporal_norm = nn.LayerNorm(action_count)
        self.temporal_mlp = nn.Sequential(
            nn.Linear(history, history),
            nn.ReLU(),
            nn.Linear(history, history),
        )
        self.feature_norm = nn.LayerNorm(action_count)
        self.feature_mlp = nn.Sequential(
            nn.Linear(action_count, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, histories):
        temporal = self.temporal_norm(histories).transpose(1, 2)
        histories = histories + self.temporal_mlp(temporal).transpose(1, 2)
        return histories + self.feature_mlp(self.feature_norm(histories))


class ActionPredictor(nn.Module):
    """Predict every next-action channel from a multichannel history window."""

    def __init__(
        self,
        history: int,
        action_count: int,
        hidden_size: int = 64,
        mixer_blocks: int = 2,
    ):
        super().__init__()
        self.blocks = nn.Sequential(
            *(MixerBlock(history, action_count, hidden_size) for _ in range(mixer_blocks))
        )
        self.output = nn.Sequential(
            nn.Flatten(),
            nn.Linear(history * action_count, action_count),
            nn.Sigmoid(),
        )

    def forward(self, histories):
        return self.output(self.blocks(histories))


def decode_normal_sequences(raw_sequences, dataset: str):
    if dataset not in {"fr", "sp", "us"}:
        raise ValueError("GCAD supports the fr, sp, and us datasets")

    devices = getattr(dictionary, f"{dataset}_devices_dict")
    actions = getattr(dictionary, f"{dataset}_actions")
    id_to_device = {value: key for key, value in devices.items()}
    id_to_action = {value: key for key, value in actions.items()}
    sequences = []

    for raw_sequence in raw_sequences:
        sequence = []
        for offset in range(0, len(raw_sequence) - 3, 4):
            device = id_to_device.get(int(raw_sequence[offset + 2]))
            action = id_to_action.get(int(raw_sequence[offset + 3]))
            if (
                device
                and action
                and device != "None"
                and not action.startswith("None:")
                and action.startswith(f"{device}:")
            ):
                sequence.append(action)
        if sequence:
            sequences.append(sequence)
    return sequences


def build_prediction_windows(sequences, history: int, vocabulary=None):
    """Encode event positions as one-hot multichannel input and target tensors."""
    if history < 1:
        raise ValueError("history must be at least 1")
    if vocabulary is None:
        vocabulary = sorted({action for sequence in sequences for action in sequence})
    else:
        vocabulary = list(vocabulary)
    if not vocabulary:
        raise ValueError("normal behavior data has no valid actions")

    action_to_index = {action: index for index, action in enumerate(vocabulary)}
    histories = []
    targets = []
    for sequence in sequences:
        encoded = [action_to_index[action] for action in sequence if action in action_to_index]
        for target_position in range(history, len(encoded)):
            histories.append(encoded[target_position - history : target_position])
            targets.append(encoded[target_position])

    if not histories:
        raise ValueError("normal behavior data does not contain enough events for GCAD windows")
    history_indices = np.asarray(histories, dtype=np.int64)
    action_count = len(vocabulary)
    one_hot_histories = np.eye(action_count, dtype=np.float32)[history_indices]
    one_hot_targets = np.eye(action_count, dtype=np.float32)[np.asarray(targets, dtype=np.int64)]
    return one_hot_histories, one_hot_targets, vocabulary


def _window_count(sequence, history):
    return max(0, len(sequence) - history)


def split_train_validation_sequences(sequences, history: int, validation_ratio: float, seed: int):
    """Hold out complete sequences; use a chronological tail only for a single sequence."""
    usable = [sequence for sequence in sequences if len(sequence) > history]
    if not usable:
        raise ValueError("normal behavior data does not contain usable GCAD sequences")

    vocabulary = sorted({action for sequence in usable for action in sequence})
    if len(usable) == 1:
        histories, targets, _ = build_prediction_windows(usable, history, vocabulary)
        validation_count = max(1, int(round(len(histories) * validation_ratio)))
        validation_count = min(validation_count, len(histories) - 1)
        return (
            histories[:-validation_count],
            targets[:-validation_count],
            histories[-validation_count:],
            targets[-validation_count:],
            vocabulary,
            "chronological_window_tail",
        )

    indices = list(range(len(usable)))
    random.Random(seed).shuffle(indices)
    target_validation_windows = max(
        1,
        int(round(sum(_window_count(sequence, history) for sequence in usable) * validation_ratio)),
    )
    validation_indices = []
    validation_windows = 0
    while len(indices) > 1 and validation_windows < target_validation_windows:
        index = indices.pop()
        validation_indices.append(index)
        validation_windows += _window_count(usable[index], history)

    training_sequences = [usable[index] for index in indices]
    validation_sequences = [usable[index] for index in validation_indices]
    train_histories, train_targets, _ = build_prediction_windows(
        training_sequences, history, vocabulary
    )
    validation_histories, validation_targets, _ = build_prediction_windows(
        validation_sequences, history, vocabulary
    )
    return (
        train_histories,
        train_targets,
        validation_histories,
        validation_targets,
        vocabulary,
        "sequence_holdout",
    )


def train_predictor(
    train_histories,
    train_targets,
    validation_histories,
    validation_targets,
    *,
    history: int,
    action_count: int,
    epochs: int,
    seed: int,
    batch_size: int = 128,
    patience: int = 8,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = ActionPredictor(history, action_count)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_histories), torch.from_numpy(train_targets)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_x = torch.from_numpy(validation_histories)
    validation_y = torch.from_numpy(validation_targets)
    best_state = None
    best_loss = math.inf
    epochs_without_improvement = 0
    epochs_trained = 0

    for epoch in range(epochs):
        model.train()
        for batch_histories, batch_targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch_histories), batch_targets)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = nn.functional.mse_loss(model(validation_x), validation_y).item()
        epochs_trained = epoch + 1
        if validation_loss < best_loss - 1e-7:
            best_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("GCAD predictor did not produce a finite validation loss")
    model.load_state_dict(best_state)
    model.eval()

    prevalence = torch.from_numpy(train_targets.mean(axis=0, keepdims=True))
    baseline = prevalence.expand(len(validation_targets), -1)
    baseline_loss = nn.functional.mse_loss(baseline, validation_y).item()
    return model, {
        "validation_mse": best_loss,
        "baseline_mse": baseline_loss,
        "relative_improvement": (baseline_loss - best_loss) / max(baseline_loss, 1e-12),
        "epochs_trained": epochs_trained,
    }


def discover_gradient_influences(model, histories, targets, batch_size: int = 64):
    """Build the complete source x target x lag tensor from channel-wise squared errors."""
    action_count = histories.shape[2]
    history = histories.shape[1]
    totals = np.zeros((action_count, action_count, history), dtype=np.float64)

    def predict_single(sample):
        return model(sample.unsqueeze(0)).squeeze(0)

    jacobian = torch.func.jacrev(predict_single)
    for start in range(0, len(histories), batch_size):
        batch_x = torch.from_numpy(histories[start : start + batch_size])
        batch_y = torch.from_numpy(targets[start : start + batch_size])
        with torch.no_grad():
            predictions = model(batch_x)
        output_jacobians = torch.func.vmap(jacobian)(batch_x)
        error_scale = 2.0 * (predictions - batch_y)
        loss_gradients = (
            error_scale[:, :, None, None] * output_jacobians
        ).abs()
        # batch,target,lag_position,source -> source,target,lag (1 is nearest)
        totals += (
            loss_gradients.sum(dim=0)
            .permute(2, 0, 1)
            .flip(dims=(2,))
            .detach()
            .numpy()
        )

    return totals / len(histories)


def sparsify_directional_graph(influences, vocabulary, h=DEFAULT_SPARSITY_H):
    """Sum absolute gradients over lags, cancel symmetry, threshold once.

    h is relative to the largest off-diagonal influence BEFORE cancellation.
    Keep self effects in the matrix, but only emit cross-action hints.
    """
    if not 0 <= h <= 1:
        raise ValueError("GCAD h must be in [0, 1]")
    values = np.asarray(influences, dtype=np.float64)
    n = len(vocabulary)
    if values.ndim != 3 or values.shape[:2] != (n, n) or not values.shape[2]:
        raise ValueError("Expected a source x target x lag tensor")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Absolute gradients must be finite and non-negative")
    integrated = values.sum(axis=2)
    off = ~np.eye(n, dtype=bool)
    scale = float(integrated[off].max(initial=0.0))
    graph = np.maximum(integrated - integrated.T, 0.0)
    np.fill_diagonal(graph, integrated.diagonal())
    graph[graph < h * scale] = 0.0
    edges = [
        dict(source_action=vocabulary[i], target_action=vocabulary[j],
             typical_lag=int(values[i, j].argmax()) + 1,
             strength=float(graph[i, j] / scale))
        for i, j in zip(*np.nonzero(off & (graph > 0)))
    ]
    edges.sort(key=lambda e: (-e["strength"], e["source_action"], e["target_action"]))
    return edges, graph, scale


def _file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_fingerprint(source_hash, dataset, config):
    payload = json.dumps(
        {
            "method": METHOD_NAME,
            "source_sha256": source_hash,
            "dataset": dataset,
            "config": config,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_directional_relationships(
    source_path: str | Path,
    dataset: str,
    output_path: str | Path,
    *,
    history: int = 4,
    epochs: int = 50,
    seed: int = 2024,
    h: float = DEFAULT_SPARSITY_H,
    split_seed: int = 2024,
    validation_ratio: float = 0.2,
    min_total_windows: int = 30,
    min_validation_windows: int = 8,
    force: bool = False,
):
    """Extract, validate, freeze, and reuse GCAD generation hints."""
    source_path = Path(source_path)
    output_path = Path(output_path)
    if not 0 <= h <= 1 or history < 1 or epochs < 1:
        raise ValueError("Expected h in [0, 1], positive history and epochs")
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Source and GCAD artifact must be different files")
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")

    config = {
        "requested_history": history,
        "epochs": epochs,
        "seed": seed,
        "h": h,
        "split_seed": split_seed,
        "validation_ratio": validation_ratio,
        "min_total_windows": min_total_windows,
        "min_validation_windows": min_validation_windows,
    }
    source_hash = _file_sha256(source_path)
    fingerprint = _artifact_fingerprint(source_hash, dataset, config)
    if output_path.exists():
        cached = json.loads(output_path.read_text(encoding="utf-8"))
        if cached.get("artifact_fingerprint") == fingerprint:
            if not force:
                return cached
        elif not force:
            raise ValueError("GCAD source or parameters changed; use a fresh output path")

    with source_path.open("rb") as handle:
        raw_sequences = pickle.load(handle)
    sequences = decode_normal_sequences(raw_sequences, dataset)

    prepared = None
    history_diagnostics = []
    for effective_history in range(history, 0, -1):
        total_windows = sum(_window_count(sequence, effective_history) for sequence in sequences)
        diagnostic = {"history": effective_history, "total_windows": total_windows}
        if total_windows < min_total_windows:
            diagnostic["accepted"] = False
            diagnostic["reason"] = "insufficient_total_windows"
            history_diagnostics.append(diagnostic)
            continue
        try:
            split = split_train_validation_sequences(
                sequences, effective_history, validation_ratio, split_seed
            )
        except ValueError:
            diagnostic["accepted"] = False
            diagnostic["reason"] = "unable_to_create_holdout"
            history_diagnostics.append(diagnostic)
            continue
        train_x, train_y, validation_x, validation_y, vocabulary, split_method = split
        diagnostic.update(
            {
                "train_windows": len(train_x),
                "validation_windows": len(validation_x),
                "accepted": len(validation_x) >= min_validation_windows and len(train_x) >= 2,
            }
        )
        if not diagnostic["accepted"]:
            diagnostic["reason"] = "insufficient_holdout_windows"
            history_diagnostics.append(diagnostic)
            continue
        history_diagnostics.append(diagnostic)
        prepared = (
            effective_history,
            train_x,
            train_y,
            validation_x,
            validation_y,
            vocabulary,
            split_method,
        )
        break

    base_result = {
        "method": METHOD_NAME,
        "artifact_fingerprint": fingerprint,
        "source": {
            "path": str(source_path),
            "sha256": source_hash,
            "dataset": dataset,
        },
        "config": config,
        "lagged_behavior_relations": [],
    }

    if prepared is None:
        result = {
            **base_result,
            "status": "disabled",
            "disabled_reason": "insufficient_data_for_a_held_out_GCAD_extraction",
            "diagnostics": {"history_candidates": history_diagnostics},
        }
    else:
        (
            effective_history,
            train_x,
            train_y,
            validation_x,
            validation_y,
            vocabulary,
            split_method,
        ) = prepared
        model, metrics = train_predictor(
            train_x, train_y, validation_x, validation_y,
            history=effective_history, action_count=len(vocabulary), epochs=epochs, seed=seed,
        )
        influences = discover_gradient_influences(model, validation_x, validation_y)
        relationships, graph, scale = sparsify_directional_graph(influences, vocabulary, h)
        result = {
            **base_result,
            "status": "ready" if relationships else "empty",
            "effective_history": effective_history,
            "lag_unit": "subsequent_behavior_positions",
            "lagged_behavior_relations": relationships,
            "diagnostics": {
                "sequence_count": len(sequences),
                "vocabulary_size": len(vocabulary),
                "train_windows": len(train_x),
                "validation_windows": len(validation_x),
                "split_method": split_method,
                "history_candidates": history_diagnostics,
                "predictor": metrics,
                "scale": scale,
                "absolute_threshold": h * scale,
                "diagonal": dict(zip(vocabulary, graph.diagonal().tolist())),
            },
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result
