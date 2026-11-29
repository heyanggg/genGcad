import argparse
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import optim
from torch.utils.data import DataLoader

try:
    from .models1 import (
        TransformerAutoencoder,
        TimeSeriesDataset1,
        TimeSeriesDataset2,
        TimeSeriesDataset3,
        TimeSeriesDataset4,
    )
except ImportError:
    from models1 import (
        TransformerAutoencoder,
        TimeSeriesDataset1,
        TimeSeriesDataset2,
        TimeSeriesDataset3,
        TimeSeriesDataset4,
    )

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab_dic = {"an": 141, "fr": 223, "us": 269, "sp": 235}


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def pad(vocab_size, sequences):
    for i in range(len(sequences)):
        if len(sequences[i]) < 40:
            sequences[i].extend([vocab_size - 1] * (40 - len(sequences[i])))
        elif len(sequences[i]) > 40:
            sequences[i] = sequences[i][:40]
    return sequences


def split_random(data_file, train_file, vld_file, split_ratio=0.8, seed=2024):
    with open(data_file, 'rb') as file:
        data = pickle.load(file)
    random.seed(seed)
    split_index = int(len(data) * split_ratio)
    random.shuffle(data)
    dataset_1 = data[:split_index]
    dataset_2 = data[split_index:]
    with open(train_file, 'wb') as f3:
        pickle.dump(dataset_1, f3)
    with open(vld_file, 'wb') as f3:
        pickle.dump(dataset_2, f3)
    return dataset_1, dataset_2


def get_args_parser():
    parser = argparse.ArgumentParser('MAE pre-training', add_help=False)
    parser.add_argument('--epochs', default=15, type=int)
    parser.add_argument('--model', default='TransformerAutoencoder', type=str, metavar='MODEL',
                        help='Name of model to train: Autoencoder/GRUAutoencoder/TransformerAutoencoder/MaskedAutoencoder')
    parser.add_argument('--dataset', default='fr', type=str, metavar='MODEL',
                        help='Name of dataset to train: an/fr/us/sp')
    parser.add_argument('--mask_strategy', default='top_k_loss', type=str, metavar='MODEL',
                        help='Mask strategy:random/top_k_loss/loss_guided')
    return parser


def _dataset_type(new_env, input_view='legacy', seq_len=None):
    """Opt-in MT interface control; network/loss and legacy defaults unchanged."""
    if input_view not in ('legacy', 'full_quadruple'):
        raise ValueError('unknown input_view')
    if input_view == 'full_quadruple':
        if new_env != 'multiple' or seq_len not in (None, 40):
            raise ValueError('full_quadruple requires multiple environment and sequence length40')
        return TimeSeriesDataset1
    return {'spring': TimeSeriesDataset2, 'night': TimeSeriesDataset3,
            'multiple': TimeSeriesDataset4}.get(new_env)


def make_data(new_env, vocab_size, data_file='reduced_flattened_useful_us_trn_instance_10.pkl', batch_size=32,
              input_view='legacy'):
    with open(data_file, 'rb') as file:
        sequences = pickle.load(file)
    data = pad(vocab_size, sequences)
    data = np.array(data)
    dataset_type = _dataset_type(new_env, input_view)
    dataset = dataset_type(vocab_size, data) if dataset_type is not None else None

    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return data_loader


def train(new_env, vocab_size, epochs, train_file, model_name, seq_len, input_view='legacy'):
    _dataset_type(new_env, input_view, seq_len)
    model = TransformerAutoencoder(vocab_size=vocab_size, d_model=512, nhead=8, num_encoder_layers=2,
                                   num_decoder_layers=2)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    num_epochs = epochs
    view_kwargs = {'input_view': input_view} if input_view != 'legacy' else {}
    train_loader = make_data(new_env, vocab_size, data_file=train_file, **view_kwargs)

    for epoch in range(num_epochs):
        total_loss = 0
        for batch in train_loader:
            src, padding_mask, mask_v = batch
            src = src.to(device)
            mask_v = mask_v.to(device)
            padding_mask = padding_mask.to(device)

            output = model(src, src_key_padding_mask=padding_mask)
            src = src.to(device).long()

            loss = criterion(output.view(-1, vocab_size), src.view(-1))
            loss = loss.reshape(-1, seq_len) * mask_v
            loss = torch.sum(loss) / torch.sum(mask_v)
            total_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        torch.save(model.state_dict(), model_name)
        avg_loss = total_loss / len(train_loader)
        print(
            f"Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {avg_loss:.4f}")

    print('Finished Training')


def find_threshold(
    new_env,
    vocab_size,
    vld_file,
    model_name,
    seq_len,
    percentage,
    scores_path=None,
    input_view='legacy',
):
    _dataset_type(new_env, input_view, seq_len)
    view_kwargs = {'input_view': input_view} if input_view != 'legacy' else {}
    val_loader = make_data(new_env, vocab_size, data_file=vld_file, batch_size=1, **view_kwargs)
    model = TransformerAutoencoder(vocab_size, d_model=512, nhead=8, num_encoder_layers=2, num_decoder_layers=2)
    criterion = nn.CrossEntropyLoss(reduction='none')
    model.load_state_dict(torch.load(model_name, map_location=device))
    model.eval()
    losses = []
    model.to(device)
    total_loss = 0
    for batch in val_loader:
        src, padding_mask, mask_v = batch
        src = src.to(device)
        mask_v = mask_v.to(device)
        padding_mask = padding_mask.to(device)

        output = model(src, src_key_padding_mask=padding_mask)
        src = src.to(device).long()

        loss = criterion(output.view(-1, vocab_size), src.view(-1))
        loss = loss.reshape(-1, seq_len) * mask_v
        loss = torch.sum(loss) / torch.sum(mask_v)
        losses.append(loss.item())
        total_loss += loss.item()
    avg_loss = total_loss / len(val_loader)
    print(f"Avg Loss (Validation Dataset): {avg_loss:.4f}")

    threshold = np.percentile(losses, percentage)
    print(f"Percentage:{percentage}% Threshold: {threshold}")
    if scores_path is not None:
        np.savez_compressed(
            scores_path,
            scores=np.asarray(losses, dtype=np.float64),
            percentile=np.asarray([percentage], dtype=np.float64),
            threshold=np.asarray([threshold], dtype=np.float64),
        )
    return threshold


def evaluate(
    new_env,
    vocab_size,
    test_file1,
    test_file3,
    model_name,
    seq_len,
    threshold,
    scores_path=None,
    detailed=False,
    input_view='legacy',
):
    dataset_type = _dataset_type(new_env, input_view, seq_len)
    with open(test_file1, 'rb') as file:
        input_train_attack1 = pickle.load(file)

    input_train_attack = input_train_attack1

    with open(test_file3, 'rb') as file:
        tmp = pickle.load(file)
        tmp = pad(vocab_size, tmp)
        input_train_test = []
        for item in tmp:
            input_train_test.append((item, 0))
    input_train_tuple = input_train_test + input_train_attack

    input_train = [item[0] for item in input_train_tuple]
    pad(vocab_size, input_train)
    labels = [item[1] for item in input_train_tuple]
    model = TransformerAutoencoder(vocab_size, d_model=512, nhead=8, num_encoder_layers=2, num_decoder_layers=2)
    model.to(device)

    input_train = np.array(input_train)
    batch_size = 1
    test_dataset = dataset_type(vocab_size, input_train) if dataset_type is not None else None

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss(reduction='none')
    model.load_state_dict(torch.load(model_name, map_location=device))
    model.eval()
    losses = []
    predictions = []
    FP_samples = []
    observed_input_lengths = set()
    total_loss = 0
    for batch in test_loader:
        src, padding_mask, mask_v = batch
        observed_input_lengths.add(int(src.shape[1]))
        src = src.to(device)
        mask_v = mask_v.to(device)
        padding_mask = padding_mask.to(device)

        output = model(src, src_key_padding_mask=padding_mask)
        src = src.to(device).long()

        loss = criterion(output.view(-1, vocab_size), src.view(-1))
        loss = loss.reshape(-1, seq_len) * mask_v
        loss = torch.sum(loss) / torch.sum(mask_v)
        losses.append(loss.item())
        total_loss += loss.item()
    avg_loss = total_loss / len(test_loader)
    print(f"Avg Loss (Test Dataset): {avg_loss:.4f}")

    for i in range(len(losses)):
        if losses[i] < threshold:
            predictions.append(0)
        else:
            predictions.append(1)

    cm = confusion_matrix(y_true=labels, y_pred=predictions)

    for q in range(len(labels)):
        if labels[q] == 1 and predictions[q] == 0:
            FP_samples.append(input_train[q])

    TN, FP, FN, TP = cm.ravel()
    FPR = FP / (FP + TN)
    FNR = FN / (FN + TP)

    recall = recall_score(y_pred=predictions, y_true=labels)
    precision = precision_score(y_pred=predictions, y_true=labels)
    accuracy = accuracy_score(y_pred=predictions, y_true=labels)
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    auroc = roc_auc_score(labels, losses)
    auprc = average_precision_score(labels, losses)

    print("True Positive:", TP)
    print("True Negative:", TN)
    print("False Positive:", FP)
    print("False Negative:", FN)
    print("False Positive Rate:", FPR)
    print("False Negative Rate:", FNR)
    print("Recall:", recall)
    print("Precision:", precision)
    print("Accuracy:", accuracy)
    print("F1 Score:", f1_score)
    print("AUROC:", auroc)
    print("AUPRC:", auprc)
    max_loss = max(losses)
    min_loss = min(losses)
    print(f"Max loss {max_loss:.4f} , Min loss: {min_loss:.4f}")
    print('Finished Test')
    metrics = (TP, TN, FP, FN, FPR, FNR, recall, precision, accuracy, f1_score)
    if scores_path is not None:
        np.savez_compressed(
            scores_path,
            labels=np.asarray(labels, dtype=np.int64),
            scores=np.asarray(losses, dtype=np.float64),
            predictions=np.asarray(predictions, dtype=np.int64),
            threshold=np.asarray([threshold], dtype=np.float64),
        )
    if detailed:
        return {
            "threshold_metrics": metrics,
            "input_view": input_view,
            "observed_input_lengths": sorted(observed_input_lengths),
            "auroc": auroc,
            "auprc": auprc,
        }
    return metrics


def _json_native(value):
    return value.item() if isinstance(value, np.generic) else value


def Anomaly_detection(
    dataset,
    new_env,
    thres,
    method,
    model,
    percentage,
    seed=2024,
    output_root="anomaly_runs",
):
    run_dir = Path(output_root) / (
        f"{dataset}_{new_env}_{model}_{method}_th-{format(thres, 'g')}_"
        f"p-{format(percentage, 'g')}_seed{seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    model_name = run_dir / "detector.pth"
    vocab_size = vocab_dic[dataset]
    epochs = 15
    seq_len = 10
    data_file = f'filter_data/{dataset}/{new_env}/{dataset}_{new_env}_generation_{method}_th={thres}_{model}_seq_filter_true.pkl'
    train_file = run_dir / "train.pkl"
    vld_file = run_dir / "validation.pkl"
    training, validation = split_random(
        data_file, train_file, vld_file, seed=seed
    )
    training_count = len(training)
    validation_count = len(validation)
    if new_env == 'spring':
        test_file1 = f"attack/{dataset}/labeled_{dataset}_spring_attack_heater.pkl"
    elif new_env == 'night':
        test_file1 = f"attack/{dataset}/labeled_{dataset}_night_attack_time.pkl"
    elif new_env == 'multiple':
        test_file1 = f"attack/{dataset}/labeled_{dataset}_multiple_attack_tv.pkl"

    test_file3 = f"IoT_data/{dataset}/{new_env}/split_test.pkl"
    setup_seed(seed)
    train(new_env, vocab_size, epochs, train_file, model_name, seq_len)
    validation_scores_path = run_dir / "validation_scores.npz"
    continuous_scores_path = run_dir / "continuous_scores.npz"
    threshold = find_threshold(
        new_env,
        vocab_size,
        vld_file,
        model_name,
        seq_len,
        percentage=percentage,
        scores_path=validation_scores_path,
    )
    evaluation = evaluate(
        new_env,
        vocab_size,
        test_file1,
        test_file3,
        model_name,
        seq_len,
        threshold=threshold,
        scores_path=continuous_scores_path,
        detailed=True,
    )
    if isinstance(evaluation, dict):
        metrics = evaluation["threshold_metrics"]
        ranking_metrics = {
            "auroc": _json_native(evaluation["auroc"]),
            "auprc": _json_native(evaluation["auprc"]),
        }
    else:  # Backward-compatible with injected/legacy evaluators.
        metrics = evaluation
        ranking_metrics = {"auroc": None, "auprc": None}
    metric_names = (
        "TP", "TN", "FP", "FN", "FPR", "FNR", "recall", "precision", "accuracy", "f1_score"
    )
    with open(test_file1, "rb") as file:
        attack_count = len(pickle.load(file))
    with open(test_file3, "rb") as file:
        normal_count = len(pickle.load(file))
    result = {
        "dataset": dataset,
        "environment": new_env,
        "method": method,
        "generator_model": model,
        "generation_threshold": thres,
        "validation_percentile": percentage,
        "seed": seed,
        "generated_sequence_count": training_count + validation_count,
        "training_sequence_count": training_count,
        "validation_sequence_count": validation_count,
        "normal_test_count": normal_count,
        "attack_test_count": attack_count,
        "detection_threshold": _json_native(threshold),
        "metrics": {
            **{
                name: _json_native(value)
                for name, value in zip(metric_names, metrics)
            },
            **ranking_metrics,
        },
        "continuous_scores_path": str(continuous_scores_path),
        "validation_scores_path": str(validation_scores_path),
    }
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["metrics_path"] = str(metrics_path)
    return result
