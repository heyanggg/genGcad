"""Offline evaluation of the 27 archived SmartGen experiments."""
import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "formal_experiments"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def verify_files():
    paths = read(ROOT / "sha256.json")
    for name, expected in paths.items():
        file = ROOT / name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or invalid file: {name}")
    print(f"Verified {len(paths)} files")


def input_rows(folder, cfg):
    data = read(folder / "sequences.json")
    raw = data["generated"]
    pool = [raw[i] for i in data["tof"]]
    train, valid = ([pool[i] for i in data[key]] for key in ("train", "validation"))
    if [len(raw), len(pool), len(train), len(valid)] != [cfg[k] for k in
            ("generated", "after_tof", "training", "validation")]:
        raise ValueError("Inconsistent split sizes")
    if len(set(data["train"] + data["validation"])) != len(train) + len(valid):
        raise ValueError("Overlapping split indices")
    shared = read(folder.parent / "evaluation.json")
    test = shared["normal"] + shared["abnormal"]
    labels = np.repeat([0, 1], [len(shared["normal"]), len(shared["abnormal"])])
    source = cfg["detector"]["calibration_source"]
    calibration = {"generated_pool": train + valid, "training": train,
                   "validation": valid, "source_validation": shared.get("source_validation")}[source]
    if not calibration:
        raise ValueError("Missing calibration data")
    return train, calibration, test, labels, data.get("orders")


def threshold(values, det):
    if det["quantile"] == "rank":
        rank = math.ceil(det["percentile"] / 100 * (len(values) + 1))
        if rank != det["rank"]:
            raise ValueError("Unexpected calibration size")
        return float(np.sort(values)[rank - 1])
    return float(np.percentile(values, det["percentile"]))


def classify(scores, t, det):
    if det["operator"] == ">":
        return scores > t
    return (scores >= t) | (np.abs(scores - t) <= det["rtol"] * abs(t) + det["atol"])


def metrics(y, s, w):
    if not np.isfinite(s).all() or s.shape != y.shape:
        raise ValueError("Invalid predictions")
    tp, fp = int(w[y == 1].sum()), int(w[y == 0].sum())
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    # Group equal scores before integrating the ROC and precision-recall curves.
    order = np.argsort(-s)
    end = np.r_[np.flatnonzero(np.diff(s[order])), len(y) - 1]
    hits = np.cumsum(y[order])[end]
    tpr = hits / pos
    fpr = (end + 1 - hits) / neg
    auc = np.sum(np.diff(np.r_[0, fpr]) * (tpr + np.r_[0, tpr[:-1]]) / 2)
    ap = np.sum(np.diff(np.r_[0, tpr]) * hits / (end + 1))
    return dict(TP=tp, TN=neg-fp, FP=fp, FN=pos-tp, precision=tp/max(tp+fp, 1),
                recall=tp/pos, FPR=fp/neg, FNR=(pos-tp)/pos, accuracy=(tp+neg-fp)/len(y),
                f1_score=2*tp/(pos+tp+fp), auroc=float(auc), auprc=float(ap))


def run(group, args, output):
    folder = ROOT / group["folder"]
    cfg = read(folder / "config.json")
    det = cfg["detector"]
    train, cal, test, y, orders = input_rows(folder, cfg)
    dest = output / group["scenario"] / group["method_id"]
    dest.mkdir(parents=True, exist_ok=False)
    t = det["threshold"]
    if args.mode == "replay":
        s = np.load(folder / "scores.npy", allow_pickle=False)
    else:
        from SmartGen.detector import evaluate
        checkpoint = folder / "detector.pth" if args.mode == "evaluate" else dest / "detector.pth"
        cv, s = evaluate(train, cal, test, cfg, orders, checkpoint, args.mode == "train", args.device)
        np.save(dest / "calibration.npy", cv)
        t = threshold(cv, det)
    pred = classify(s, t, det)
    result = metrics(y, s, pred)
    archived = read(folder / "result.json")["metrics"]
    matched = archived == group["metrics"] and all(abs(archived[k]-v) < 1e-10 for k,v in result.items())
    np.savez_compressed(dest / "predictions.npz", labels=y, scores=s, predictions=pred)
    record = dict(scenario=cfg["scenario"], method=cfg["method"], mode=args.mode, threshold=t,
                  metrics=result, matches_archive=matched)
    write(dest / "result.json", record)
    print(f"{cfg['scenario']} {cfg['method']:18} F1 {result['f1_score']:.6%}  "
          f"FP {result['FP']} FN {result['FN']}  match={matched}", flush=True)
    if args.mode == "replay" and not matched:
        raise ValueError(f"Archive mismatch: {group['id']}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["list", "verify", "replay", "evaluate", "train"])
    parser.add_argument("--scenario", type=str.upper, help="e.g. SP-NT, FR-TT, US-ST")
    parser.add_argument("--method", choices=["gcad", "rasr", "full"])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    index = read(DATA / "final_results.json")
    methods = {"gcad": "Gen_GCAD", "rasr": "Gen_RaSR", "full": "Gen_GCAD_RaSR"}
    groups = [g for g in index["groups"] if args.scenario in (None, g["scenario"], g["paper_scenario"])
              and (not args.method or g["method_id"] == methods[args.method])]
    if not groups:
        parser.error("No matching group. Run python run.py list")
    if args.mode == "list":
        for g in groups:
            print(g["paper_scenario"], g["method"], format(g["metrics"]["f1_score"], ".6%"))
        return
    if args.mode == "verify":
        verify_files()
        return
    output = args.output or ROOT / "outputs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True, exist_ok=False)
    print("Output:", output.resolve(), flush=True)
    records = []
    for g in groups:
        records.append(run(g, args, output))
        write(output / "summary.json", records)
    print(f"Finished {len(records)} groups, {sum(x['matches_archive'] for x in records)} match archive")


if __name__ == "__main__":
    main()
