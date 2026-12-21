"""Offline SmartGen comparison on baseline_data."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
VOCAB = {'FR': 222, 'SP': 234, 'US': 268}


def predict(scene, method, data, device):
    train = data['train']
    test = np.concatenate([data['normal'], data['attack']])
    ds, task = scene.split('-')
    size = VOCAB[ds]
    if method in ('LOF', 'IF', 'Aegis'):
        samples = np.concatenate([train, test])
        if method == 'Aegis':
            transitions = np.full((size + 1, size + 1), 1e-10)
            np.add.at(transitions, (train[:, :-1], train[:, 1:]), 1)
            transitions /= transitions.sum(axis=1, keepdims=True)
            prob = transitions[samples[:, :-1], samples[:, 1:]].prod(axis=1)
            return prob >= 1e-50
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
        detector = (LocalOutlierFactor(n_neighbors=20, contamination=0.2)
                    if method == 'LOF' else IsolationForest(contamination='auto', random_state=42))
        return detector.fit_predict(samples) == -1

    import torch
    from models import GRUAutoencoder, TransformerAutoencoder
    torch.manual_seed(2024)
    torch.backends.cudnn.enabled = False
    torch.use_deterministic_algorithms(True)
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = (GRUAutoencoder(size,128,256,64,0.3) if method == 'ARGUS'
             else TransformerAutoencoder(size,512,8,2,2))
    file = ROOT / 'weights' / f'{scene}_{method}.pth'
    model.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
    model.to(device).eval()
    field = {'ST':3,'TT':1,'NT':2}[task]

    def losses(rows):
        x = torch.as_tensor(rows[:, field::4].copy(), device=device, dtype=torch.long)
        with torch.no_grad():
            return np.array([torch.nn.functional.cross_entropy(model(v[None])[0],v).item() for v in x])
    threshold = np.percentile(losses(data['valid']), 90)
    return losses(test) >= threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('replay','evaluate'))
    parser.add_argument('--scene')
    parser.add_argument('--method', choices=['IF','LOF','Aegis','ARGUS','TransAE'])
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    weights = json.loads((ROOT/'weights/manifest.json').read_text())
    with (ROOT/'results.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(x['scene'],x['method']) for x in rows}) == 45
    out = []
    for x in rows:
        scene, method = x['scene'], x['method']
        if args.scene and scene != args.scene or args.method and method != args.method:
            continue
        if method in ('ARGUS','TransAE'):
            meta = weights[scene+'_'+method]
            assert hashlib.sha256((ROOT/'weights'/meta['file']).read_bytes()).hexdigest() == meta['sha256']
        with np.load(ROOT/'data'/(scene+'.npz')) as data:
            positives = len(data['attack'])
            negatives = len(data['normal']) + (len(data['train']) if method in ('IF','LOF','Aegis') else 0)
            expected = tuple(int(x[k]) for k in ('TP','TN','FP','FN'))
            tp,tn,fp,fn = expected
            assert tp+fn == positives and tn+fp == negatives
            if args.mode == 'evaluate':
                p = predict(scene, method, data, args.device)
                assert len(p) == positives+negatives
                tp,fp = int(p[negatives:].sum()),int(p[:negatives].sum())
                tn,fn = negatives-fp,positives-tp
        score = dict(precision=tp/max(1,tp+fp),recall=tp/positives,f1_score=2*tp/(2*tp+fp+fn))
        if args.mode == 'replay':
            assert all(abs(float(x[k])-v)<1e-10 for k,v in score.items())
        match = (tp,tn,fp,fn) == expected
        print(scene,method,'F1=%.6f'%score['f1_score'],'match=',match,flush=True)
        out.append(dict(scene=scene,method=method,**score,TP=tp,TN=tn,FP=fp,FN=fn,match=match))
    if not out:
        parser.error('Unknown scene')
    folder = ROOT.parent/'outputs'/datetime.now().strftime('comparison-%Y%m%d-%H%M%S-%f')
    folder.mkdir(parents=True)
    (folder/'results.json').write_text(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
