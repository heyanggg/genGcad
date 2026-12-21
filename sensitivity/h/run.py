"""Evaluate the saved h sweep with the project's offline detector."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import run as project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['replay', 'evaluate', 'train'])
    parser.add_argument('--scene', choices=['US-ST', 'FR-TT', 'SP-NT'])
    parser.add_argument('--h', choices=['0.1','0.3','0.5','0.7','0.9'])
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    output = ROOT / 'outputs' / project.datetime.now().strftime('h-%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True)
    cache = {}
    with (HERE / 'results.csv').open(encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            scene, h = row['scene'], row['h']
            if args.scene and args.scene != scene or args.h and args.h != h:
                continue
            base = project.DATA / scene.replace('TT','DT').replace('NT','MT') / 'Gen_GCAD_RaSR'
            cfg = project.read(base / 'config.json')
            det = cfg['detector']
            train, cal, test, labels, orders = project.input_rows(base, cfg)
            folder = ROOT / row['folder']
            if folder != base:
                data = project.read(folder / 'sequences.json')
                train, cal, orders = data['train'], data['calibration'], data['orders']
            assert len(train) == int(row['train'])
            if folder not in cache:
                t = float(row['threshold'])
                if args.mode == 'replay':
                    scores = np.load(folder / 'scores.npy')
                else:
                    from SmartGen.detector import evaluate
                    path = folder / 'detector.pth'
                    if args.mode == 'train':
                        path = output / f'{scene}-{h}.pth'
                    cv, scores = evaluate(train, cal, test, cfg, orders, path, args.mode == 'train', args.device)
                    t = project.threshold(cv, det)
                cache[folder] = t, project.metrics(labels, scores, project.classify(scores,t,det))
            t, metrics = cache[folder]
            match = all(abs(float(row[k])-v) < 1e-9 for k,v in metrics.items())
            print(scene, h, f"F1={metrics['f1_score']:.6%}", 'match=', match)
            if args.mode == 'replay' and not match:
                raise ValueError(row)
            project.write(output / f'{scene}-{h}.json', dict(scene=scene, h=float(h), threshold=t, metrics=metrics))


if __name__ == '__main__':
    main()
