"""Build relative-path recipes for nine Gen+GCAD and eight RaSR archives."""
import json
from pathlib import Path

from portable_project import ROOT, read, write, digest


def one(paths):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError('Expected exactly one archived asset: ' + str(paths))
    return paths[0]


def build():
    import numpy as np
    suite = ROOT / 'formal_experiments'
    recipes = {}
    for group in sorted((suite / 'Gen_GCAD_RaSR').iterdir()):
        if not group.is_dir():
            continue
        config = read(group / 'config.json')
        ds, source, target = (config[k] for k in ('dataset', 'source_environment', 'target_environment'))
        special = (group / 'models/detector/detector.pth').exists()
        checkpoint = group / 'models/detector/detector.pth' if special else one(group.glob('models/generation/runtime/anomaly_runs/*/detector.pth'))
        score_path = (group / '_internal/selected-scores/continuous_scores.npz' if group.name == 'US-MT'
                      else group / '_internal/detector/continuous_scores.npz' if special
                      else one(group.glob('_internal/generation/runtime/anomaly_runs/*/continuous_scores.npz')))
        cal_path = group / '_internal/detector/calibration.json'
        cal = read(cal_path) if cal_path.exists() else {}
        with np.load(score_path) as values:
            threshold = float(values['threshold'][0]) if 'threshold' in values else float(cal['threshold'])
        det = dict(config['detector'], threshold=threshold,
                   scoring_batch_size=64 if special and group.name != 'US-MT' else 1,
                   split='all' if group.name == 'US-MT' else 'coverage' if special else 'random80',
                   calibration_views=cal.get('calibration_view_count', 0) > cal.get('validation_count', 0))
        dsroot = suite / 'datasets'
        assets = {
            'source_raw': dsroot / f'source/{ds}/{source}/trn.pkl',
            'source_tss': dsroot / f'source/{ds}/{source}/split_trn.pkl',
            'normal': dsroot / f'test/{ds}/{target}/normal.pkl',
            'attack': dsroot / f'test/{ds}/{target}/attack.pkl',
            'originals': dsroot / f'augmentation/{group.name}/I.pkl',
            'variants': dsroot / f'augmentation/{group.name}/B3_J.pkl',
            'relations': dsroot / f'augmentation/{group.name}/relations.npz',
            'parent_split': dsroot / f'augmentation/{group.name}/split.json',
            'embeddings': dsroot / f'semantic_embeddings/{ds}_embeddings.json',
            'ssc': group / 'models/ssc/model.pth',
            'detector': checkpoint, 'cached_scores': score_path,
            'tof_model': one(group.glob('models/generation/runtime/check_model/*.pth')),
            'raw_generated': one(group.glob('data/generation/runtime/filter_data/**/*_seq.pkl')),
            'tof_generated': one(group.glob('data/generation/runtime/filter_data/**/*_seq_filter_true.pkl')),
        }
        templates = []
        day_budget = {str(d): 0 for d in range(7)}
        for call in sorted((group / '_internal/generation/codex').glob('call-*')):
            audit = read(call / 'input_audit.json')
            category = audit['category']
            day = int(category.split('_')[0])
            cap = int(audit['example_upper_budget'])
            day_budget[str(day)] += cap
            templates.append(dict(category=category, day=day, examples=cap,
                                  prompt=(call / 'prompt.txt').relative_to(ROOT).as_posix(),
                                  audit=(call / 'input_audit.json').relative_to(ROOT).as_posix()))
        # Read calibration from the selected arrays, never the superseded MT file.
        if group.name == 'US-MT' and threshold != config['detector']['threshold']:
            raise ValueError('Selected US-MT threshold mismatch')
        recipes[group.name] = dict(dataset=ds, source=source, target=target,
            compression_threshold=config['compression_threshold'], model=config['generator_model'],
            reasoning_effort='none', seed=2024, detector=det,
            calls=len(templates), day_example_budget=day_budget, templates=templates,
            assets={k: dict(path=p.relative_to(ROOT).as_posix(), sha256=digest(p)) for k, p in assets.items()},
            metrics=read(group / 'result.json'))
    if len(recipes) != 8:
        raise ValueError('The portable publication must contain exactly eight selected groups')
    write(ROOT / 'configs/portable.json', dict(schema=1, scenarios=recipes))
    base = {}
    for group in sorted((suite/'Gen_GCAD').iterdir()):
        if not group.is_dir():
            continue
        config=read(group/'config.json')
        archived=read(group/'_internal/archive/manifest.json')
        ds,source,target=(config[k] for k in ('dataset','source_environment','target_environment'))
        assets=dict(source_raw=group/'data/artifacts/source_snapshot/trn.pkl',
                    source_tss=group/'data/artifacts/source_snapshot/split_trn.pkl',
                    normal=suite/f'datasets/test/{ds}/{target}/normal.pkl',
                    attack=suite/f'datasets/test/{ds}/{target}/attack.pkl',
                    detector=group/'models/artifacts/anomaly_detection/detector.pth',
                    ssc=group/'models/artifacts/ssc/model.pth',
                    tof_model=group/'models/artifacts/tof/model.pth',
                    tof_generated=one(group.glob('data/artifacts/tof/*_seq_filter_true.pkl')))
        for key,name in [('saved_training','train.pkl'),('saved_validation','validation.pkl')]:
            path=group/'data/artifacts/anomaly_detection'/name
            if path.exists():
                assets[key]=path
        det=dict(config['detector'],threshold=archived['metrics']['detection_threshold'],
                 scoring_batch_size=1,split='random80' if 'saved_training' in assets else 'all',
                 calibration_views=False,calibration_source='training' if 'saved_training' not in assets else 'validation')
        base[group.name]=dict(dataset=ds,source=source,target=target,method='Gen_GCAD',seed=2024,
            detector=det,compression_threshold=config['compression_threshold'],model=config['generator_model'],
            calls=len(list((group/'data/artifacts/generation/raw_categories').glob('*.pkl'))),templates=[],
            assets={k:dict(path=p.relative_to(ROOT).as_posix(),sha256=digest(p)) for k,p in assets.items()},
            metrics=read(group/'result.json'))
    assert len(base)==9
    write(ROOT/'configs/gen_gcad.json',dict(schema=1,scenarios=base))
    print('Built nine Gen+GCAD and eight RaSR relative-path recipes')


if __name__ == '__main__':
    build()
