"""One declared, normal-only coverage repair of the complete US-DT detector."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import portable_project as p

OUT = Path(__file__).resolve().parent
FORMAL = ROOT / 'formal_experiments/Gen_GCAD_RaSR/US-DT'


def hours(rows):
    return dict(sorted(Counter(int(v) for row in rows for v in row[1:40:4]).items()))


def formal_fingerprints():
    return [dict(path=x.relative_to(ROOT).as_posix(), sha256=p.digest(x))
            for x in sorted(FORMAL.rglob('*')) if x.is_file()]


def unchanged():
    original = p.read(OUT/'formal-before.json')['files']
    assert formal_fingerprints() == original, 'Original full formal group changed'


def check_artifacts(records):
    for record in records:
        assert p.digest(p.inside(ROOT, record['path'])) == record['sha256'], record['path']


def files_record(paths):
    return [dict(path=x.relative_to(ROOT).as_posix(), sha256=p.digest(x)) for x in paths]


def prepare():
    from rasr_research.evaluation.tune_detector import coverage_split
    if (OUT/'declaration.json').exists():
        raise ValueError('Already declared; no implicit new experiment')
    reference = p.recipe('US-DT')
    source = p.asset(reference, 'tof_generated', True)
    rows = p.load(source)
    assert len(rows) == 68
    train, validation = coverage_split(rows, 2024, ratio=.2, feature_index=1)
    assert Counter(map(tuple, rows)) == Counter(map(tuple, train + validation))
    assert not set(map(tuple, train)) & set(map(tuple, validation))
    assert set(hours(validation)) <= set(hours(train))
    assert 3 in hours(train)
    det = dict(reference['detector'])
    det.pop('threshold')
    det['split'] = 'coverage'
    assert det['epochs'] == 15 and det['percentile'] == 93.0
    assert det['learning_rate'] == .001 and det['weight_decay'] == 0
    assert det['batch_size'] == 32 and det['scoring_batch_size'] == 1
    assert det['score'] == 'mean' and not det['calibration_views']
    recipe = dict(dataset='us', source='daytime', target='night', seed=2024,
                  method='Gen_GCAD_RaSR', detector=det,
                  assets={k: reference['assets'][k] for k in ['tof_generated', 'normal', 'attack']})
    p.write(OUT/'formal-before.json', dict(files=formal_fingerprints()))
    p.dump(OUT/'train.pkl', train)
    p.dump(OUT/'validation.pkl', validation)
    p.write(OUT/'recipe.json', recipe)
    paths = [OUT/'train.pkl', OUT/'validation.pkl', OUT/'recipe.json', Path(__file__).resolve()]
    pinned = [ROOT/'SmartGen/baseline1.py', ROOT/'SmartGen/models1.py',
              ROOT/'rasr_research/evaluation/tune_detector.py', ROOT/'tools/portable_project.py']
    declaration = dict(scenario='US-DT', method='Gen+GCAD+RaSR',
        authorization='Human approval 2026-12-07 of coverage repair using the existing 68 TOF rows',
        only_protocol_change='Replace random80 by existing duplicate-grouped normal coverage split; keep original baseline1 training behavior and original p93 calibration',
        generation_calls=0, maximum_training_runs=1, maximum_target_confirmations=1,
        maximum_independent_forward_replays=1,
        parameter_grid=None, test_F1_used_to_choose_parameters=False,
        calibration='Only the generated-normal validation split, unchanged p93; no views, trimming, source/test calibration or threshold transfer',
        next_step_after_poor_confirmation='Preserve and report; no automatic test-driven parameter search or regeneration',
        input=reference['assets']['tof_generated'], train_count=len(train), validation_count=len(validation),
        train_hour_counts=hours(train), validation_hour_counts=hours(validation),
        input_multiset_preserved=True, duplicate_rows_cross_split=False,
        training_contains_all_validation_hours=True, singleton_hour_3_retained_in_training=True,
        files=files_record(paths), pinned_project_code=files_record(pinned))
    p.write(OUT/'declaration.json', declaration)
    print(declaration, flush=True)


def fit():
    import numpy as np
    import torch
    import baseline1
    from rasr_research.evaluation.tune_detector import model_for, vocabulary_size
    if (OUT/'fit-started.json').exists():
        raise ValueError('One fitting attempt only; preserve partial/completed attempt')
    decl = p.read(OUT/'declaration.json')
    check_artifacts(decl['files'] + decl['pinned_project_code'])
    spec = p.read(OUT/'recipe.json')
    p.asset(spec, 'tof_generated', True)
    unchanged()
    p.write(OUT/'fit-started.json', dict(declaration_sha256=p.digest(OUT/'declaration.json'),
        input_target_tests_read=False, training_attempt=1))
    baseline1.setup_seed(spec['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with (OUT/'train.log').open('w', encoding='utf-8') as log, redirect_stdout(log):
        # Keep original DataLoader ordering and RNG behavior; change only the split.
        baseline1.train('night', vocabulary_size('us'), 15, OUT/'train.pkl', OUT/'detector.pth', 10)
    model = model_for(vocabulary_size('us'), device)
    model.load_state_dict(torch.load(OUT/'detector.pth', map_location=device))
    values = p.scores(model, p.load(OUT/'validation.pkl'), spec, device)
    threshold = float(np.percentile(values, 93.0))
    np.savez_compressed(OUT/'validation_scores.npz', scores=values, threshold=np.asarray([threshold]))
    p.write(OUT/'calibration.json', dict(threshold=threshold, percentile=93.0,
        calibration_count=len(values), target_test_read=False,
        checkpoint_sha256=p.digest(OUT/'detector.pth'),
        validation_sha256=p.digest(OUT/'validation.pkl'), parameters=spec['detector']))
    paths = [OUT/x for x in ['recipe.json', 'declaration.json', 'train.pkl', 'validation.pkl',
                            'detector.pth', 'calibration.json', 'validation_scores.npz']]
    p.write(OUT/'confirmation-lock.json', dict(files=files_record(paths),
        parameter_selection_on_target_test=False, maximum_confirmations=1,
        generation_calls=0, training_runs=1))
    unchanged()
    print('FIT COMPLETE; threshold and checkpoint locked before confirmation', flush=True)
    print(p.read(OUT/'calibration.json'), flush=True)


def confirm():
    import numpy as np
    import torch
    import baseline1
    from rasr_research.evaluation.tune_detector import model_for, vocabulary_size
    if (OUT/'confirmation-started.json').exists():
        raise ValueError('Confirmation was already attempted; do not retry silently')
    lock = p.read(OUT/'confirmation-lock.json')
    check_artifacts(lock['files'])
    unchanged()
    spec = p.read(OUT/'recipe.json')
    calibration = p.read(OUT/'calibration.json')
    p.write(OUT/'confirmation-started.json', dict(lock_sha256=p.digest(OUT/'confirmation-lock.json'),
        target_confirmation=1, parameter_changes_after_lock=False))
    baseline1.setup_seed(spec['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model_for(vocabulary_size('us'), device)
    model.load_state_dict(torch.load(OUT/'detector.pth', map_location=device))
    rows, labels = p.test_rows(spec)
    values = p.scores(model, rows, spec, device)
    predicted = p.decide(values, spec, calibration['threshold'])
    np.savez_compressed(OUT/'continuous_scores.npz', labels=labels, scores=values,
                        predictions=predicted, threshold=np.asarray([calibration['threshold']]))
    reference = p.read(FORMAL/'result.json')['metrics']
    result = dict(scenario='US-DT', method='Gen+GCAD+RaSR',
        variant='normal-coverage-split', count=len(labels), threshold=calibration['threshold'],
        metrics=p.metrics(labels, values, predicted), original_formal_metrics=reference,
        own_existing_TOF_rows=68, new_generation_calls=0, training_runs=1,
        target_confirmations=1, parameters_selected_from_target_test=False,
        original_formal_record_overwritten=False, formal_selection_changed=False, github_uploaded=False,
        checkpoint_sha256=p.digest(OUT/'detector.pth'))
    unchanged()
    p.write(OUT/'result.json', result)
    print(result, flush=True)


def replay():
    import numpy as np
    import torch
    import baseline1
    from rasr_research.evaluation.tune_detector import model_for, vocabulary_size
    if (OUT/'replay-started.json').exists():
        raise ValueError('One read-only forward replay only')
    check_artifacts(p.read(OUT/'confirmation-lock.json')['files'])
    spec = p.read(OUT/'recipe.json')
    result = p.read(OUT/'result.json')
    p.write(OUT/'replay-started.json', dict(result_sha256=p.digest(OUT/'result.json')))
    baseline1.setup_seed(spec['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model_for(vocabulary_size('us'), device)
    model.load_state_dict(torch.load(OUT/'detector.pth', map_location=device))
    rows, labels = p.test_rows(spec)
    values = p.scores(model, rows, spec, device)
    predictions = p.decide(values, spec, result['threshold'])
    with np.load(OUT/'continuous_scores.npz') as cached:
        assert np.array_equal(labels, cached['labels'])
        assert np.array_equal(predictions, cached['predictions'])
        assert np.allclose(values, cached['scores'], rtol=2e-4, atol=2e-6)
        diff = float(np.max(np.abs(values-cached['scores'])))
    assert p.metrics(labels, values, predictions) == result['metrics']
    unchanged()
    receipt = dict(independent_forward_metrics_match=True, cached_predictions_equal=True,
        max_abs_score_difference=diff, generation_calls=0, training_runs=0,
        original_formal_files_unchanged=True, metrics=result['metrics'])
    p.write(OUT/'replay.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'fit', 'confirm', 'replay'])
    globals()[parser.parse_args().action]()
