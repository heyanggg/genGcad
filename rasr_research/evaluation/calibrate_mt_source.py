"""Single fixed-p99 SOURCE-normal calibration control, frozen device models.

No training, no generation, no percentile search, no target forward passes.
Source relation holdout was exposed to SSC: explicitly NOT end-to-end independent.
"""
# Resolve imports identically for direct CLI and python -m launches.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_PROJECT_ROOT = _LayoutPath(__file__).resolve().parents[2]
_layout_sys.path.insert(0, str(_PROJECT_ROOT))
_layout_sys.path.insert(0, str(_PROJECT_ROOT / "SmartGen"))

import argparse
import gc
import json
import shutil
import sys
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
import rasr_research.support.recover_mt_protocol as recovery
import baseline1 as base
from experiment import atomic_write_json, atomic_pickle_dump
from rasr_research.support.repair_mt_action import audit_forward  # Value/mask checker ONLY, not action_adapter.
from rasr_research.support.repair_tof_mt import immutable_json
from rasr_research.support.seal_tof_mt import verify_scores

ROOT = recovery.ROOT
ARMS = ('historical', 'B3')
PREFIX = 'us-mt-source-p99-20261126-'


def source_validation(originals, split):
    train = set(split['train_ids']); validation = set(split['validation_ids'])
    assert not train & validation
    assert {r['id'] for r in originals} == train | validation
    trn = [r for r in originals if r['id'] in train]
    val = [r for r in originals if r['id'] in validation]
    assert not {r['parent_group'] for r in trn} & {r['parent_group'] for r in val}
    # Preserve original order and ALL saved validation rows: no coverage/length filters.
    return [r['row'] for r in val]


def device_rows(rows):
    values = np.asarray([(list(row) + [268] * 40)[:40][2::4] for row in rows], dtype=np.int64)
    assert values.ndim == 2 and values.shape[1] == 10
    assert ((values == 268) | ((values >= 0) & (values <= 39))).all()
    assert (values != 268).any(axis=1).all()
    return values


def metrics_for(labels, scores, threshold):
    labels = np.asarray(labels); predictions = (scores >= threshold).astype(np.int64)
    counts = {name: int(((labels == truth) & (predictions == predicted)).sum())
              for name, truth, predicted in [('TP', 1, 1), ('TN', 0, 0), ('FP', 0, 1), ('FN', 1, 0)]}
    tp, tn, fp, fn = [counts[k] for k in ('TP', 'TN', 'FP', 'FN')]
    metrics = dict(counts, precision=tp / (tp + fp) if tp + fp else 0., recall=tp / (tp + fn),
        FPR=fp / (tn + fp), FNR=fn / (tp + fn), accuracy=(tp + tn) / len(labels),
        f1_score=2 * tp / (2 * tp + fp + fn), auroc=float(roc_auc_score(labels, scores)),
        auprc=float(average_precision_score(labels, scores)))
    return predictions, metrics


def prepare(args):
    assert sys.executable == '/home/heyang/miniconda3/envs/smartguard_env/bin/python'
    assert torch.__version__.split('+')[0] == '2.2.0' and torch.version.cuda == '11.8'
    prior = ROOT / 'rasr_research/runs/stability-us-mt-20261126/evaluation'
    confirmed = recovery.read(prior / 'confirmation.json')
    prepared = ROOT / 'rasr_research/runs/b3-source-20261125/us-single/prepared'
    manifest = recovery.read(prepared / 'manifest.json')
    for name in ('I.pkl', 'split.json'):
        assert recovery.sha(prepared / name) == manifest['output_sha256'][name]
    rows = source_validation(recovery.load(prepared / 'I.pkl'), recovery.read(prepared / 'split.json'))
    assert len(rows) == 2322
    assert base._dataset_type('multiple') is base.TimeSeriesDataset4
    evidence = recovery.read(ROOT / 'rasr_research/formal_records/us-mt-calibration-source-20261126-evidence.json')
    assert evidence['partition']['validation_rows_in_joint_SSC_input'] == 2322
    assert evidence['partition']['validation_rows_actually_in_Prompt'] == 17
    path = args.output / 'source-validation.pkl'
    if path.exists():
        assert recovery.load(path) == rows
    else:
        atomic_pickle_dump(path, rows)
    protected = recovery.read(ROOT / 'rasr_research/runs/action-input-us-mt-20261126/protocol.json')
    for name in ('SmartGen/baseline1.py', 'SmartGen/models1.py', 'SmartGen/rasr.py'):
        assert recovery.sha(ROOT / name) == protected['source_sha256'][name]
    sources = ['rasr_research/evaluation/calibrate_mt_source.py', 'tests/test_mt_source_calibration.py',
        'rasr_research/support/repair_mt_action.py', 'rasr_research/support/recover_mt_protocol.py',
        'rasr_research/support/repair_tof_mt.py', 'rasr_research/support/seal_tof_mt.py',
        'SmartGen/baseline1.py', 'SmartGen/models1.py', 'SmartGen/rasr.py']
    arms = {}
    for arm in ARMS:
        folder = prior / arm; cal = recovery.read(folder / 'calibration.json')
        assert recovery.sha(folder / 'detector.pth') == cal['checkpoint_sha256']
        arms[arm] = dict(checkpoint=str(folder / 'detector.pth'), checkpoint_sha256=cal['checkpoint_sha256'],
            cached_target_scores=str(folder / 'continuous_scores.npz'), cached_target_scores_sha256=recovery.sha(folder / 'continuous_scores.npz'),
            original_threshold=cal['threshold'], original_metrics=confirmed['arms'][arm]['metrics'])
    record = dict(version='US-MT-frozen-device-models-source-normal-fixed-p99-v1', scenario='US-MT',
        authorization='Human continued the proposed source-coverage/non-target-calibration work. One fixed-p99 calibration-source control, no grid or new model fits.',
        sole_intervention='Same original p99, applied to ALL2322 saved real SOURCE relation-validation I rows instead of generated training-pool normals.',
        input_view='Original default device field index2, width10; NO action_adapter, full_quadruple, PE or hidden-target training.',
        architecture='Unchanged original269-token512D8head2+2 TransformerAutoencoder,14988557 parameters,63 state tensors.',
        calibration_path=str(path), calibration_sha256=recovery.sha(path), calibration_count=len(rows), percentile=99,
        source_I_sha256=manifest['output_sha256']['I.pkl'], source_split_sha256=manifest['output_sha256']['split.json'],
        validation_was_exposed_to_SSC=True, validation_original_Prompt_rows=17,
        independent_of_complete_generation_pipeline=False, independent_final_calibration=False,
        historical_reference=confirmed['historical_reference'], arms=arms,
        new_training_runs=0, new_Codex_calls=0, new_TOF_fits=0, new_target_forward_passes=0,
        calibration_forward_rows_per_arm=len(rows), new_environments_downloads_installations=0,
        source_sha256={name: recovery.sha(ROOT / name) for name in sources},
        limitations='Previously exposed US target; exploratory calibration-transfer diagnostic, not independent validation or stable RaSR benefit. Relation-validation parents were excluded from C/T and J but ALL I entered SSC and17 entered Prompt. No percentile, checkpoint, score-direction or sample filtering selection from target labels. Historical in-sample and source-calibration protocols differ; compare B3 also to same-source-calibrated B0. Do not adopt globally or upload failure.')
    immutable_json(args.output / 'protocol.json', record)
    for name, digest in record['source_sha256'].items():
        destination = args.output / 'source-snapshot' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(ROOT / name, destination)
        assert recovery.sha(destination) == digest
    return record


def calibrate(args, record):
    assert not (args.output / 'lock.json').exists()
    expected = device_rows(recovery.load(record['calibration_path']))
    for arm, item in record['arms'].items():
        folder = args.output / arm; folder.mkdir(parents=True, exist_ok=True)
        receipt = folder / 'calibration.json'
        if receipt.exists():
            old = recovery.read(receipt)
            assert old['protocol_sha256'] == recovery.sha(args.output / 'protocol.json')
            assert old['scores_sha256'] == recovery.sha(folder / 'source-scores.npz')
            continue
        assert not (folder / 'source-scores.npz').exists(), 'Preserve partial calibration'
        assert base._dataset_type('multiple') is base.TimeSeriesDataset4
        with (folder / 'calibration.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
            with audit_forward(expected) as trace:
                threshold = base.find_threshold('multiple', 269, record['calibration_path'], item['checkpoint'], 10, 99,
                    scores_path=folder / 'source-scores.npz')
        assert trace['model_class'] == 'models1.TransformerAutoencoder'
        assert trace['learned_parameters'] == 14988557 and trace['state_tensor_count'] == 63
        assert not trace['position_hooks_installed_before_audit'] and trace['checked_rows'] == 2322
        assert trace['input_lengths'] == {'10': 2322}
        values = np.load(folder / 'source-scores.npz')['scores']
        assert np.isfinite(values).all() and float(np.percentile(values, 99)) == float(threshold)
        trace['projection_field'] = 2
        trace['existing_generic_forward_checker_reused_without_action_adapter'] = True
        atomic_write_json(folder / 'calibration-trace.json', trace)
        immutable_json(receipt, dict(threshold=float(threshold), percentile=99, normal_count=len(expected),
            source_calibration=True, independent_final_calibration=False,
            protocol_sha256=recovery.sha(args.output / 'protocol.json'), checkpoint_sha256=item['checkpoint_sha256'],
            scores_sha256=recovery.sha(folder / 'source-scores.npz'), trace_sha256=recovery.sha(folder / 'calibration-trace.json'),
            log_sha256=recovery.sha(folder / 'calibration.log')))
        print('CALIBRATED ' + arm + ' fixed source p99=' + str(threshold), flush=True)
        gc.collect(); torch.cuda.empty_cache()


def lock(args, record):
    assert not (args.output / 'evaluation-start.json').exists()
    files = [args.output / 'protocol.json', Path(record['calibration_path'])]
    files.extend(args.output / 'source-snapshot' / name for name in record['source_sha256'])
    for arm in ARMS:
        files.extend(args.output / arm / name for name in ('calibration.json', 'source-scores.npz', 'calibration-trace.json', 'calibration.log'))
    hashes = {str(p): recovery.sha(p) for p in files}
    for item in record['arms'].values():
        hashes[item['checkpoint']] = item['checkpoint_sha256']
        hashes[item['cached_target_scores']] = item['cached_target_scores_sha256']
    for path, digest in hashes.items():
        assert recovery.sha(path) == digest
    immutable_json(args.output / 'lock.json', dict(files_sha256=hashes, target_scores_opened_by_this_trial=False,
        source_thresholds_locked=True, previous_target_exposure=True))
    print('LOCKED SOURCE P99 BEFORE REUSING TARGET SCORE ARRAYS', flush=True)


def check_lock(args):
    for path, digest in recovery.read(args.output / 'lock.json')['files_sha256'].items():
        assert recovery.sha(path) == digest


def confirm(args, record):
    assert not (args.output / 'confirmation.json').exists(), 'One fixed-threshold confirmation'
    check_lock(args)
    # Human-visible shell commits the file lock before this action starts.
    start = dict(pre_confirmation_commit=recovery.git(ROOT, 'rev-parse', 'HEAD').decode().strip(),
        protocol_sha256=recovery.sha(args.output / 'protocol.json'), lock_sha256=recovery.sha(args.output / 'lock.json'))
    immutable_json(args.output / 'evaluation-start.json', start)
    result = dict(start, arms={}, limitations=record['limitations'], new_training_runs=0, new_Codex_calls=0,
                  new_target_forward_passes=0, independent_final_calibration=False)
    for arm, item in record['arms'].items():
        folder = args.output / arm; cal = recovery.read(folder / 'calibration.json')
        old = np.load(item['cached_target_scores'])
        verify_scores(old, item['original_metrics'], item['original_threshold'])
        labels, scores = old['labels'], old['scores']
        assert int((labels == 0).sum()) == int((labels == 1).sum()) == 3209
        predictions, metrics = metrics_for(labels, scores, cal['threshold'])
        np.savez_compressed(folder / 'continuous_scores.npz', labels=labels, scores=scores,
            predictions=predictions, threshold=np.asarray([cal['threshold']]))
        proof = verify_scores(np.load(folder / 'continuous_scores.npz'), metrics, cal['threshold'])
        result['arms'][arm] = dict(metrics=metrics, calibration=cal, score_verification=proof,
            reused_checkpoint_sha256=item['checkpoint_sha256'], reused_target_scores_sha256=item['cached_target_scores_sha256'],
            unchanged_continuous_score_values=True, scores_sha256=recovery.sha(folder / 'continuous_scores.npz'))
        print('CONFIRM ' + arm + ' ' + json.dumps(metrics), flush=True)
    result['B3_minus_archive_F1'] = result['arms']['B3']['metrics']['f1_score'] - record['historical_reference']['f1_score']
    result['B3_minus_same_source_B0_F1'] = result['arms']['B3']['metrics']['f1_score'] - result['arms']['historical']['metrics']['f1_score']
    immutable_json(args.output / 'confirmation.json', result)


def save(args, record):
    check_lock(args)
    result = recovery.read(args.output / 'confirmation.json')
    assert result['lock_sha256'] == recovery.sha(args.output / 'lock.json')
    for arm, item in result['arms'].items():
        path = args.output / arm / 'continuous_scores.npz'
        assert recovery.sha(path) == item['scores_sha256']
        verify_scores(np.load(path), item['metrics'], item['calibration']['threshold'])
    above = result['B3_minus_archive_F1'] > 0; same = result['B3_minus_same_source_B0_F1'] > 0
    entry = dict(id='US-MT-B3-source-p99-seed2024', scenario='US-MT', status='formal' if above else 'supporting-not-above-baseline',
        metrics=result['arms']['B3']['metrics'], Gen_GCAD_reference_metrics=record['historical_reference'],
        same_source_calibration_Gen_GCAD_metrics=result['arms']['historical']['metrics'],
        above_archive=above, above_same_source_calibration_control=same,
        f1_gain_percentage_points=100 * result['B3_minus_archive_F1'],
        same_source_calibration_f1_gain_percentage_points=100 * result['B3_minus_same_source_B0_F1'],
        protocol_changed=record['sole_intervention'], independent_final_calibration=False,
        stable_incremental_benefit_established=False, new_training_runs=0, new_Codex_calls=0,
        new_environments_downloads_installations=0, github_uploaded=False,
        result=str((args.output / 'confirmation.json').relative_to(ROOT)), result_sha256=recovery.sha(args.output / 'confirmation.json'),
        evidence_type=record['limitations'])
    records = ROOT / 'rasr_research/formal_records'; registry = recovery.read(records / 'registry.json')
    existing = [r for key in ('formal_groups', 'supporting_groups') for r in registry.get(key, []) if r['id'] == entry['id']]
    if existing:
        assert existing == [entry]
    else:
        registry.setdefault('formal_groups' if above else 'supporting_groups', []).append(entry)
        atomic_write_json(records / 'registry.json', registry)
    immutable_json(args.output / 'saved-entry.json', entry)
    files = [args.output / name for name in ('protocol.json', 'lock.json', 'confirmation.json', 'evaluation-start.json', 'saved-entry.json')]
    files.extend(args.output / arm / name for arm in ARMS for name in ('calibration.json', 'calibration-trace.json', 'calibration.log'))
    for path in files:
        destination = records / (PREFIX + str(path.relative_to(args.output)).replace('/', '-'))
        if destination.exists():
            assert recovery.sha(destination) == recovery.sha(path)
        else:
            shutil.copyfile(path, destination)
    completion = dict(completed=True, above_archive=above, above_same_source_B0=same,
        new_training_runs=0, new_Codex_calls=0, new_target_forward_passes=0, new_TOF_fits=0,
        new_environments_downloads_installations=0, RaSR_changed=False, legacy_defaults_changed=False,
        independent_final_calibration=False, stable_incremental_benefit_established=False,
        original_data_overwritten=False, github_uploaded=False, limitations=record['limitations'],
        files_sha256={str(p): recovery.sha(p) for p in files + [args.output / 'source-validation.pkl'] +
            [args.output / arm / name for arm in ARMS for name in ('source-scores.npz', 'continuous_scores.npz')]})
    immutable_json(args.output / 'completion.json', completion)
    immutable_json(records / (PREFIX + 'completion.json'), completion)
    print('SAVED LOCAL ' + json.dumps(entry), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=['prepare', 'calibrate', 'lock', 'confirm', 'save'], required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'rasr_research/runs/source-p99-us-mt-20261126')
    args = parser.parse_args(); args.output = args.output.resolve(); args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); record = prepare(args)
    if args.action != 'prepare':
        globals()[args.action](args, record)


if __name__ == '__main__':
    main()
