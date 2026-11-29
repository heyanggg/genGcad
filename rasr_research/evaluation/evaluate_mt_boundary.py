"""One human-approved float32-relative boundary control, cached scores only.

This is an opt-in decision-protocol change, not a claimed RaSR algorithm fix.
No training, calibration fitting, generation, tolerance search or model forwards.
"""
# Resolve imports identically for direct CLI and python -m launches.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_PROJECT_ROOT = _LayoutPath(__file__).resolve().parents[2]
_layout_sys.path.insert(0, str(_PROJECT_ROOT))
_layout_sys.path.insert(0, str(_PROJECT_ROOT / "SmartGen"))

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
import rasr_research.support.recover_mt_protocol as recovery
from rasr_research.support.repair_tof_mt import immutable_json
from rasr_research.support.seal_tof_mt import verify_scores
from experiment import atomic_write_json

ROOT = recovery.ROOT
ARMS = ('historical', 'B3')
RTOL = float(np.finfo(np.float32).eps)
PREFIX = 'us-mt-float-boundary-20261126-'


def boundary_decision(scores, threshold):
    scores = np.asarray(scores, dtype=np.float64)
    threshold = float(threshold)
    if not np.isfinite(scores).all() or not np.isfinite(threshold) or threshold < 0 or (scores < 0).any():
        raise ValueError('Expected finite nonnegative reconstruction scores and threshold')
    margin = RTOL * abs(threshold)  # Fixed relative float32 epsilon, absolute tolerance zero.
    close = np.abs(scores - threshold) <= margin
    predictions = ((scores >= threshold) | close).astype(np.int64)
    return predictions, close, margin


def metrics_from_predictions(labels, scores, predictions):
    labels = np.asarray(labels); predictions = np.asarray(predictions)
    assert set(np.unique(labels)) == {0, 1} and set(np.unique(predictions)) <= {0, 1}
    counts = {name: int(((labels == truth) & (predictions == predicted)).sum())
        for name, truth, predicted in [('TP', 1, 1), ('TN', 0, 0), ('FP', 0, 1), ('FN', 1, 0)]}
    tp, tn, fp, fn = [counts[k] for k in ('TP', 'TN', 'FP', 'FN')]
    return dict(counts, precision=tp / (tp + fp) if tp + fp else 0., recall=tp / (tp + fn),
        FPR=fp / (tn + fp), FNR=fn / (tp + fn), accuracy=(tp + tn) / len(labels),
        f1_score=2 * tp / (2 * tp + fp + fn), auroc=float(roc_auc_score(labels, scores)),
        auprc=float(average_precision_score(labels, scores)))


def verify_boundary(saved, metrics, threshold):
    labels, scores, predictions = saved['labels'], saved['scores'], saved['predictions']
    assert float(saved['threshold'][0]) == threshold
    assert float(saved['rtol'][0]) == RTOL and float(saved['atol'][0]) == 0.
    assert labels.shape == scores.shape == predictions.shape == saved['boundary_mask'].shape
    # Independent one-sided gap expression, not a call to boundary_decision.
    margin = abs(threshold) * float(np.finfo(np.float32).eps)
    independent = (np.maximum(threshold - scores, 0.) <= margin).astype(np.int64)
    assert np.array_equal(independent, predictions)
    assert np.array_equal(saved['boundary_mask'], np.abs(scores - threshold) <= margin)
    assert not ((predictions == 0) & (scores >= threshold)).any()
    effective = threshold - margin
    assert float(saved['effective_threshold'][0]) == effective
    assert np.array_equal(predictions, (scores >= effective).astype(np.int64))
    # Existing metric checker receives EXPLICIT effective cut, never a disguised nominal p99.
    proof = verify_scores(dict(labels=labels, scores=scores, predictions=predictions,
        threshold=np.asarray([effective])), metrics, effective)
    return dict(proof, original_nominal_threshold=threshold, effective_decision_cut=effective,
        rtol=RTOL, atol=0., independent_gap_rule_verified=True)


def prepare(args):
    prior = ROOT / 'rasr_research/runs/source-p99-us-mt-20261126'
    old_protocol = recovery.read(prior / 'protocol.json'); old_result = recovery.read(prior / 'confirmation.json')
    for path, digest in recovery.read(prior / 'lock.json')['files_sha256'].items():
        assert recovery.sha(path) == digest
    sources = ['rasr_research/evaluation/evaluate_mt_boundary.py', 'tests/test_mt_float_boundary.py',
        'rasr_research/support/recover_mt_protocol.py', 'rasr_research/support/repair_tof_mt.py', 'rasr_research/support/seal_tof_mt.py',
        'SmartGen/baseline1.py', 'SmartGen/models1.py', 'SmartGen/rasr.py']
    for name in ('SmartGen/baseline1.py', 'SmartGen/models1.py', 'SmartGen/rasr.py'):
        assert recovery.sha(ROOT / name) == old_protocol['source_sha256'][name]
    arms = {}
    normal_impact = dict(target_score_arrays_opened=False, rule_selection_from_normal_impact=False, arms={})
    for arm, item in old_result['arms'].items():
        cal = item['calibration']; source_scores = prior / arm / 'source-scores.npz'
        cached = prior / arm / 'continuous_scores.npz'
        assert recovery.sha(source_scores) == cal['scores_sha256'] and recovery.sha(cached) == item['scores_sha256']
        values = np.load(source_scores)['scores']
        predictions, close, margin = boundary_decision(values, cal['threshold'])
        normal_impact['arms'][arm] = dict(source_normal_count=len(values),
            old_flagged=int((values >= cal['threshold']).sum()), new_flagged=int(predictions.sum()),
            newly_flagged=int(((values < cal['threshold']) & (predictions == 1)).sum()),
            boundary_rows=int(close.sum()), margin=margin,
            p99_is_not_a_one_percent_FPR_guarantee_in_presence_of_ties=True)
        arms[arm] = dict(checkpoint=old_protocol['arms'][arm]['checkpoint'], checkpoint_sha256=item['reused_checkpoint_sha256'],
            nominal_threshold=cal['threshold'], absolute_margin=margin, effective_decision_cut=cal['threshold'] - margin,
            source_scores=str(source_scores), source_scores_sha256=cal['scores_sha256'],
            cached_scores=str(cached), cached_scores_sha256=item['scores_sha256'], old_strict_metrics=item['metrics'])
    record = dict(version='US-MT-fixed-float32-relative-boundary-v1', scenario='US-MT',
        authorization='Human explicitly approved one B0/B3 uniform relative-float32 boundary control; no other experiment.',
        rule='anomaly iff score>=nominal_p99 OR abs(score-nominal_p99)<=eps(float32)*abs(nominal_p99); rtol=eps(float32),atol=0',
        rtol=RTOL, atol=0., percentile=99, calibration_count=2322,
        effective_cut_is_disclosed=True, tolerance_grid_or_search=False,
        hypothesis_informed_by_previous_target_boundary_observation=True,
        parameters_fixed_before_this_confirmation=True, independent_final_calibration=False,
        source_calibration_exposure=dict(rows_entered_SSC=2322, original_rows_entered_Prompt=17),
        prior_protocol_sha256=recovery.sha(prior / 'protocol.json'), prior_result_sha256=recovery.sha(prior / 'confirmation.json'),
        historical_reference=old_protocol['historical_reference'], arms=arms,
        new_training_runs=0, new_Codex_calls=0, new_TOF_fits=0, new_model_forwards=0,
        new_environments_downloads_installations=0, legacy_defaults_changed=False,
        source_sha256={name: recovery.sha(ROOT / name) for name in sources},
        limitations='Exploratory decision-protocol change proposed AFTER observing target-boundary errors. Not independent confirmation or proof of a numerical bug, relationship reasoning, or RaSR incremental benefit. Source validation was exposed to SSC/Prompt. Keep nominal thresholds and raw scores unchanged; disclose equivalent lower decision cuts. Compare B3 to SAME-rule B0 as well as old archive. No within-trial tolerance/percentile/seed/checkpoint search. No global adoption.')
    immutable_json(args.output / 'protocol.json', record)
    immutable_json(args.output / 'source-normal-impact.json', normal_impact)
    for name, digest in record['source_sha256'].items():
        destination = args.output / 'source-snapshot' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(ROOT / name, destination)
        assert recovery.sha(destination) == digest
    return record


def lock(args, record):
    assert not (args.output / 'evaluation-start.json').exists()
    files = [args.output / name for name in ('protocol.json', 'source-normal-impact.json')]
    files.extend(args.output / 'source-snapshot' / name for name in record['source_sha256'])
    hashes = {str(p): recovery.sha(p) for p in files}
    for item in record['arms'].values():
        hashes.update({item['checkpoint']: item['checkpoint_sha256'], item['source_scores']: item['source_scores_sha256'],
                       item['cached_scores']: item['cached_scores_sha256']})
    for path, digest in hashes.items():
        assert recovery.sha(path) == digest
    immutable_json(args.output / 'lock.json', dict(files_sha256=hashes,
        target_score_arrays_opened_by_this_trial=False, boundary_rule_fixed=True, previous_target_exposure=True))
    print('LOCKED UNIFORM FLOAT32 BOUNDARY RULE', flush=True)


def check_lock(args):
    for path, digest in recovery.read(args.output / 'lock.json')['files_sha256'].items():
        assert recovery.sha(path) == digest


def confirm(args, record):
    assert not (args.output / 'confirmation.json').exists(), 'One fixed-rule confirmation only'
    check_lock(args)
    for name in ('protocol.json', 'lock.json'):
        tracked = 'rasr_research/formal_records/' + PREFIX + name
        committed = json.loads(recovery.git(ROOT, 'show', 'HEAD:' + tracked).decode())
        assert committed == recovery.read(args.output / name), 'Commit protocol AND lock before confirmation'
    start = dict(pre_confirmation_commit=recovery.git(ROOT, 'rev-parse', 'HEAD').decode().strip(),
        protocol_sha256=recovery.sha(args.output / 'protocol.json'), lock_sha256=recovery.sha(args.output / 'lock.json'))
    immutable_json(args.output / 'evaluation-start.json', start)
    result = dict(start, arms={}, limitations=record['limitations'], new_model_forwards=0,
        new_training_runs=0, new_Codex_calls=0, hypothesis_informed_by_prior_target_results=True)
    for arm, item in record['arms'].items():
        old = np.load(item['cached_scores']); threshold = item['nominal_threshold']
        verify_scores(old, item['old_strict_metrics'], threshold)
        labels, scores = old['labels'], old['scores']
        assert len(labels) == 6418 and int((labels == 0).sum()) == int((labels == 1).sum()) == 3209
        predictions, boundary, margin = boundary_decision(scores, threshold)
        metrics = metrics_from_predictions(labels, scores, predictions)
        folder = args.output / arm; folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'continuous_scores.npz'
        assert not path.exists(), 'Do not overwrite previous output'
        np.savez_compressed(path, labels=labels, scores=scores, predictions=predictions,
            threshold=np.asarray([threshold]), rtol=np.asarray([RTOL]), atol=np.asarray([0.]),
            effective_threshold=np.asarray([threshold - margin]), boundary_mask=boundary)
        proof = verify_boundary(np.load(path), metrics, threshold)
        changed = predictions != old['predictions']
        result['arms'][arm] = dict(metrics=metrics, nominal_threshold=threshold, absolute_margin=margin,
            effective_decision_cut=threshold - margin, score_verification=proof,
            changed_normal_predictions=int(changed[labels == 0].sum()),
            changed_attack_predictions=int(changed[labels == 1].sum()),
            changes_are_normal_to_anomaly_only=bool((old['predictions'][changed] == 0).all()),
            unchanged_continuous_scores=True, scores_sha256=recovery.sha(path),
            original_checkpoint_sha256=item['checkpoint_sha256'], original_scores_sha256=item['cached_scores_sha256'])
        assert metrics['auroc'] == item['old_strict_metrics']['auroc']
        assert metrics['auprc'] == item['old_strict_metrics']['auprc']
        print('CONFIRM ' + arm + ' ' + json.dumps(result['arms'][arm]), flush=True)
    result['B3_minus_archive_F1'] = result['arms']['B3']['metrics']['f1_score'] - record['historical_reference']['f1_score']
    result['B3_minus_same_rule_B0_F1'] = result['arms']['B3']['metrics']['f1_score'] - result['arms']['historical']['metrics']['f1_score']
    result['RaSR_incremental_benefit_established'] = False
    immutable_json(args.output / 'confirmation.json', result)


def save(args, record):
    check_lock(args)
    result = recovery.read(args.output / 'confirmation.json')
    assert result['protocol_sha256'] == recovery.sha(args.output / 'protocol.json')
    assert result['lock_sha256'] == recovery.sha(args.output / 'lock.json')
    for arm, item in result['arms'].items():
        path = args.output / arm / 'continuous_scores.npz'
        assert recovery.sha(path) == item['scores_sha256']
        verify_boundary(np.load(path), item['metrics'], item['nominal_threshold'])
    above = result['B3_minus_archive_F1'] > 0; same = result['B3_minus_same_rule_B0_F1'] > 0
    entry = dict(id='US-MT-B3-source-p99-float32-boundary-seed2024', scenario='US-MT',
        status='formal' if above else 'supporting-not-above-baseline',
        formal_label_caveat='Human-designated above-HISTORICAL group only; must also compare same-rule B0. Not a confirmatory or causal RaSR-benefit claim.',
        metrics=result['arms']['B3']['metrics'], Gen_GCAD_reference_metrics=record['historical_reference'],
        same_rule_Gen_GCAD_metrics=result['arms']['historical']['metrics'], above_archive=above, above_same_rule_control=same,
        f1_gain_percentage_points=100 * result['B3_minus_archive_F1'],
        same_rule_f1_gain_percentage_points=100 * result['B3_minus_same_rule_B0_F1'],
        protocol_changed='Real-source2322-row p99 plus fixed float32-relative boundary inclusion; original device models and raw scores unchanged.',
        rtol=RTOL, atol=0., independent_final_calibration=False, stable_incremental_benefit_established=False,
        hypothesis_informed_by_previous_target_results=True, new_training_runs=0, new_Codex_calls=0,
        github_uploaded=False, result=str((args.output / 'confirmation.json').relative_to(ROOT)),
        result_sha256=recovery.sha(args.output / 'confirmation.json'), evidence_type=record['limitations'])
    records = ROOT / 'rasr_research/formal_records'; registry = recovery.read(records / 'registry.json')
    existing = [r for key in ('formal_groups', 'supporting_groups') for r in registry.get(key, []) if r['id'] == entry['id']]
    if existing:
        assert existing == [entry]
    else:
        registry.setdefault('formal_groups' if above else 'supporting_groups', []).append(entry)
        atomic_write_json(records / 'registry.json', registry)
    immutable_json(args.output / 'saved-entry.json', entry)
    files = [args.output / name for name in ('protocol.json', 'source-normal-impact.json', 'lock.json',
        'evaluation-start.json', 'confirmation.json', 'saved-entry.json')]
    for path in files:
        destination = records / (PREFIX + path.name)
        if destination.exists():
            assert recovery.sha(destination) == recovery.sha(path)
        else:
            shutil.copyfile(path, destination)
    completion = dict(completed=True, above_historical_archive=above, above_same_rule_B0=same,
        RaSR_incremental_benefit_established=False, metrics={arm: item['metrics'] for arm, item in result['arms'].items()},
        new_training_runs=0, new_Codex_calls=0, new_model_forwards=0, new_TOF_fits=0,
        new_environments_downloads_installations=0, RaSR_changed=False, legacy_defaults_changed=False,
        independent_final_calibration=False, original_data_overwritten=False, github_uploaded=False,
        limitations=record['limitations'], files_sha256={str(p): recovery.sha(p) for p in files +
            [args.output / arm / 'continuous_scores.npz' for arm in ARMS]})
    immutable_json(args.output / 'completion.json', completion)
    immutable_json(records / (PREFIX + 'completion.json'), completion)
    print('SAVED LOCAL ' + json.dumps(entry), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=['prepare', 'lock', 'confirm', 'save'], required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'rasr_research/runs/float-boundary-us-mt-20261126')
    args = parser.parse_args(); args.output = args.output.resolve(); args.output.mkdir(parents=True, exist_ok=True)
    record = prepare(args)
    if args.action != 'prepare':
        globals()[args.action](args, record)


if __name__ == '__main__':
    main()
