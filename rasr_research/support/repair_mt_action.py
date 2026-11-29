"""One authorized action-only MT B0/B3 control; original training unchanged."""
# Resolve imports identically for direct CLI and python -m launches.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_PROJECT_ROOT = _LayoutPath(__file__).resolve().parents[2]
_layout_sys.path.insert(0, str(_PROJECT_ROOT))
_layout_sys.path.insert(0, str(_PROJECT_ROOT / "SmartGen"))

import argparse
import gc
import hashlib
import json
import shutil
import sys
from collections import Counter
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from pathlib import Path

import numpy as np
import torch
import rasr_research.support.recover_mt_protocol as recovery
import baseline1 as base
from experiment import atomic_write_json
from rasr_research.support.repair_tof_mt import immutable_json
from rasr_research.support.seal_tof_mt import verify_scores

ROOT = recovery.ROOT
ARMS = ('historical', 'B3')
PREFIX = 'us-mt-action-input-20261126-'


def project(rows):
    """Same truncation/padding as baseline, without mutating source rows."""
    values = np.asarray([(list(row) + [268] * 40)[:40][3::4] for row in rows], dtype=np.int64)
    assert values.ndim == 2 and values.shape[1] == 10
    assert ((values >= 0) & (values <= 268)).all()
    assert (values != 268).any(axis=1).all()
    return values


@contextmanager
def action_adapter():
    """Research-scoped selection of EXISTING Dataset2; no default mutation."""
    original = base._dataset_type
    def select(new_env, input_view='legacy', seq_len=None):
        if new_env == 'multiple' and input_view == 'legacy':
            if seq_len not in (None, 10):
                raise ValueError('action-only MT requires width10')
            return base.TimeSeriesDataset2
        return original(new_env, input_view, seq_len)
    base._dataset_type = select
    try:
        yield
    finally:
        base._dataset_type = original


@contextmanager
def audit_forward(expected, repeats=1):
    """Check EVERY real forward against ordered source projections, including masks."""
    expected = np.asarray(expected, dtype=np.int64)
    original = base.TransformerAutoencoder
    position = 0
    lengths, batches = Counter(), Counter()
    digest = hashlib.sha256()
    report = {}
    def factory(*args, **kwargs):
        model = original(*args, **kwargs)
        report['model_class'] = type(model).__module__ + '.' + type(model).__name__
        report['learned_parameters'] = sum(p.numel() for p in model.parameters())
        report['state_tensor_count'] = len(model.state_dict())
        report['position_hooks_installed_before_audit'] = bool(model.embedding._forward_hooks)
        def hook(module, arguments, keywords):
            nonlocal position
            actual = arguments[0].detach().cpu().numpy().astype(np.int64)
            start = position % len(expected)
            wanted = expected[start:start + len(actual)]
            assert actual.shape == wanted.shape and np.array_equal(actual, wanted), 'Not the frozen action input/order'
            mask = keywords['src_key_padding_mask'].detach().cpu().numpy()
            assert np.array_equal(mask, actual == 268), 'Unexpected hidden target or padding'
            if not position:
                report['first_actual_forward_sample'] = actual[0].tolist()
            lengths[str(actual.shape[1])] += 1
            batches[str(len(actual))] += 1
            digest.update(actual.astype('<i8').tobytes())
            position += len(actual)
        model.register_forward_pre_hook(hook, with_kwargs=True)
        return model
    base.TransformerAutoencoder = factory
    try:
        yield report
        assert position == len(expected) * repeats, 'Incomplete actual forward coverage'
    finally:
        base.TransformerAutoencoder = original
        report.update(input_lengths=dict(lengths), batch_sizes=dict(batches), checked_rows=position,
                      every_actual_row_and_mask_verified=True, actual_input_stream_sha256=digest.hexdigest())


def protocol(args):
    assert sys.executable == '/home/heyang/miniconda3/envs/smartguard_env/bin/python'
    assert torch.__version__.split('+')[0] == '2.2.0' and torch.version.cuda == '11.8'
    old = recovery.read(ROOT / 'rasr_research/runs/fixed-position-us-mt-20261126/protocol.json')
    for name in ('SmartGen/baseline1.py', 'SmartGen/models1.py', 'SmartGen/rasr.py'):
        assert recovery.sha(ROOT / name) == old['source_sha256'][name]
    for item in old['input'].values():
        assert recovery.sha(item['path']) == item['sha256']
        assert len(recovery.load(item['path'])) == item['count']
    sources = [Path(__file__).resolve(), ROOT / 'tests/test_mt_action.py',
               *[ROOT / name for name in ('SmartGen/baseline1.py', 'SmartGen/models1.py', 'SmartGen/rasr.py',
                  'rasr_research/support/recover_mt_protocol.py', 'rasr_research/support/repair_tof_mt.py', 'rasr_research/support/seal_tof_mt.py')]]
    record = dict(version='US-MT-action-only-existing-adapter-v1', scenario='US-MT',
        authorization='Human approved exactly one action-only B0/B3 control, two final fits, zero new generation.',
        input=old['input'], historical_reference=old['historical_reference'],
        sole_intervention='Existing TimeSeriesDataset2 action column index3 instead of Dataset4 device column index2. Both width10. Same baseline.train/find_threshold/evaluate unchanged.',
        objective='Original visible-input self-reconstruction, valid-token mean CE in training and scoring. NOT hidden-target or conditional scoring.',
        architecture='Original269-token512D8head2encoder2decoder TransformerAutoencoder,14988557 parameters,63 state tensors. No PE, field embeddings, gates or new loss.',
        epochs=15, learning_rate=.001, optimizer='Adam', batch_size=32, shuffle=False, seed=2024, percentile=99,
        calibration='Original complete final normal pools used for both training and in-sample p99; NOT independent validation.',
        TOF='Original frozen297/321 pools, not paired-TOF repair.',
        RaSR_SSC_GSS_GCAD_Prompt_TOF_changed=False, new_Codex_calls=0, new_TOF_fits=0, new_final_training_runs=2,
        new_environments_downloads_installations=0, legacy_defaults_changed=False, target_test_used_to_select=False,
        runtime=dict(python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
                     device=torch.cuda.get_device_name(), threads=torch.get_num_threads()),
        source_sha256={str(p.relative_to(ROOT)): recovery.sha(p) for p in sources},
        limitations='Previously exposed target; exploratory single seed, not fresh independent confirmation. Compare B3 against BOTH archived device-only baseline and same-action B0. No within-trial test-based seed/checkpoint/threshold/score-direction selection. No failed uploads.')
    immutable_json(args.output / 'protocol.json', record)
    for name, digest in record['source_sha256'].items():
        dest = args.output / 'source-snapshot' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(ROOT / name, dest)
        assert recovery.sha(dest) == digest
    return record


def sanity(args, record):
    report = dict(target_files_accessed=False, used_for_selection=False, arms={})
    for arm, item in record['input'].items():
        rows = recovery.load(item['path'])
        actions = project(rows)
        with action_adapter():
            dataset = base.make_data('multiple', 269, item['path']).dataset
            actual = np.stack([dataset[i][0].numpy() for i in range(len(dataset))])
        assert np.array_equal(actual, actions)
        assert base._dataset_type('multiple') is base.TimeSeriesDataset4
        changed = list(rows[0]); changed[3] = (changed[3] + 1) % 268
        assert project([changed])[0, 0] != actions[0, 0]
        assert changed[2::4] == list(rows[0])[2::4]
        report['arms'][arm] = dict(rows=len(rows), all_source_action_rows_verified=True,
            source_only_counterfactual_action_change_visible_device_projection_unchanged=True,
            action_ids_observed=sorted(set(actions[actions != 268].tolist())))
    immutable_json(args.output / 'source-sanity.json', report)
    print('SOURCE ACTION ADAPTER VERIFIED; NO TARGET READ', flush=True)


def fit(args, record):
    assert (args.output / 'source-sanity.json').exists() and not (args.output / 'lock.json').exists()
    for arm, item in record['input'].items():
        folder = args.output / arm; folder.mkdir(parents=True, exist_ok=True)
        receipt = folder / 'calibration.json'
        if receipt.exists():
            saved = recovery.read(receipt)
            assert saved['checkpoint_sha256'] == recovery.sha(folder / 'detector.pth')
            assert saved['protocol_sha256'] == recovery.sha(args.output / 'protocol.json')
            continue
        assert not (folder / 'detector.pth').exists(), 'Preserve incomplete training'
        expected = project(recovery.load(item['path']))
        with (folder / 'training-calibration.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
            base.setup_seed(2024)
            with action_adapter(), audit_forward(expected, 15) as training:
                base.train('multiple', 269, 15, item['path'], str(folder / 'detector.pth'), 10)
            with action_adapter(), audit_forward(expected) as calibration:
                threshold = base.find_threshold('multiple', 269, item['path'], str(folder / 'detector.pth'), 10, 99,
                    scores_path=folder / 'calibration-scores.npz')
        for trace in (training, calibration):
            assert trace['model_class'] == 'models1.TransformerAutoencoder'
            assert trace['learned_parameters'] == 14988557 and trace['state_tensor_count'] == 63
            assert not trace['position_hooks_installed_before_audit']
            assert set(trace['input_lengths']) == {'10'}
        assert sum(training['input_lengths'].values()) == 15 * ((len(expected) + 31) // 32)
        state = torch.load(folder / 'detector.pth', map_location='cpu')
        reference = torch.load(ROOT / 'rasr_research/runs/stability-us-mt-20261126/evaluation' / arm / 'detector.pth', map_location='cpu')
        assert {k: tuple(v.shape) for k, v in state.items()} == {k: tuple(v.shape) for k, v in reference.items()}
        atomic_write_json(folder / 'training-trace.json', training)
        atomic_write_json(folder / 'calibration-trace.json', calibration)
        immutable_json(receipt, dict(threshold=float(threshold), normal_count=len(expected), input_sha256=item['sha256'],
            checkpoint_sha256=recovery.sha(folder / 'detector.pth'), protocol_sha256=recovery.sha(args.output / 'protocol.json'),
            in_sample_calibration=True, parameter_shapes_identical_to_device_checkpoint=True,
            evidence_sha256={name: recovery.sha(folder / name) for name in
                ('training-calibration.log', 'training-trace.json', 'calibration-trace.json', 'calibration-scores.npz')}))
        print('TRAINED ' + arm + ' threshold=' + str(threshold), flush=True)
        del state, reference; gc.collect(); torch.cuda.empty_cache()


def lock(args, record):
    assert not (args.output / 'evaluation-start.json').exists()
    files = [args.output / name for name in ('protocol.json', 'source-sanity.json')]
    for arm in ARMS:
        cal = recovery.read(args.output / arm / 'calibration.json')
        assert cal['protocol_sha256'] == recovery.sha(args.output / 'protocol.json')
        assert cal['checkpoint_sha256'] == recovery.sha(args.output / arm / 'detector.pth')
        files.extend(args.output / arm / name for name in ('calibration.json', 'detector.pth', *cal['evidence_sha256']))
    files.extend(args.output / 'source-snapshot' / name for name in record['source_sha256'])
    immutable_json(args.output / 'lock.json', dict(files_sha256={str(p): recovery.sha(p) for p in files},
        target_confirmation_exists=False, previous_target_exposure=True, no_within_trial_test_selection=True))
    print('LOCKED TWO ACTION MODELS BEFORE THIS TARGET SCORING', flush=True)


def check_lock(args):
    for path, digest in recovery.read(args.output / 'lock.json')['files_sha256'].items():
        assert recovery.sha(path) == digest


def confirm(args, record):
    assert not (args.output / 'confirmation.json').exists(), 'One locked scoring only'
    check_lock(args)
    target_hashes = recovery.read(ROOT / 'rasr_research/runs/scaled-position-us-mt-20261126/target-file-hashes.json')
    for name, digest in target_hashes.items():
        assert recovery.sha(args.source / name) == digest
    normal_path = args.source / 'SmartGen/IoT_data/us/multiple/split_test.pkl'
    attack_path = args.source / 'SmartGen/attack/us/labeled_us_multiple_attack_tv.pkl'
    normal = recovery.load(normal_path); attack = recovery.load(attack_path)
    assert len(normal) == len(attack) == 3209 and all(int(x[1]) == 1 for x in attack)
    expected = project(normal + [x[0] for x in attack])
    start_path = args.output / 'evaluation-start.json'
    if not start_path.exists():
        immutable_json(start_path, dict(pre_target_lock_commit=recovery.git(ROOT, 'rev-parse', 'HEAD').decode().strip(),
            protocol_sha256=recovery.sha(args.output / 'protocol.json'), lock_sha256=recovery.sha(args.output / 'lock.json')))
    result = dict(recovery.read(start_path), arms={}, target_file_hashes=target_hashes, limitations=record['limitations'])
    assert result['protocol_sha256'] == recovery.sha(args.output / 'protocol.json')
    assert result['lock_sha256'] == recovery.sha(args.output / 'lock.json')
    names = ('TP', 'TN', 'FP', 'FN', 'FPR', 'FNR', 'recall', 'precision', 'accuracy', 'f1_score')
    for arm in ARMS:
        folder = args.output / arm; cal = recovery.read(folder / 'calibration.json')
        receipt = folder / 'evaluation-receipt.json'
        if receipt.exists():
            saved = recovery.read(receipt)
            assert saved['lock_sha256'] == result['lock_sha256'] and saved['protocol_sha256'] == result['protocol_sha256']
            assert saved['result']['scores_sha256'] == recovery.sha(folder / 'continuous_scores.npz')
            result['arms'][arm] = saved['result']
            continue
        assert not (folder / 'continuous_scores.npz').exists(), 'Preserve partial scoring'
        with (folder / 'evaluation.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
            with action_adapter(), audit_forward(expected) as trace:
                value = base.evaluate('multiple', 269, str(attack_path), str(normal_path), str(folder / 'detector.pth'), 10,
                    cal['threshold'], scores_path=folder / 'continuous_scores.npz', detailed=True)
        metrics = {k: float(v) for k, v in zip(names, value['threshold_metrics'])}
        metrics.update({k: float(value[k]) for k in ('auroc', 'auprc')})
        assert value['observed_input_lengths'] == [10]
        proof = verify_scores(np.load(folder / 'continuous_scores.npz'), metrics, cal['threshold'])
        atomic_write_json(folder / 'evaluation-trace.json', trace)
        result['arms'][arm] = dict(metrics=metrics, calibration=cal, score_verification=proof,
            scores_sha256=recovery.sha(folder / 'continuous_scores.npz'), evaluation_trace_sha256=recovery.sha(folder / 'evaluation-trace.json'))
        immutable_json(receipt, dict(protocol_sha256=result['protocol_sha256'], lock_sha256=result['lock_sha256'], result=result['arms'][arm]))
        print('CONFIRM ' + arm + ' ' + json.dumps(metrics), flush=True)
        gc.collect(); torch.cuda.empty_cache()
    result['B3_minus_archived_Gen_GCAD_F1'] = result['arms']['B3']['metrics']['f1_score'] - record['historical_reference']['f1_score']
    result['B3_minus_same_action_B0_F1'] = result['arms']['B3']['metrics']['f1_score'] - result['arms']['historical']['metrics']['f1_score']
    immutable_json(args.output / 'confirmation.json', result)


def save(args, record):
    check_lock(args)
    result = recovery.read(args.output / 'confirmation.json')
    assert result['lock_sha256'] == recovery.sha(args.output / 'lock.json')
    for arm, item in result['arms'].items():
        folder = args.output / arm
        assert recovery.sha(folder / 'continuous_scores.npz') == item['scores_sha256']
        assert recovery.sha(folder / 'evaluation-trace.json') == item['evaluation_trace_sha256']
        verify_scores(np.load(folder / 'continuous_scores.npz'), item['metrics'], item['calibration']['threshold'])
    above = result['B3_minus_archived_Gen_GCAD_F1'] > 0
    same = result['B3_minus_same_action_B0_F1'] > 0
    entry = dict(id='US-MT-B3-action-input-seed2024', scenario='US-MT', status='formal' if above else 'supporting-not-above-baseline',
        metrics=result['arms']['B3']['metrics'], Gen_GCAD_reference_metrics=record['historical_reference'],
        same_action_Gen_GCAD_metrics=result['arms']['historical']['metrics'], above_archive=above, above_same_action_control=same,
        f1_gain_percentage_points=100 * result['B3_minus_archived_Gen_GCAD_F1'],
        same_action_f1_gain_percentage_points=100 * result['B3_minus_same_action_B0_F1'],
        protocol_changed=record['sole_intervention'], independent_final_calibration=False, stable_incremental_benefit_established=False,
        pre_target_lock_commit=result['pre_target_lock_commit'], new_Codex_calls=0, new_environments_downloads_installations=0,
        github_uploaded=False, result=str((args.output / 'confirmation.json').relative_to(ROOT)),
        result_sha256=recovery.sha(args.output / 'confirmation.json'), evidence_type=record['limitations'])
    records = ROOT / 'rasr_research/formal_records'; registry = recovery.read(records / 'registry.json')
    existing = [x for key in ('formal_groups', 'supporting_groups') for x in registry.get(key, []) if x['id'] == entry['id']]
    if existing:
        assert existing == [entry]
    else:
        registry.setdefault('formal_groups' if above else 'supporting_groups', []).append(entry)
        atomic_write_json(records / 'registry.json', registry)
    immutable_json(args.output / 'saved-entry.json', entry)
    files = [args.output / name for name in ('protocol.json', 'source-sanity.json', 'lock.json', 'confirmation.json', 'evaluation-start.json', 'saved-entry.json')]
    files.extend(args.output / arm / name for arm in ARMS for name in ('calibration.json', 'training-trace.json', 'calibration-trace.json', 'evaluation-trace.json', 'evaluation-receipt.json', 'training-calibration.log', 'evaluation.log'))
    for path in files:
        destination = records / (PREFIX + str(path.relative_to(args.output)).replace('/', '-'))
        if destination.exists():
            assert recovery.sha(destination) == recovery.sha(path)
        else:
            shutil.copyfile(path, destination)
    completion = dict(completed=True, objective_above_archived_Gen_GCAD_achieved=above, above_same_action_B0=same,
        metrics={arm: x['metrics'] for arm, x in result['arms'].items()}, new_training_runs=2, new_Codex_calls=0,
        new_environments_downloads_installations=0, RaSR_algorithm_changed=False, original_data_overwritten=False,
        legacy_defaults_changed=False, global_adoption=False, github_uploaded=False,
        stable_incremental_benefit_established=False, limitations=record['limitations'],
        files_sha256={str(p): recovery.sha(p) for p in files + [args.output / arm / name for arm in ARMS
            for name in ('detector.pth', 'continuous_scores.npz', 'calibration-scores.npz')]})
    immutable_json(args.output / 'completion.json', completion)
    immutable_json(records / (PREFIX + 'completion.json'), completion)
    print('SAVED LOCAL ' + json.dumps(entry), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=['prepare', 'sanity', 'fit', 'lock', 'confirm', 'save'], required=True)
    parser.add_argument('--source', type=Path, default=Path('/home/heyang/projects/SmartGen_GCAD'))
    parser.add_argument('--output', type=Path, default=ROOT / 'rasr_research/runs/action-input-us-mt-20261126')
    args = parser.parse_args(); args.output = args.output.resolve(); args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); record = protocol(args)
    if args.action != 'prepare':
        globals()[args.action](args, record)


if __name__ == '__main__':
    main()
