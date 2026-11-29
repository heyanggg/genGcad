"""Normal-only training-stability trial in the EXISTING smartguard runtime.

Four predeclared recipes; one locked evaluation, never target-F1 selection.
No RaSR, generator, input representation, model capacity or loss changes.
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
import math
import shutil
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

import rasr_research.support.recover_mt_protocol as recovery
import rasr_research.support.tune_mt_batch as batch_trial
from experiment import atomic_pickle_dump, atomic_write_json
from rasr_research.evaluation.tune_detector import coverage_split

ROOT = recovery.ROOT
SEEDS = (2024, 2025, 2026)
RECIPES = ('reference', 'balanced_ordered', 'balanced_shuffled', 'balanced_shuffled_tail_average')


class BalancedBatches(Sampler):
    """Every row exactly once per epoch; local RNG does not reseed dropout."""
    def __init__(self, count, steps, seed, shuffle):
        if not 1 <= steps <= count:
            raise ValueError('Need between one and count nonempty batches')
        self.count, self.steps, self.seed, self.shuffle = count, steps, seed, shuffle
        self.epoch = 0

    def __len__(self):
        return self.steps

    def __iter__(self):
        indices = np.arange(self.count)
        if self.shuffle:
            np.random.RandomState(self.seed + self.epoch).shuffle(indices)
        self.epoch += 1
        return iter([part.tolist() for part in np.array_split(indices, self.steps)])


def update_average(average, state, count):
    """Average only checkpoints from the same training trajectory."""
    if count == 0:
        return {key: value.detach().cpu().clone() for key, value in state.items()}
    assert set(average) == set(state)
    for key, value in state.items():
        value = value.detach().cpu()
        if value.is_floating_point():
            average[key].add_((value - average[key]) / (count + 1))
        else:
            assert torch.equal(value, average[key]), 'Cannot average changed nonfloating state'
    return average


def exact_normal_scores(model, loader, device, seq_len=10, vocab=269):
    """Match legacy batch1 eval with autograd enabled (no no_grad fastpath)."""
    model.eval()
    criterion = torch.nn.CrossEntropyLoss(reduction='none')
    values = []
    with torch.enable_grad():
        for src, padding_mask, valid in loader:
            assert len(src) == 1, 'Preserve legacy single-row inference'
            src, padding_mask, valid = src.to(device), padding_mask.to(device), valid.to(device)
            output = model(src, src_key_padding_mask=padding_mask)
            element = criterion(output.view(-1, vocab), src.long().view(-1))
            loss = (element.reshape(-1, seq_len) * valid).sum() / valid.sum()
            values.append(loss.item())
    values = np.asarray(values, dtype=np.float64)
    assert len(values) and np.isfinite(values).all()
    return values


def normal_statistics(training, validation):
    threshold = float(np.percentile(training, 99))
    flags = np.asarray(validation) >= threshold  # equality is anomalous in legacy
    return {'threshold': threshold, 'validation_false_positives': int(flags.sum()),
            'validation_count': len(flags), 'validation_FPR': float(flags.mean()),
            'normal_mean_loss': float(np.mean(validation)),
            'training_normal_count': len(training), 'target_test_accessed': False}


def choose(observations):
    candidates = []
    expected = {(arm, seed) for arm in ('historical', 'B3') for seed in SEEDS}
    for recipe in RECIPES:
        folds = [row for row in observations if row['recipe'] == recipe]
        assert len(folds) == 6 and {(row['arm'], row['seed']) for row in folds} == expected
        # Both arms and folds equal weight. The nominal false-alarm budget is1%.
        excess = [max(0., row['validation_FPR'] - .01) for row in folds]
        candidates.append({'recipe': recipe, 'mean_excess_normal_FPR': float(np.mean(excess)),
                           'worst_normal_FPR': max(row['validation_FPR'] for row in folds),
                           'mean_normal_loss': float(np.mean([row['normal_mean_loss'] for row in folds])),
                           'folds': folds})
    return sorted(candidates, key=lambda row: (row['mean_excess_normal_FPR'], row['worst_normal_FPR'],
                                               row['mean_normal_loss'], RECIPES.index(row['recipe'])))


def protocol(args, sources):
    original = recovery.read(args.formal / 'protocol.json')['datasets']['us']
    b3 = recovery.read(args.formal / 'us/seed-2024/B3/result.json')
    paths = {'historical': Path(original['baseline_reevaluation']['input']),
             'B3': args.formal / 'us/seed-2024/B3/runtime' / b3['tof']['output_path']}
    prior = recovery.read(args.reference / 'protocol.json')
    assert torch.__version__.split('+')[0] == '2.2.0' and torch.version.cuda == '11.8'
    assert Path(__import__('sys').executable).resolve() == Path('/home/heyang/miniconda3/envs/smartguard_env/bin/python').resolve()
    inputs = {arm: {'path': str(path), 'sha256': recovery.sha(path), 'count': len(recovery.load(path))}
              for arm, path in paths.items()}
    assert inputs == prior['input'], 'Do not reuse reference CV on different inputs'
    record = {
        'version': 'normal-only-MT-training-stability-v1', 'recipes': list(RECIPES), 'cv_seeds': list(SEEDS),
        'input': inputs, 'reference_CV_protocol_sha256': recovery.sha(args.reference / 'protocol.json'),
        'selection': 'Minimize equal-fold-and-arm mean excess held-out normal FPR above1%, then worst-fold FPR, then normal NLL, then simpler recipe. Calibration is training-normal p99; no anomaly proxies.',
        'balanced_batch_steps': 'ceil(historical-arm training rows/32) for BOTH arms; all rows once per epoch, no singleton tail, no row dropping',
        'shuffle': 'Local NumPy RandomState(seed+zero-based epoch); does not reseed model/dropout RNG',
        'tail_average': 'Arithmetic average of epochs11..15 within one shuffled trajectory; no seed ensemble; original single-model capacity',
        'reference_recipe': 'Original ordered batch32, original15 epochs; reuse saved checkpoints after data/fold/hash proof',
        'epochs': 15, 'learning_rate': .001, 'optimizer': 'Adam', 'percentile': 99, 'final_seed': 2024,
        'architecture': 'Unchanged512D,8 heads,2 encoder/2 decoder; original device-only multiple adapter',
        'loss': 'Original valid-token mean cross-entropy', 'score': 'Original mean, batch1 eval with autograd enabled',
        'final_protocol': 'Complete saved normal pools used for training and in-sample p99, as historical multiple branch',
        'independent_final_calibration': False, 'target_test_files_used_for_selection': False,
        'synthetic_anomaly_proxies': False, 'previous_target_test_exposure': True,
        'new_codex_calls': 0, 'RaSR_generation_SSC_TOF_changes': False,
        'historical_reference': original['reference_metrics']['metrics'],
        'runtime': {'python': __import__('sys').executable, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                    'device': torch.cuda.get_device_name(), 'new_downloads_or_installations': 0},
        'runner_sha256': recovery.sha(Path(__file__)),
        'historical_source_sha256': {name: __import__('hashlib').sha256(code.encode()).hexdigest() for name, code in sources.items()},
        'limitations': 'Previously exposed test and generated-normal-only selection; exploratory, not fresh confirmation. Normal FPR is not anomaly recall/F1. In-sample final calibration is not independent or a conformal guarantee. All outcomes retained; failures not uploaded.'}
    destination = args.output / 'protocol.json'
    if destination.exists():
        assert recovery.read(destination) == record
    else:
        atomic_write_json(destination, record)
    return record


def train(baseline, path, folder, steps, seed, shuffle):
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'training.json'
    if receipt.exists():
        saved = recovery.read(receipt)
        assert saved['input_sha256'] == recovery.sha(path)
        assert (saved['steps_per_epoch'], saved['seed'], saved['shuffle']) == (steps, seed, shuffle)
        for name, digest in saved['checkpoint_sha256'].items():
            assert recovery.sha(folder / name) == digest
        return saved
    assert not (folder / 'detector.pth').exists(), 'Preserve partial training; do not silently overwrite'
    baseline.setup_seed(seed)
    model = baseline.TransformerAutoencoder(269, d_model=512, nhead=8, num_encoder_layers=2, num_decoder_layers=2).to(baseline.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    dataset = baseline.make_data('multiple', 269, str(path)).dataset
    sampler = BalancedBatches(len(dataset), steps, seed, shuffle)
    loader = DataLoader(dataset, batch_sampler=sampler)
    criterion = torch.nn.CrossEntropyLoss(reduction='none')
    average = None
    with (folder / 'train.log').open('w', encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
        for epoch in range(1, 16):
            model.train()
            losses = []
            for src, padding_mask, valid in loader:
                src, padding_mask, valid = src.to(baseline.device), padding_mask.to(baseline.device), valid.to(baseline.device)
                output = model(src, src_key_padding_mask=padding_mask)
                element = criterion(output.view(-1, 269), src.long().view(-1))
                loss = (element.reshape(-1, 10) * valid).sum() / valid.sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            torch.save(model.state_dict(), folder / 'detector.pth')
            if shuffle and epoch >= 11:
                average = update_average(average, model.state_dict(), epoch - 11)
            print(json.dumps({'epoch': epoch, 'steps': len(losses), 'loss': float(np.mean(losses))}), flush=True)
        if shuffle:
            torch.save(average, folder / 'tail-average.pth')
    saved = {'input_sha256': recovery.sha(path), 'training_count': len(dataset), 'steps_per_epoch': steps,
             'total_optimizer_steps': steps * 15, 'seed': seed, 'shuffle': shuffle,
             'batch_sizes': [len(part) for part in np.array_split(np.arange(len(dataset)), steps)],
             'tail_average_epochs': list(range(11, 16)) if shuffle else [],
             'checkpoint_sha256': {name: recovery.sha(folder / name) for name in
                                   (('detector.pth', 'tail-average.pth') if shuffle else ('detector.pth',))},
             'target_test_accessed': False}
    atomic_write_json(receipt, saved)
    del model, optimizer, average
    gc.collect()
    torch.cuda.empty_cache()
    return saved


def measure(baseline, checkpoint, training_path, validation_path, output):
    if (output / 'metrics.json').exists():
        saved = recovery.read(output / 'metrics.json')
        assert saved['checkpoint_sha256'] == recovery.sha(checkpoint)
        assert saved['training_sha256'] == recovery.sha(training_path)
        assert saved['validation_sha256'] == recovery.sha(validation_path)
        assert saved['scores_sha256'] == recovery.sha(output / 'normal_scores.npz')
        return saved
    output.mkdir(parents=True, exist_ok=True)
    model = baseline.TransformerAutoencoder(269).to(baseline.device)
    model.load_state_dict(torch.load(checkpoint, map_location=baseline.device))
    values = [exact_normal_scores(model, baseline.make_data('multiple', 269, str(path), batch_size=1), baseline.device)
              for path in (training_path, validation_path)]
    saved = normal_statistics(*values)
    np.savez_compressed(output / 'normal_scores.npz', training=values[0], validation=values[1])
    saved.update({'checkpoint_sha256': recovery.sha(checkpoint), 'training_sha256': recovery.sha(training_path),
                  'validation_sha256': recovery.sha(validation_path), 'scores_sha256': recovery.sha(output / 'normal_scores.npz')})
    atomic_write_json(output / 'metrics.json', saved)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return saved


def reference_checkpoint(args, arm, seed, training, validation):
    folder = args.reference / f'cv/batch-32/{arm}/seed-{seed}'
    saved = recovery.read(folder / 'metrics.json')
    assert recovery.load(folder / 'train.pkl') == training
    assert recovery.load(folder / 'validation.pkl') == validation
    assert recovery.sha(folder / 'detector.pth') == saved['checkpoint_sha256']
    return folder / 'detector.pth'


def fit(args, record, baseline):
    assert not (args.output / 'selection.json').exists(), 'Selection locked; do not retune'
    observations = []
    for seed in SEEDS:
        split = {}
        for arm, item in record['input'].items():
            assert recovery.sha(item['path']) == item['sha256']
            training, validation = coverage_split(recovery.load(item['path']), seed, feature_index=2)
            folder = args.output / f'cv/data/{arm}/seed-{seed}'
            for name, rows in (('train.pkl', training), ('validation.pkl', validation)):
                path = folder / name
                if path.exists():
                    assert recovery.load(path) == rows
                else:
                    atomic_pickle_dump(path, rows)
            split[arm] = (folder / 'train.pkl', folder / 'validation.pkl', len(training))
        steps = math.ceil(split['historical'][2] / 32)
        for arm, (training_path, validation_path, _) in split.items():
            checkpoints = {'reference': reference_checkpoint(args, arm, seed, recovery.load(training_path), recovery.load(validation_path))}
            for shuffle in (False, True):
                recipe = 'balanced_shuffled' if shuffle else 'balanced_ordered'
                folder = args.output / f'cv/training/{recipe}/{arm}/seed-{seed}'
                trained = train(baseline, training_path, folder, steps, seed, shuffle)
                print('TRAINED ' + json.dumps({'arm': arm, 'seed': seed, 'recipe': recipe, 'steps': trained['total_optimizer_steps']}), flush=True)
                checkpoints[recipe] = folder / 'detector.pth'
                if shuffle:
                    checkpoints['balanced_shuffled_tail_average'] = folder / 'tail-average.pth'
            for recipe, checkpoint in checkpoints.items():
                output = args.output / f'cv/scores/{recipe}/{arm}/seed-{seed}'
                stats = measure(baseline, checkpoint, training_path, validation_path, output)
                observations.append(dict(stats, recipe=recipe, arm=arm, seed=seed))
                print('NORMAL CV ' + json.dumps(observations[-1]), flush=True)
    candidates = choose(observations)
    atomic_write_json(args.output / 'all_candidates.json', candidates)
    selected = candidates[0]
    selection = {'recipe': selected['recipe'], 'mean_excess_normal_FPR': selected['mean_excess_normal_FPR'],
                 'worst_normal_FPR': selected['worst_normal_FPR'], 'normal_mean_loss': selected['mean_normal_loss'],
                 'candidate_count': len(RECIPES), 'new_CV_training_runs': 12, 'reused_CV_training_runs': 6,
                 'protocol_sha256': recovery.sha(args.output / 'protocol.json'),
                 'all_candidates_sha256': recovery.sha(args.output / 'all_candidates.json'),
                 'target_test_used_to_select': False, 'new_codex_calls': 0}
    atomic_write_json(args.output / 'selection.json', selection)
    print('LOCKED SELECTION ' + json.dumps(selection), flush=True)


def finalize(args, record, baseline):
    selection = recovery.read(args.output / 'selection.json')
    assert selection['protocol_sha256'] == recovery.sha(args.output / 'protocol.json')
    assert selection['all_candidates_sha256'] == recovery.sha(args.output / 'all_candidates.json')
    assert not (args.output / 'lock.json').exists(), 'Final models already locked'
    steps = math.ceil(record['input']['historical']['count'] / 32)
    for arm, item in record['input'].items():
        assert recovery.sha(item['path']) == item['sha256']
        folder = args.output / arm
        recipe = selection['recipe']
        if recipe == 'reference':
            source = ROOT / ('rasr_research/runs/recovery-us-mt-20261126/historical' if arm == 'historical'
                             else 'rasr_research/runs/recovery-us-mt-20261126-archive-aligned/B3')
            expected = ('0b4715a4e9aece65dd8bbfb4922b28af909dfd8d9958f51ee934c65179bca40a' if arm == 'historical'
                        else '46164074ff7b9861c10a79440414a00e42a3abe20be5957bfbe3383ada4e28fd')
            assert recovery.sha(source / 'detector.pth') == expected
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / 'detector.pth', folder / 'detector.pth')
            checkpoint = folder / 'detector.pth'
        else:
            train(baseline, Path(item['path']), folder, steps, 2024, recipe != 'balanced_ordered')
            checkpoint = folder / ('tail-average.pth' if recipe.endswith('tail_average') else 'detector.pth')
            if checkpoint.name != 'detector.pth':
                # Preserve the raw last checkpoint and its original training receipt.
                shutil.copyfile(folder / 'detector.pth', folder / 'last-epoch.pth')
                shutil.copyfile(checkpoint, folder / 'detector-selected.pth')
                checkpoint = folder / 'detector-selected.pth'
        # confirm() expects detector.pth; use a separate evaluation directory for averages.
        evaluate_folder = args.output / f'evaluation/{arm}'
        evaluate_folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpoint, evaluate_folder / 'detector.pth')
        with (evaluate_folder / 'calibration.log').open('w', encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
            threshold = baseline.find_threshold('multiple', 269, item['path'], str(evaluate_folder / 'detector.pth'), 10, percentage=99)
        atomic_write_json(evaluate_folder / 'calibration.json', {'threshold': float(threshold), 'recipe': recipe,
                          'normal_count': item['count'], 'in_sample_calibration': True, 'new_codex_calls': 0,
                          'source_checkpoint': str(checkpoint), 'checkpoint_sha256': recovery.sha(checkpoint)})
    files = [args.output / name for name in ('protocol.json', 'selection.json', 'all_candidates.json')]
    files.extend(args.output / f'evaluation/{arm}/{name}' for arm in ('historical', 'B3') for name in ('detector.pth', 'calibration.json'))
    assert not (args.output / 'evaluation/confirmation.json').exists()
    atomic_write_json(args.output / 'lock.json', {'files_sha256': {str(path): recovery.sha(path) for path in files},
                                               'target_confirmation_exists': False, 'target_test_used_to_select': False})
    # Existing evaluator can be reused, without changing any prior result.
    for name in ('protocol.json', 'selection.json', 'lock.json'):
        shutil.copyfile(args.output / name, args.output / 'evaluation' / name)


def save(args, record):
    result = args.output / 'evaluation/confirmation.json'
    confirmed = recovery.read(result)
    assert confirmed['lock_sha256'] == recovery.sha(args.output / 'lock.json')
    assert confirmed['protocol_sha256'] == recovery.sha(args.output / 'protocol.json')
    for path, digest in recovery.read(args.output / 'lock.json')['files_sha256'].items():
        assert recovery.sha(path) == digest
    metrics, reference = confirmed['arms']['B3']['metrics'], record['historical_reference']
    entry = {'id': 'US-MT-B3-normal-FPR-stability-tuned-seed2024', 'scenario': 'US-MT',
             'status': 'formal' if metrics['f1_score'] > reference['f1_score'] else 'supporting-not-above-baseline',
             'metrics': metrics, 'Gen_GCAD_reference_metrics': reference,
             'common_tuned_Gen_GCAD_metrics': confirmed['arms']['historical']['metrics'],
             'f1_gain_percentage_points': 100 * confirmed['B3_minus_original_historical_f1'],
             'B3_minus_common_tuned_f1_percentage_points': 100 * confirmed['B3_minus_common_tuned_historical_f1'],
             'result': result.relative_to(ROOT).as_posix(), 'result_sha256': recovery.sha(result),
             'parameters': {'recipe': confirmed['selection']['recipe'], 'epochs': 15, 'learning_rate': .001, 'percentile': 99, 'seed': 2024},
             'evidence_type': 'Normal-only grouped CV selection, previously exposed target, not fresh confirmation or isolated causal RaSR gain',
             'independent_final_calibration': False, 'new_codex_calls': 0, 'new_downloads_or_installations': 0,
             'github_uploaded': False}
    records = ROOT / 'rasr_research/formal_records'
    sources = [args.output / name for name in ('protocol.json', 'selection.json', 'lock.json', 'all_candidates.json')] + [result]
    for source in sources:
        destination = records / ('us-mt-stability-20261126-' + source.name)
        if destination.exists():
            assert recovery.sha(destination) == recovery.sha(source), 'Do not overwrite preserved evidence'
        else:
            shutil.copyfile(source, destination)
    registry = recovery.read(records / 'registry.json')
    existing = [row for key in ('formal_groups', 'supporting_groups') for row in registry.get(key, []) if row['id'] == entry['id']]
    if existing:
        assert existing == [entry]
    else:
        registry.setdefault('formal_groups' if entry['status'] == 'formal' else 'supporting_groups', []).append(entry)
        atomic_write_json(records / 'registry.json', registry)
    print('SAVED LOCAL ' + json.dumps(entry), flush=True)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=['fit', 'finalize', 'confirm', 'save'], required=True)
    parser.add_argument('--source', type=Path, default=Path('/home/heyang/projects/SmartGen_GCAD'))
    parser.add_argument('--formal', type=Path, default=ROOT / 'rasr_research/runs/formal-us-mt-20261125')
    parser.add_argument('--reference', type=Path, default=ROOT / 'rasr_research/runs/batch-tuning-us-mt-20261126')
    parser.add_argument('--output', type=Path, default=ROOT / 'rasr_research/runs/stability-us-mt-20261126')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    sources, _, baseline = recovery.historical_modules(args)
    record = protocol(args, sources)
    if args.action == 'fit':
        fit(args, record, baseline)
    elif args.action == 'finalize':
        finalize(args, record, baseline)
    elif args.action == 'confirm':
        args.output = args.output / 'evaluation'
        batch_trial.confirm(args, record)
    elif args.action == 'save':
        save(args, record)


if __name__ == '__main__':
    main()
