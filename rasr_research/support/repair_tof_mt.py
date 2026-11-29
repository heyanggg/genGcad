"""Paired-initialization TOF control on frozen US-MT raw generations.

Opt-in bug fix only; no RaSR edits, model changes, new generation or test tuning.
"""
# Resolve imports identically for direct CLI and python -m launches.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_PROJECT_ROOT = _LayoutPath(__file__).resolve().parents[2]
_layout_sys.path.insert(0, str(_PROJECT_ROOT))
_layout_sys.path.insert(0, str(_PROJECT_ROOT / "SmartGen"))

import argparse
import gc
import hashlib
import os
import shutil
import sys
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import torch
import rasr_research.support.recover_mt_protocol as recovery
import security_check as tof
import rasr_research.support.tune_mt_batch as evaluation
from experiment import atomic_write_json, atomic_write_text

ROOT = recovery.ROOT
ARMS = ('historical', 'B3')


def immutable_json(path, value):
    if path.exists():
        assert recovery.read(path) == value, 'Preserved evidence changed: '+str(path)
    else:
        atomic_write_json(path, value)


def protocol(args):
    assert sys.executable == '/home/heyang/miniconda3/envs/smartguard_env/bin/python'
    assert torch.__version__.split('+')[0] == '2.2.0' and torch.version.cuda == '11.8'
    quality = ROOT/'rasr_research/runs/data-quality-us-mt-20261126/quality-audit.json'
    audit = recovery.read(quality)
    probe_path = ROOT/'rasr_research/runs/tof-pairing-probe-us-mt-20261126/probe.json'
    probe = recovery.read(probe_path)
    assert probe['seed_confound_confirmed'] and probe['same_seed_state_comparison']['all_tensors_bitwise_equal']
    inputs = {arm: audit['lineage'][arm]['raw'] for arm in ARMS}
    assert all(recovery.sha(row['path']) == row['sha256'] for row in inputs.values())
    assert recovery.sha(ROOT/'SmartGen/rasr.py') == '781fa15a3ec3c0e50d31c25fe1395c55a979e8cef7832c1fc298daee108b0222'
    record = {
        'version':'US-MT-paired-TOF-initialization-control-v1',
        'scenario':'US-MT', 'input':inputs,
        'intervention':'Reset seed2024 before baseline restoration fit and every add-one candidate fit. Same initialization and RNG start; gradients and dropout consumption may subsequently differ with data.',
        'authorization':'Human explicitly allowed repair of confirmed TOF issues and paired B0/B3 comparison using existing generation.',
        'TOF':{'seed':2024, 'paired_restoration_seed':2024, 'epochs':10,
               'batch_size':32, 'learning_rate':.001, 'sequence_length':40,
               'first_stage':'Original Q3+1.5 IQR', 'restoration_train_fraction':.8,
               'criterion':'candidate_validation_loss <= standard_validation_loss',
               'candidates_compared_independently_to_same_training_subset':True},
        'detector':{'seed':2024, 'epochs':15, 'learning_rate':.001, 'batch_size':32,
                    'architecture':'Original512D8heads2enc2dec; device-only multiple adapter',
                    'score':'Original mean valid-token CE, grad-enabled batch1 evaluation',
                    'percentile':99, 'calibration':'Full final generated normal pool, same as training (historical resubstitution)'},
        'new_codex_calls':0, 'new_downloads_or_installations':0,
        'RaSR_SSC_GSS_GCAD_generation_unchanged':True,
        'historical_reference':recovery.read(ROOT/'rasr_research/runs/stability-us-mt-20261126/protocol.json')['historical_reference'],
        'runtime':{'python':sys.executable, 'torch':torch.__version__, 'cuda':torch.version.cuda,
                   'threads':torch.get_num_threads(), 'device':torch.cuda.get_device_name()},
        'seed_probe_sha256':recovery.sha(probe_path), 'quality_audit_sha256':recovery.sha(quality),
        'source_sha256':{str(p.relative_to(ROOT)):recovery.sha(p) for p in
                         (Path(__file__).resolve(), ROOT/'SmartGen/security_check.py', ROOT/'SmartGen/rasr.py',
                          ROOT/'rasr_research/support/tune_mt_batch.py', ROOT/'SmartGen/baseline1.py', ROOT/'SmartGen/models1.py')},
        'target_test_used_to_select':False,
        'limitations':'Previously exposed target; exploratory single-seed comparison, not fresh confirmation. TOF protocol changed explicitly, not identical to archive. Same paired TOF fix and detector protocol applied to both arms; archived B0 also retained. No guarantee that lower normal validation loss identifies semantically valid candidates. No test-wise seed/threshold/checkpoint selection. Failures remain local; no uploads.'}
    immutable_json(args.output/'protocol.json', record)
    return record


def check_raw(arm, item, folder):
    path = folder/'runtime/filter_data/us/multiple'/('us_multiple_generation_SPPC_th=0.913_paired-'+arm+'_seq.pkl')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): assert recovery.sha(path) == item['sha256']
    else: shutil.copyfile(item['path'], path)
    return path


def fit(args, record, baseline):
    assert not (args.output/'lock.json').exists(), 'Already locked'
    for arm in ARMS:
        folder = args.output/arm
        raw = check_raw(arm, record['input'][arm], folder)
        receipt_path = folder/'tof.json'
        if receipt_path.exists():
            receipt = recovery.read(receipt_path)
            assert receipt['raw_sha256'] == recovery.sha(raw)
            assert receipt['audit_sha256'] == recovery.sha(folder/'tof-decisions.json')
            assert receipt['final_sha256'] == recovery.sha(receipt['final_path'])
        else:
            assert not (folder/'tof.log').exists(), 'Preserve incomplete TOF run; investigate before resuming'
            previous = Path.cwd()
            try:
                os.chdir(folder/'runtime')
                with (folder/'tof.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
                    result = tof.security_check('us','multiple',.913,'SPPC','paired-'+arm,
                        seed=2024,keep_intermediates=True,paired_restoration_seed=2024,
                        decision_audit_path=folder/'tof-decisions.json')
            finally:
                os.chdir(previous)
            final_path = folder/'runtime'/result['output_path']
            receipt = {'raw_sha256':recovery.sha(raw), 'counts':result,
                       'final_path':str(final_path), 'final_sha256':recovery.sha(final_path),
                       'audit_sha256':recovery.sha(folder/'tof-decisions.json'),
                       'protocol_sha256':recovery.sha(args.output/'protocol.json')}
            atomic_write_json(receipt_path,receipt)
        print('TOF '+arm+' '+str(receipt['counts']),flush=True)
        calibration_path = folder/'calibration.json'
        if calibration_path.exists():
            calibration = recovery.read(calibration_path)
            assert calibration['input_sha256'] == receipt['final_sha256']
            assert calibration['checkpoint_sha256'] == recovery.sha(folder/'detector.pth')
        else:
            assert not (folder/'detector.pth').exists(), 'Preserve partial detector fit'
            with (folder/'training-calibration.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
                baseline.setup_seed(2024)
                baseline.train('multiple',269,15,receipt['final_path'],str(folder/'detector.pth'),10)
                threshold = baseline.find_threshold('multiple',269,receipt['final_path'],str(folder/'detector.pth'),10,percentage=99)
            calibration = {'threshold':float(threshold), 'input_sha256':receipt['final_sha256'],
                           'checkpoint_sha256':recovery.sha(folder/'detector.pth'),
                           'normal_count':receipt['counts']['final_count'],
                           'in_sample_calibration':True, 'epochs':15,'learning_rate':.001,'seed':2024}
            atomic_write_json(calibration_path,calibration)
        print('TRAINED '+arm+' '+str(calibration),flush=True)
        gc.collect(); torch.cuda.empty_cache()


def lock(args):
    assert not (args.output/'confirmation.json').exists()
    selection = {'recipe':'Authorized paired-seed TOF repair, no hyperparameter search',
                 'paired_restoration_seed':2024, 'detector_epochs':15,
                 'detector_learning_rate':.001, 'percentile':99, 'target_test_used_to_select':False}
    immutable_json(args.output/'selection.json',selection)
    files = [args.output/name for name in ('protocol.json','selection.json')]
    for arm in ARMS:
        folder=args.output/arm
        receipt=recovery.read(folder/'tof.json')
        assert receipt['protocol_sha256'] == recovery.sha(args.output/'protocol.json')
        assert receipt['final_sha256'] == recovery.sha(receipt['final_path'])
        files.extend(folder/name for name in ('tof.json','tof-decisions.json','detector.pth','calibration.json'))
        files.append(Path(receipt['final_path']))
    immutable_json(args.output/'lock.json',{'files_sha256':{str(p):recovery.sha(p) for p in files},
                                          'target_confirmation_exists':False, 'target_test_used_to_select':False})
    print('LOCKED BEFORE TARGET SCORING',flush=True)


def save(args, record):
    confirmed=recovery.read(args.output/'confirmation.json')
    assert confirmed['lock_sha256'] == recovery.sha(args.output/'lock.json')
    for path,digest in recovery.read(args.output/'lock.json')['files_sha256'].items(): assert recovery.sha(path)==digest
    records=ROOT/'rasr_research/formal_records'
    for name in ('protocol.json','selection.json','lock.json','confirmation.json'):
        source=args.output/name; destination=records/('us-mt-paired-tof-20261126-'+name)
        if destination.exists(): assert recovery.sha(destination)==recovery.sha(source)
        else: shutil.copyfile(source,destination)
    metrics=confirmed['arms']['B3']['metrics']
    better_archive=metrics['f1_score'] > record['historical_reference']['f1_score']
    better_paired=metrics['f1_score'] > confirmed['arms']['historical']['metrics']['f1_score']
    entry={'id':'US-MT-B3-paired-TOF-seed2024','scenario':'US-MT',
           'status':'formal' if better_archive else 'supporting-not-above-baseline',
           'metrics':metrics, 'Gen_GCAD_reference_metrics':record['historical_reference'],
           'paired_TOF_Gen_GCAD_metrics':confirmed['arms']['historical']['metrics'],
           'above_archive':better_archive, 'above_same_TOF_control':better_paired,
           'f1_gain_percentage_points':100*confirmed['B3_minus_original_historical_f1'],
           'paired_f1_gain_percentage_points':100*confirmed['B3_minus_common_tuned_historical_f1'],
           'result':str((args.output/'confirmation.json').relative_to(ROOT)),
           'result_sha256':recovery.sha(args.output/'confirmation.json'),
           'protocol_changed':'TOF restoration fits now paired seed2024, both arms',
           'independent_final_calibration':False,'new_codex_calls':0,'github_uploaded':False,
           'evidence_type':record['limitations']}
    registry=recovery.read(records/'registry.json')
    existing=[r for key in ('formal_groups','supporting_groups') for r in registry.get(key,[]) if r['id']==entry['id']]
    if existing: assert existing==[entry]
    else:
        registry.setdefault('formal_groups' if better_archive else 'supporting_groups',[]).append(entry)
        atomic_write_json(records/'registry.json',registry)
    immutable_json(args.output/'saved-entry.json',entry)
    print('SAVED LOCAL '+str(entry),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=['prepare','fit','lock','confirm','save'],required=True)
    parser.add_argument('--source',type=Path,default=Path('/home/heyang/projects/SmartGen_GCAD'))
    parser.add_argument('--output',type=Path,default=ROOT/'rasr_research/runs/tof-repair-us-mt-20261126')
    args=parser.parse_args(); args.output=args.output.resolve(); args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    record=protocol(args)
    if args.action=='fit':
        _,_,baseline=recovery.historical_modules(args)
        fit(args,record,baseline)
    elif args.action=='lock': lock(args)
    elif args.action=='confirm': evaluation.confirm(args,record)
    elif args.action=='save': save(args,record)


if __name__=='__main__': main()
