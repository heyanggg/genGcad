"""Finite normal-only batch-size search; unchanged RaSR/data/model/loss.

Previously exposed target test. This is exploratory, not fresh confirmation.
No unseen-device proxy selection and no test-label-based parameter selection.
"""
# Resolve imports identically for direct CLI and python -m launches.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_PROJECT_ROOT = _LayoutPath(__file__).resolve().parents[2]
_layout_sys.path.insert(0, str(_PROJECT_ROOT))
_layout_sys.path.insert(0, str(_PROJECT_ROOT / "SmartGen"))

import argparse
import gc
import inspect
import json
import shutil
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path

import rasr_research.support.recover_mt_protocol as recovery
import numpy as np
import torch
from experiment import atomic_pickle_dump,atomic_write_json
from rasr_research.evaluation.tune_detector import coverage_split,score

ROOT=recovery.ROOT
GRID=(24,30,32,48)
SEEDS=(2024,2025,2026)


def choose(observations):
    candidates=[]
    for batch in GRID:
        folds=[row for row in observations if row['batch_size']==batch]
        assert {(row['arm'],row['seed']) for row in folds}=={(arm,seed) for arm in ('historical','B3') for seed in SEEDS}
        candidates.append({'batch_size':batch,'normal_mean_loss':float(np.mean([row['normal_mean_loss'] for row in folds])),
            'folds':folds})
    return sorted(candidates,key=lambda row:(row['normal_mean_loss'],abs(row['batch_size']-32)))


def protocol(args):
    original=recovery.read(args.formal/'protocol.json')['datasets']['us']
    result=recovery.read(args.formal/'us/seed-2024/B3/result.json')
    paths={'historical':Path(original['baseline_reevaluation']['input']),
        'B3':args.formal/'us/seed-2024/B3/runtime'/result['tof']['output_path']}
    record={'version':'normal-only-MT-batch-search-v1','grid':list(GRID),'cv_seeds':list(SEEDS),
        'input':{arm:{'path':str(path),'sha256':recovery.sha(path),'count':len(recovery.load(path))} for arm,path in paths.items()},
        'rationale':'Normal-data batch geometry: 321 B3 rows leave a singleton tail at batch32; no test scores select batch size',
        'selection':'Equal mean of held-out normal reconstruction NLL over both arms and three duplicate-group-disjoint, device-covered folds; ties closest to32',
        'synthetic_anomaly_proxies':False,'target_test_files_used_for_selection':False,
        'previous_target_test_exposure':True,'final_protocol':'Full normal pool training and in-sample p99 calibration, matching historical multiple code',
        'independent_final_calibration':False,'epochs':15,'learning_rate':.001,'optimizer':'Adam','final_seed':2024,
        'architecture':'Unchanged 512D, 8 heads, 2 encoder/2 decoder; original device-only input',
        'loss':'Unchanged masked reconstruction cross-entropy','score':'Original mean; single-row inference',
        'new_codex_calls':0,'RaSR_generation_SSC_TOF_changes':False,
        'historical_source_commit':'bae5f4a6fca76271eb207ddc51dd5a99629db184',
        'historical_reference':original['reference_metrics']['metrics'],
        'runtime':{'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name()},
        'limitations':'Normal NLL is not anomaly F1. Fixed one-off finite search on previously exposed test; retain failure and do not search again from target metrics.'}
    destination=args.output/'protocol.json'
    if destination.exists():assert recovery.read(destination)==record
    else:atomic_write_json(destination,record)
    return record


def train(args,baseline,path,folder,batch,seed):
    folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/'detector.pth').exists(),'Preserve interrupted checkpoint; use a fresh explicitly scoped output'
    make_data=baseline.make_data
    def configured(env,vocab,data_file='unused',batch_size=32):
        return make_data(env,vocab,data_file=data_file,batch_size=1 if batch_size==1 else batch)
    baseline.make_data=configured
    try:
        with (folder/'train.log').open('w',encoding='utf-8') as log,redirect_stdout(log),redirect_stderr(log):
            baseline.setup_seed(seed)
            baseline.train('multiple',269,15,str(path),str(folder/'detector.pth'),10)
    finally:baseline.make_data=make_data


def fit(args,record,model_module,baseline):
    assert not (args.output/'selection.json').exists(),'Selection locked; do not retune'
    observations=[];device=baseline.device
    for batch in GRID:
        for seed in SEEDS:
            for arm,item in record['input'].items():
                folder=args.output/f'cv/batch-{batch}/{arm}/seed-{seed}';receipt=folder/'metrics.json'
                if receipt.exists():
                    saved=recovery.read(receipt);assert recovery.sha(folder/'detector.pth')==saved['checkpoint_sha256']
                    observations.append(saved);continue
                path=Path(item['path']);assert recovery.sha(path)==item['sha256']
                training,validation=coverage_split(recovery.load(path),seed,feature_index=2)
                atomic_pickle_dump(folder/'train.pkl',training);atomic_pickle_dump(folder/'validation.pkl',validation)
                train(args,baseline,folder/'train.pkl',folder,batch,seed)
                model=model_module.TransformerAutoencoder(269).to(device)
                model.load_state_dict(torch.load(folder/'detector.pth',map_location=device))
                normal=score(model,validation,269,device,feature_index=2)[:,0]
                saved={'batch_size':batch,'seed':seed,'arm':arm,'normal_mean_loss':float(normal.mean()),
                    'training_count':len(training),'validation_count':len(validation),'target_test_accessed':False,
                    'checkpoint_sha256':recovery.sha(folder/'detector.pth')}
                atomic_write_json(receipt,saved);observations.append(saved)
                print('NORMAL CV '+json.dumps(saved),flush=True)
                del model;gc.collect();torch.cuda.empty_cache()
    candidates=choose(observations);atomic_write_json(args.output/'all_candidates.json',candidates)
    selected=candidates[0]['batch_size']
    selection={'batch_size':selected,'normal_mean_loss':candidates[0]['normal_mean_loss'],
        'candidate_count':len(GRID),'CV_training_runs':len(observations),'new_codex_calls':0,
        'protocol_sha256':recovery.sha(args.output/'protocol.json'),
        'all_candidates_sha256':recovery.sha(args.output/'all_candidates.json'),'target_test_used_to_select':False}
    atomic_write_json(args.output/'selection.json',selection)
    print('LOCKED SELECTION '+json.dumps(selection),flush=True)
    for arm,item in record['input'].items():
        folder=args.output/arm;path=Path(item['path']);assert recovery.sha(path)==item['sha256']
        train(args,baseline,path,folder,selected,2024)
        with (folder/'calibration.log').open('w',encoding='utf-8') as log,redirect_stdout(log),redirect_stderr(log):
            threshold=baseline.find_threshold('multiple',269,str(path),str(folder/'detector.pth'),10,percentage=99)
        atomic_write_json(folder/'calibration.json',{'threshold':float(threshold),'batch_size':selected,
            'normal_count':item['count'],'in_sample_calibration':True,'new_codex_calls':0})
    files=[args.output/name for name in ('protocol.json','selection.json','all_candidates.json')]
    files.extend(args.output/arm/name for arm in ('historical','B3') for name in ('detector.pth','calibration.json'))
    assert not (args.output/'confirmation.json').exists()
    atomic_write_json(args.output/'lock.json',{'files_sha256':{str(path):recovery.sha(path) for path in files},'target_confirmation_exists':False})


def confirm(args,record):
    assert not (args.output/'confirmation.json').exists(),'Only one locked target scoring'
    for path,digest in recovery.read(args.output/'lock.json')['files_sha256'].items():assert recovery.sha(path)==digest
    names=('TP','TN','FP','FN','FPR','FNR','recall','precision','accuracy','f1_score')
    report={'protocol_sha256':recovery.sha(args.output/'protocol.json'),'selection':recovery.read(args.output/'selection.json'),
        'lock_sha256':recovery.sha(args.output/'lock.json'),'previous_test_exposure':True,'new_codex_calls':0,
        'historical_reference':record['historical_reference'],'limitations':record['limitations'],'arms':{}}
    for arm in ('historical','B3'):
        folder=args.output/arm;calibration=recovery.read(folder/'calibration.json')
        with (folder/'evaluation.log').open('w',encoding='utf-8') as log,redirect_stdout(log),redirect_stderr(log):
            value=recovery.evaluate_detector('multiple',269,str(args.source/'SmartGen/attack/us/labeled_us_multiple_attack_tv.pkl'),
                str(args.source/'SmartGen/IoT_data/us/multiple/split_test.pkl'),str(folder/'detector.pth'),10,calibration['threshold'],
                scores_path=folder/'continuous_scores.npz',detailed=True)
        metrics={key:float(v) for key,v in zip(names,value['threshold_metrics'])}
        metrics.update({key:float(value[key]) for key in ('auroc','auprc')})
        report['arms'][arm]={'metrics':metrics,'calibration':calibration}
        print('CONFIRM '+arm+' '+json.dumps(metrics),flush=True)
    report['B3_minus_original_historical_f1']=report['arms']['B3']['metrics']['f1_score']-record['historical_reference']['f1_score']
    report['B3_minus_common_tuned_historical_f1']=report['arms']['B3']['metrics']['f1_score']-report['arms']['historical']['metrics']['f1_score']
    atomic_write_json(args.output/'confirmation.json',report)


def save(args,record):
    result=args.output/'confirmation.json';confirmed=recovery.read(result)
    assert confirmed['protocol_sha256']==recovery.sha(args.output/'protocol.json')
    assert confirmed['lock_sha256']==recovery.sha(args.output/'lock.json')
    for path,digest in recovery.read(args.output/'lock.json')['files_sha256'].items():assert recovery.sha(path)==digest
    metrics=confirmed['arms']['B3']['metrics'];reference=record['historical_reference']
    entry={'id':'US-MT-B3-normal-cv-batch-tuned-seed2024','scenario':'US-MT',
        'status':'formal' if metrics['f1_score']>reference['f1_score'] else 'supporting-not-above-baseline',
        'metrics':metrics,'Gen_GCAD_reference_metrics':reference,
        'common_tuned_Gen_GCAD_metrics':confirmed['arms']['historical']['metrics'],
        'f1_gain_percentage_points':100*confirmed['B3_minus_original_historical_f1'],
        'B3_minus_common_tuned_f1_percentage_points':100*confirmed['B3_minus_common_tuned_historical_f1'],
        'result':result.relative_to(ROOT).as_posix(),'result_sha256':recovery.sha(result),
        'parameters':{'batch_size':confirmed['selection']['batch_size'],'epochs':15,'learning_rate':.001,'percentile':99,'seed':2024},
        'evidence_type':'Normal-only grouped CV batch tuning on previously exposed test; not fresh confirmation or isolated causal RaSR gain',
        'independent_final_calibration':False,'new_codex_calls':0,'github_uploaded':False}
    records=ROOT/'rasr_research/formal_records'
    for name in ('protocol.json','selection.json','lock.json','all_candidates.json','confirmation.json'):
        source=args.output/name;destination=records/f'us-mt-normal-cv-batch-20261126-{name}'
        if destination.exists():assert recovery.sha(destination)==recovery.sha(source),'Refuse to replace saved evidence'
        else:shutil.copyfile(source,destination)
    registry=recovery.read(records/'registry.json')
    existing=[r for key in ('formal_groups','supporting_groups') for r in registry.get(key,[]) if r['id']==entry['id']]
    if existing:assert existing==[entry],'Registered result changed'
    else:
        registry.setdefault('formal_groups' if entry['status']=='formal' else 'supporting_groups',[]).append(entry)
        atomic_write_json(records/'registry.json',registry)
    print('SAVED LOCAL '+json.dumps(entry),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=['fit','confirm','save'],required=True)
    parser.add_argument('--source',type=Path,default=Path('/home/heyang/projects/SmartGen_GCAD'))
    parser.add_argument('--formal',type=Path,default=ROOT/'rasr_research/runs/formal-us-mt-20261125')
    parser.add_argument('--output',type=Path,default=ROOT/'rasr_research/runs/batch-tuning-us-mt-20261126')
    args=parser.parse_args();args.output=args.output.resolve();args.formal=args.formal.resolve()
    args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    sources,model,baseline=recovery.historical_modules(args);record=protocol(args)
    if args.action=='fit':fit(args,record,model,baseline)
    if args.action=='confirm':confirm(args,record)
    if args.action=='save':save(args,record)


if __name__=='__main__':main()
