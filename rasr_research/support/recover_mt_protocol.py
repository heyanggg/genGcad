"""Recover the ACTUAL archived multiple-environment detector protocol.

Historical commit 88d68f0 used full generated normals for BOTH training and
calibration. This is resubstitution, not independent validation. Never change
RaSR, regenerate data, overwrite old results, or choose parameters from tests.
"""
# Resolve imports identically for direct CLI and python -m launches.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_PROJECT_ROOT = _LayoutPath(__file__).resolve().parents[2]
_layout_sys.path.insert(0, str(_PROJECT_ROOT))
_layout_sys.path.insert(0, str(_PROJECT_ROOT / "SmartGen"))

import argparse
import ast
import gc
import hashlib
import json
import pickle
import subprocess
import shutil
import sys
import types
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'SmartGen'))
import numpy as np
import torch
from experiment import atomic_write_json,atomic_write_text
from baseline1 import evaluate as evaluate_detector


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load(path):
    with Path(path).open('rb') as handle:return pickle.load(handle)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(source,*args):
    return subprocess.run(['git','-C',str(source),*args],capture_output=True,check=True).stdout


def ast_node(source,name):
    return ast.dump(next(n for n in ast.parse(source).body if getattr(n,'name',None)==name),include_attributes=False)


def historical_modules(args):
    sources={name:git(args.source,'show',f'bae5f4a:SmartGen/{name}.py').decode() for name in ('models1','baseline1')}
    model=types.ModuleType('historical_models1')
    exec(compile(sources['models1'],'historical_models1.py','exec'),model.__dict__)
    prior=sys.modules.get('models1');sys.modules['models1']=model
    baseline=types.ModuleType('historical_baseline1')
    try:exec(compile(sources['baseline1'],'historical_baseline1.py','exec'),baseline.__dict__)
    finally:
        if prior is None:del sys.modules['models1']
        else:sys.modules['models1']=prior
    return sources,model,baseline


def prepare(args,sources):
    formal=read(args.formal/'protocol.json');spec=formal['datasets']['us']
    b3=read(args.formal/'us/seed-2024/B3/result.json')
    paths={'historical':Path(spec['baseline_reevaluation']['input']),
        'B3':args.formal/'us/seed-2024/B3/runtime'/b3['tof']['output_path']}
    old=sources['baseline1']
    # Verify the literal historical branch; don't infer it from legacy counts.
    assert "if new_env == 'multiple':\n        vld_file = data_file\n        train_file = data_file" in old
    current=(ROOT/'SmartGen/models1.py').read_text()
    assert all(ast_node(sources['models1'],name)==ast_node(current,name)
        for name in ('TransformerAutoencoder','TimeSeriesDataset4'))
    archive_mode=args.baseline_mode=='archive'
    runtime_mode=args.baseline_mode=='recovered-runtime'
    if runtime_mode:
        assert torch.__version__.split('+')[0]=='2.2.0' and torch.version.cuda=='12.1','Require the exported archived torch/CUDA build'
    protocol={'version':('historical-full-data-recovery-v3-runtime-proof' if runtime_mode else 'historical-full-data-recovery-v2' if archive_mode else 'historical-full-data-recovery-v1'),'dataset':'us','environment':'multiple',
        'historical_source_commit':git(args.source,'rev-parse','bae5f4a' if archive_mode or runtime_mode else '88d68f0').decode().strip(),
        'historical_code_sha256':{name:hashlib.sha256(code.encode()).hexdigest() for name,code in sources.items()},
        'data':{arm:{'path':str(path),'sha256':sha(path),'rows':len(load(path))} for arm,path in paths.items()},
        'epochs':15,'learning_rate':.001,'batch_size':32,'seed':2024,'percentile':99,
        'architecture_and_device_input_identical_to_current':True,
        'training_and_calibration_use_identical_complete_generated_pool':True,
        'independent_validation':False,'calibration_type':'in-sample resubstitution, as historical multiple branch',
        'baseline_checkpoint':str(Path(spec['archive'])/'artifacts/anomaly_detection/detector.pth'),
        'baseline_reference':spec['reference_metrics'],
        'previous_failed_B3_sha256':sha(args.formal/'us/seed-2024/B3/result.json'),
        'new_codex_calls':0,'RaSR_or_generation_or_TOF_changes':False,
        'test_informed_parameter_search':False,
        'scope':('Reuse archived historical checkpoint after exactly reproducing its full-normal p99 calibration; apply the archived fixed training protocol to saved B3, no parameter search'
            if archive_mode else 'Recover exact historical baseline tensors and calibration before applying the same fixed protocol to saved B3; no parameter search')}
    if archive_mode:
        protocol.update({'baseline_mode':'Reuse archived detector, not another baseline training run',
            'earlier_retraining_proof':str(ROOT/'rasr_research/runs/recovery-us-mt-20261126/historical/training.json'),
            'earlier_retraining_exact_reproduction':False,
            'runtime':{'torch':torch.__version__,'cuda':torch.version.cuda,'device':str(torch.cuda.get_device_name()) if torch.cuda.is_available() else 'cpu','threads':torch.get_num_threads()},
            'interpretation':'Historical protocol recovery after previous failed, test-exposed experiments; exploratory single-seed comparison, not an untouched confirmatory test'})
    if runtime_mode:
        protocol.update({'runtime':{'torch':torch.__version__,'cuda':torch.version.cuda,
                'cudnn':torch.backends.cudnn.version(),'numpy':np.__version__,'python':sys.version,
                'device':str(torch.cuda.get_device_name()) if torch.cuda.is_available() else 'cpu','threads':torch.get_num_threads()},
            'environment_export':str(args.source/'environment.yml'),
            'environment_export_sha256':sha(args.source/'environment.yml'),
            'baseline_mode':'Full-normal retraining proof; all archived tensors and p99 must match before any B3 training',
            'strict_bitwise_baseline_gate':True,'new_target_test_access_for_runtime_proof':False,
            'scope':'Restore exported CUDA12.1/cuDNN8.9.2 torch2.2.0 runtime and prove baseline tensors BEFORE any B3 or target scoring; no hyperparameter search'})
        runtime_config=args.output/'runtime-config.txt';config=torch.__config__.show()
        if runtime_config.exists():assert runtime_config.read_text()==config
        else:atomic_write_text(runtime_config,config)
    destination=args.output/'protocol.json'
    if destination.exists():assert read(destination)==protocol
    else:atomic_write_json(destination,protocol)
    for name,code in sources.items():
        path=args.output/'source-snapshot'/f'{name}.py'
        if path.exists():assert path.read_text()==code
        else:atomic_write_text(path,code)
    return protocol


def compare_states(first,second):
    a=torch.load(first,map_location='cpu');b=torch.load(second,map_location='cpu')
    assert set(a)==set(b)
    exact=[torch.equal(a[key],b[key]) for key in a]
    return {'tensor_count':len(a),'exact_tensor_count':sum(exact),'all_tensors_bitwise_equal':all(exact),
        'maximum_absolute_difference':max(float((a[key]-b[key]).abs().max()) for key in a)}


def audit_archive(args,protocol,baseline):
    """Recalibrate the preserved checkpoint, without training or target access."""
    destination=args.output/'archive-calibration-proof.json'
    if destination.exists():return read(destination)
    data=Path(protocol['data']['historical']['path'])
    checkpoint=Path(protocol['baseline_checkpoint'])
    with (args.output/'archive-calibration.log').open('w',encoding='utf-8') as log,redirect_stdout(log),redirect_stderr(log):
        baseline.setup_seed(2024)
        cutoff=baseline.find_threshold('multiple',269,str(data),str(checkpoint),10,percentage=99)
    report={'data_sha256':sha(data),'checkpoint_sha256':sha(checkpoint),
        'training_runs':0,'target_test_accessed':False,'calibration_rows':len(load(data)),
        'recomputed_threshold':float(cutoff),'archived_threshold':protocol['baseline_reference']['detection_threshold'],
        'threshold_reproduced_at_1e_12':bool(np.isclose(cutoff,protocol['baseline_reference']['detection_threshold'],rtol=0,atol=1e-12))}
    atomic_write_json(destination,report);print(json.dumps(report),flush=True)
    return report


def require_archive_proof(proof,checkpoint,data):
    assert proof['threshold_reproduced_at_1e_12'],'Archived full-normal calibration did not reproduce'
    assert proof['checkpoint_sha256']==sha(checkpoint),'Archived checkpoint changed'
    assert proof['data_sha256']==sha(data),'Archived generated normals changed'
    assert proof['target_test_accessed'] is False


def initialization_audit(args,protocol,model_module,baseline):
    """Untouched embedding rows reveal initialization, without target labels."""
    destination=args.output/'initialization-audit.json'
    if destination.exists():print(json.dumps(read(destination)));return
    pool=load(Path(protocol['data']['historical']['path']))
    seen={int(value) for row in pool for value in row[2:40:4]}|{268}
    unseen=[value for value in range(269) if value not in seen]
    baseline.setup_seed(2024)
    initial=model_module.TransformerAutoencoder(269).state_dict()['embedding.weight']
    report={'target_test_accessed':False,'new_training_runs':0,'parameter_selection':False,
        'normal_data_sha256':protocol['data']['historical']['sha256'],
        'observed_device_ids':sorted(seen-{268}),'unobserved_embedding_rows':len(unseen),
        'seed':2024,'states':{}}
    for arm,path in {'archived':Path(protocol['baseline_checkpoint']),
            'fresh':args.output/'historical/detector.pth'}.items():
        state=torch.load(path,map_location='cpu')['embedding.weight']
        exact=(initial[unseen]==state[unseen]).all(dim=1)
        report['states'][arm]={'checkpoint_sha256':sha(path),
            'unobserved_rows_exactly_equal_to_seed2024_initialization':int(exact.sum()),
            'maximum_unobserved_row_difference':float((initial[unseen]-state[unseen]).abs().max())}
    atomic_write_json(destination,report);print(json.dumps(report),flush=True)


def train(args,protocol,baseline,arm):
    output=args.output/arm;output.mkdir(parents=True,exist_ok=True)
    receipt=output/'training.json';checkpoint=output/'detector.pth'
    if receipt.exists():
        saved=read(receipt);assert saved['checkpoint_sha256']==sha(checkpoint)
        return saved
    if arm=='B3':
        proof=read(args.output/'historical/training.json')
        if args.baseline_mode=='archive':
            require_archive_proof(read(args.output/'archive-calibration-proof.json'),
                Path(protocol['baseline_checkpoint']),Path(protocol['data']['historical']['path']))
            assert proof['checkpoint_sha256']==sha(Path(protocol['baseline_checkpoint']))
        else:assert proof['historical_checkpoint_comparison']['all_tensors_bitwise_equal']
        assert proof['historical_threshold_reproduced']
    data=Path(protocol['data'][arm]['path']);assert sha(data)==protocol['data'][arm]['sha256']
    if arm=='historical' and args.baseline_mode=='archive':
        proof=audit_archive(args,protocol,baseline)
        archived=Path(protocol['baseline_checkpoint']);require_archive_proof(proof,archived,data)
        assert not checkpoint.exists(),'Never replace existing checkpoint'
        shutil.copyfile(archived,checkpoint);assert sha(checkpoint)==sha(archived)
        result={'arm':arm,'training_rows':len(load(data)),'calibration_rows':len(load(data)),
            'data_sha256':sha(data),'threshold':proof['recomputed_threshold'],'checkpoint_sha256':sha(checkpoint),
            'independent_validation':False,'target_test_accessed':False,'new_codex_calls':0,
            'new_training_runs':0,'archived_model_reused':True,'historical_threshold_reproduced':True}
        atomic_write_json(receipt,result);print(json.dumps(result),flush=True)
        return result
    with (output/'training.log').open('w',encoding='utf-8',buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        baseline.setup_seed(2024)
        baseline.train('multiple',269,15,str(data),str(checkpoint),10)
        cutoff=baseline.find_threshold('multiple',269,str(data),str(checkpoint),10,percentage=99)
    result={'arm':arm,'training_rows':len(load(data)),'calibration_rows':len(load(data)),
        'data_sha256':sha(data),'threshold':float(cutoff),'checkpoint_sha256':sha(checkpoint),
        'independent_validation':False,'target_test_accessed':False,'new_codex_calls':0}
    if arm=='historical':
        result['historical_checkpoint_comparison']=compare_states(checkpoint,protocol['baseline_checkpoint'])
        result['historical_threshold_reproduced']=bool(np.isclose(cutoff,protocol['baseline_reference']['detection_threshold'],rtol=0,atol=1e-12))
    atomic_write_json(receipt,result)
    print(json.dumps(result),flush=True);gc.collect();torch.cuda.empty_cache()
    return result


def lock(args,protocol):
    files=[args.output/'protocol.json',*[args.output/arm/name for arm in ('historical','B3')
        for name in ('training.json','detector.pth')]]
    if args.baseline_mode=='archive':files.append(args.output/'archive-calibration-proof.json')
    record={'files_sha256':{str(path):sha(path) for path in files},'new_codex_calls':0,
        'parameters_selected_from_historical_source_not_target_tests':True,'independent_validation':False,
        'previous_target_test_exposure':True,'confirmation_exists_when_first_locked':False}
    destination=args.output/'lock.json'
    if destination.exists():assert read(destination)==record
    else:
        assert not (args.output/'confirmation.json').exists()
        atomic_write_json(destination,record)
    print(json.dumps(record,indent=2))


def confirm(args,protocol):
    output=args.output/'confirmation.json'
    if output.exists():raise ValueError('Already confirmed; do not rerun adaptively')
    for path,digest in read(args.output/'lock.json')['files_sha256'].items():assert sha(path)==digest
    normal=args.source/'SmartGen/IoT_data/us/multiple/split_test.pkl'
    attack=args.source/'SmartGen/attack/us/labeled_us_multiple_attack_tv.pkl'
    names=('TP','TN','FP','FN','FPR','FNR','recall','precision','accuracy','f1_score')
    result={'mode':'Recovered historical FULL-DATA training and in-sample p99 calibration, not held-out validation',
        'protocol_sha256':sha(args.output/'protocol.json'),'lock_sha256':sha(args.output/'lock.json'),
        'new_codex_calls':0,'previous_test_exposure':True,'arms':{}}
    for arm in ('historical','B3'):
        folder=args.output/arm;training=read(folder/'training.json')
        with (folder/'evaluation.log').open('w',encoding='utf-8') as log,redirect_stdout(log),redirect_stderr(log):
            evaluation=evaluate_detector('multiple',269,str(attack),str(normal),str(folder/'detector.pth'),10,
                training['threshold'],scores_path=folder/'continuous_scores.npz',detailed=True)
        metrics={key:float(value) for key,value in zip(names,evaluation['threshold_metrics'])}
        metrics.update({key:float(evaluation[key]) for key in ('auroc','auprc')})
        result['arms'][arm]={'metrics':metrics,'threshold':training['threshold']}
        print(f'CONFIRM {arm}: '+json.dumps(metrics),flush=True)
    assert all(np.isclose(result['arms']['historical']['metrics'][key],value,rtol=0,atol=1e-12)
        for key,value in protocol['baseline_reference']['metrics'].items())
    result['historical_threshold_metrics_reproduced']=True
    result['B3_minus_historical_f1']=result['arms']['B3']['metrics']['f1_score']-protocol['baseline_reference']['metrics']['f1_score']
    atomic_write_json(output,result)


def save_local(args,protocol):
    """Append a distinct result; never replace an earlier failure or upload it."""
    result_path=args.output/'confirmation.json';confirmed=read(result_path)
    assert confirmed['protocol_sha256']==sha(args.output/'protocol.json')
    assert confirmed['lock_sha256']==sha(args.output/'lock.json')
    for path,digest in read(args.output/'lock.json')['files_sha256'].items():assert sha(path)==digest
    assert confirmed['historical_threshold_metrics_reproduced']
    variant='cu121-runtime-recovered' if args.baseline_mode=='recovered-runtime' else 'full-data-protocol-recovered'
    prefix=f'us-mt-{variant}-20261126';records=ROOT/'rasr_research/formal_records'
    metrics=confirmed['arms']['B3']['metrics'];baseline=confirmed['arms']['historical']['metrics']
    status='formal' if metrics['f1_score']>baseline['f1_score'] else 'supporting-not-above-baseline'
    entry={'id':f'US-MT-B3-{variant}-seed2024','scenario':'US-MT','status':status,
        'metrics':metrics,'Gen_GCAD_reference_metrics':baseline,
        'f1_gain_percentage_points':100*(metrics['f1_score']-baseline['f1_score']),
        'result':result_path.relative_to(ROOT).as_posix(),'result_sha256':sha(result_path),
        'protocol':'Archived full-normal training and in-sample p99 calibration; 15 epochs, Adam0.001, batch32, seed2024',
        'evidence_type':'Previously exposed target test; historical protocol recovery, not independent confirmation or stable causal evidence',
        'independent_validation':False,'new_codex_calls':0,
        'runtime':protocol.get('runtime'),'record_prefix':prefix,'github_uploaded':False}
    for name in ('protocol.json','lock.json','confirmation.json'):
        source=args.output/name;destination=records/f'{prefix}-{name}'
        if destination.exists():assert sha(destination)==sha(source),'Refuse to overwrite previous saved result'
        else:shutil.copyfile(source,destination)
    registry=read(records/'registry.json')
    existing=[r for key in ('formal_groups','supporting_groups') for r in registry.get(key,[]) if r['id']==entry['id']]
    if existing:assert existing==[entry],'Registered result changed'
    else:
        registry.setdefault('formal_groups' if status=='formal' else 'supporting_groups',[]).append(entry)
        atomic_write_json(records/'registry.json',registry)
    print('SAVED LOCAL '+json.dumps(entry),flush=True)
    return entry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=['audit','init-audit','baseline','B3','lock','confirm','save'],required=True)
    parser.add_argument('--source',type=Path,default=Path('/home/heyang/projects/SmartGen_GCAD'))
    parser.add_argument('--formal',type=Path,default=ROOT/'rasr_research/runs/formal-us-mt-20261125')
    parser.add_argument('--baseline-mode',choices=['archive','retrain','recovered-runtime'],default='archive')
    parser.add_argument('--output',type=Path,default=ROOT/'rasr_research/runs/recovery-us-mt-20261126-archive-aligned')
    args=parser.parse_args();args.output=args.output.resolve();args.formal=args.formal.resolve()
    args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    sources,model,baseline=historical_modules(args);protocol=prepare(args,sources)
    if args.action=='audit':audit_archive(args,protocol,baseline)
    if args.action=='init-audit':initialization_audit(args,protocol,model,baseline)
    if args.action in ('baseline','B3'):train(args,protocol,baseline,'historical' if args.action=='baseline' else 'B3')
    if args.action=='lock':lock(args,protocol)
    if args.action=='confirm':confirm(args,protocol)
    if args.action=='save':save_local(args,protocol)


if __name__=='__main__':main()
