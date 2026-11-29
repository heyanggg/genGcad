"""Seal genuine paired-TOF results; verify saved predictions, never tune them."""
# Resolve imports identically for direct CLI and python -m launches.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_PROJECT_ROOT = _LayoutPath(__file__).resolve().parents[2]
_layout_sys.path.insert(0, str(_PROJECT_ROOT))
_layout_sys.path.insert(0, str(_PROJECT_ROOT / "SmartGen"))

import json
import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import rasr_research.support.recover_mt_protocol as recovery
from experiment import atomic_write_json


def verify_scores(saved, metrics, threshold):
    labels, scores, predictions = saved['labels'], saved['scores'], saved['predictions']
    assert labels.shape == scores.shape == predictions.shape and np.isfinite(scores).all()
    assert set(np.unique(labels))=={0,1} and float(saved['threshold'][0])==threshold
    assert np.array_equal(predictions, (scores >= threshold).astype(np.int64))
    counts={name:int(np.sum((labels==label)&(predictions==prediction)))
            for name,label,prediction in [('TP',1,1),('TN',0,0),('FP',0,1),('FN',1,0)]}
    assert all(counts[k]==metrics[k] for k in counts)
    tp,tn,fp,fn=(counts[k] for k in ('TP','TN','FP','FN'))
    denominator=2*tp+fp+fn
    values={'f1_score':2*tp/denominator if denominator else 0.,
            'precision':tp/(tp+fp) if tp+fp else 0., 'recall':tp/(tp+fn),
            'FPR':fp/(fp+tn),'FNR':fn/(fn+tp),
            'accuracy':(tp+tn)/(tp+tn+fp+fn),
            'auroc':float(roc_auc_score(labels,scores)),
            'auprc':float(average_precision_score(labels,scores))}
    assert all(math.isclose(value,metrics[key],rel_tol=0,abs_tol=1e-12) for key,value in values.items())
    return {'verified':True,'normal_rows':int(np.sum(labels==0)),
            'attack_rows':int(np.sum(labels==1)),'counts':counts}


def main():
    root=recovery.ROOT; output=root/'rasr_research/runs/tof-repair-us-mt-20261126'
    result=recovery.read(output/'confirmation.json')
    assert result['lock_sha256']==recovery.sha(output/'lock.json')
    for path,digest in recovery.read(output/'lock.json')['files_sha256'].items(): assert recovery.sha(path)==digest
    audit=recovery.read(output/'artifact-audit.json')
    for arm in ('historical','B3'):
        for path,digest in audit['arms'][arm]['files_sha256'].items(): assert recovery.sha(path)==digest
    proofs={arm:verify_scores(np.load(output/arm/'continuous_scores.npz'),item['metrics'],item['calibration']['threshold'])
            for arm,item in result['arms'].items()}
    old_diagnostic=root/'rasr_research/runs/tuning-us-mt-20261125/covered-view-cv/post-confirmation-diagnostic-v2.json'
    collisions=recovery.read(old_diagnostic)
    attacks=collisions['attack_test_count']; collisions_count=collisions['real_normal_rows_device_sequence_equal_to_an_attack']
    metrics=result['arms']['B3']['metrics']
    report={'scenario':'US-MT','completed':True,
            'user_goal_above_archived_Gen_GCAD':metrics['f1_score']>result['historical_reference']['f1_score'],
            'above_same_repaired_TOF_Gen_GCAD':metrics['f1_score']>result['arms']['historical']['metrics']['f1_score'],
            'stable_incremental_RaSR_benefit_established':False,
            'pre_target_lock_commit':'6300ef7','predeclared_protocol_commit':'2bb27c6',
            'metrics':{arm:item['metrics'] for arm,item in result['arms'].items()},
            'old_archived_Gen_GCAD_metrics':result['historical_reference'],
            'old_B3_original_parameters_metrics':recovery.read(root/'rasr_research/runs/stability-us-mt-20261126/evaluation/confirmation.json')['arms']['B3']['metrics'],
            'score_verification':proofs,
            'TOF_counts':{arm:{k:row[k] for k in ('raw_count','first_pass_count','candidate_count','restored_count','rejected_count','final_count')}
                          for arm,row in audit['arms'].items()},
            'training_budget':{'same_data_seed_probe_fits':3,'TOF_fits':sum(row['candidate_count']+2 for row in audit['arms'].values()),
                               'final_detector_fits':2,'final_seed':2024,'independent_final_repetitions':1},
            'new_Codex_generation_calls':0,'new_environments_downloads_installations':0,
            'RaSR_algorithm_or_detector_architecture_modified':False,
            'TOF_repair':'Opt-in baseline/candidate common seed; other loss, optimizer, epochs, IQR and admission rule unchanged.',
            'confirmed_findings':['Same-data no-op TOF validation loss changed with initialization; seed repetition reproduced all63 tensors.',
                                  'Both original B0 and B3 lost all anomaly recall under earlier small-LR early stopping; original15-epoch settings had recall1. This does not establish RaSR pollution as the sole cause.',
                                  'All66831 J records and505 actual Prompt J exposures satisfy the audited device/action dictionary contract; physical plausibility remains unproved.',
                                  'The device-only multiple detector ignores action/day/time. All25702 statistical replacements and172 actual statistical Prompt exposures have identical device inputs to parents. Prompt effects on Codex can still differ.'],
            'posthoc_information_loss_limit':{'existing_diagnostic_sha256':recovery.sha(old_diagnostic),
                'new_target_file_access_for_this_explanation':False,'used_for_parameter_or_data_selection':False,
                'normal_rows_identical_to_some_attack_device_input':collisions_count,
                'minimum_false_positives_if_recall_is_one_for_a_deterministic_device_only_detector':collisions_count,
                'conditional_F1_upper_bound_at_recall_one':2*attacks/(2*attacks+collisions_count),
                'not_an_unconditional_global_F1_bound':True},
            'limitations':result['limitations'],
            'files_sha256':{str(p):recovery.sha(p) for p in
                [output/'confirmation.json',output/'artifact-audit.json',output/'lock.json']+
                [output/arm/name for arm in ('historical','B3') for name in ('continuous_scores.npz','evaluation.log')]},
            'github_uploaded':False,'publication_policy':'No failed results uploaded; no push of local negative-history branch.'}
    report=json.loads(json.dumps(report))
    for path in (output/'completion.json',root/'rasr_research/formal_records/us-mt-paired-tof-20261126-completion.json'):
        if path.exists(): assert recovery.read(path)==report
        else: atomic_write_json(path,report)
    print(json.dumps({'goal_achieved':report['user_goal_above_archived_Gen_GCAD'],
                      'paired_gain':report['above_same_repaired_TOF_Gen_GCAD'],'metrics':report['metrics']}),flush=True)


if __name__=='__main__':main()
