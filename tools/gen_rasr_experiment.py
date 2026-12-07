"""Local Gen+RaSR experiment completion and preservation; never generate data here."""
import argparse
import copy
import json
import re
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import portable_project as portable

read, write, sha = portable.read, portable.write, portable.digest


def sealed_profile(folder, name):
    """Load a named calibration profile without replacing a sealed main result."""
    if not name or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError('Unsafe or missing profile name')
    manifest = {r['path']: r for r in read(folder / 'files.json')['files']}

    def checked(relative):
        record = manifest.get(relative)
        path = portable.inside(folder, relative)
        if record is None or not path.is_file() or sha(path) != record['sha256'] or path.stat().st_size != record['bytes']:
            raise ValueError('Sealed profile checksum mismatch: ' + relative)
        return path

    prefix = 'profiles/' + name + '/'
    spec = read(checked(prefix + 'recipe.json'))
    calibration = read(checked(prefix + 'calibration.json'))
    _, saved, base = portable.run_spec(folder.name)
    for key in ('method', 'dataset', 'source', 'target', 'seed', 'calls'):
        if spec.get(key) != base.get(key):
            raise ValueError('Profile does not belong to the frozen run: ' + key)
    for key in ('normal', 'attack'):
        if spec['assets'][key] != base['assets'][key]:
            raise ValueError('Profile changes frozen test assets')
    checkpoint = checked('detector/detector.pth')
    if sha(checkpoint) != calibration['checkpoint_sha256']:
        raise ValueError('Profile refers to another checkpoint')
    reference = read(checked(prefix + 'result.json'))
    scores_path = checked(prefix + 'continuous_scores.npz')
    return spec, calibration, checkpoint, reference, scores_path


def replay_profile(folder, name, output, device_name):
    """Read-only reproduction, no fitting, generation or sealed-result overwrite."""
    import numpy as np
    import torch
    from baseline1 import setup_seed
    from rasr_research.evaluation.tune_detector import model_for, vocabulary_size
    target = portable.inside(ROOT, output)
    if ROOT / 'runs' not in target.parents or target.exists():
        raise ValueError('Choose a fresh output file inside runs/')
    spec, calibration, checkpoint, reference, scores_path = sealed_profile(folder, name)
    setup_seed(spec['seed'])
    device = torch.device(device_name or ('cuda' if torch.cuda.is_available() else 'cpu'))
    for key in ('normal', 'attack'):
        portable.asset(spec, key, True)
    rows, labels = portable.test_rows(spec)
    model = model_for(vocabulary_size(spec['dataset']), device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    values = portable.scores(model, rows, spec, device)
    predictions = portable.decide(values, spec, calibration['threshold'])
    result = dict(scenario=read(folder / 'run.json')['scenario'], method=spec['method'], profile=name,
        threshold=calibration['threshold'], metrics=portable.metrics(labels, values, predictions),
        checkpoint_sha256=sha(checkpoint), generation_calls=0, training_runs=0,
        sealed_inputs_modified=False)
    with np.load(scores_path) as saved:
        if not np.array_equal(labels, saved['labels']):
            raise ValueError('Frozen profile label/order mismatch')
        result.update(cached_predictions_equal=bool(np.array_equal(predictions, saved['predictions'])),
            score_arrays_close=bool(np.allclose(values, saved['scores'], rtol=2e-4, atol=2e-6)),
            max_abs_score_difference=float(np.max(np.abs(values-saved['scores']))))
    result['threshold_metrics_match'] = result['metrics'] == reference['metrics']
    write(target, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not all(result[key] for key in ('cached_predictions_equal', 'score_arrays_close', 'threshold_metrics_match')):
        raise ValueError('Reproduction differs; saved output retained, sealed records unchanged')


def previous_ablation_checks(current_folder):
    checked = {}
    for folder in sorted((ROOT / 'runs').glob('gen-rasr-*')):
        if folder == current_folder or not (folder / 'seal.json').is_file():
            continue
        seal_record = read(folder / 'seal.json')
        if not seal_record.get('completed'):
            raise ValueError('Previous ablation is not marked complete: ' + folder.name)
        records = read(folder / 'files.json')['files']
        for record in records:
            path = portable.inside(folder, record['path'])
            if sha(path) != record['sha256'] or path.stat().st_size != record['bytes']:
                raise ValueError('Previous ablation artifact changed: ' + folder.name + '/' + record['path'])
        result = read(folder / 'result.json')
        _, saved, spec = portable.run_spec(folder.name)
        assert result['metrics']['f1_score'] == seal_record['f1_score']
        assert spec['calls'] == saved['calls'] == seal_record.get('completed_generation_slots', seal_record['actual_generation_calls'])
        checked[saved['scenario']] = dict(run=folder.name, files_verified=len(records),
                                          f1_score=result['metrics']['f1_score'], files_changed=False)
    return checked


def metadata(folder):
    if (folder / 'metadata-update.json').exists():
        raise ValueError('Metadata already registered; do not overwrite the original receipt')
    previous_runs = previous_ablation_checks(folder)
    sp_count = previous_runs.get('SP-ST', {}).get('files_verified', 0)
    manifest_path = ROOT / 'formal_experiments/_internal/release-manifest.json'
    before, release = read(manifest_path), read(ROOT / 'release.json')
    old_manifest_sha = sha(manifest_path)
    write(folder / 'release-manifest-before-entrypoint.json', before)
    write(folder / 'release-before-entrypoint.json', release)
    allowed = {'AGENTS.md', 'configs/gen_rasr.json', 'tools/portable_project.py', 'tests/test_gen_rasr.py',
               'tools/gen_rasr_experiment.py', 'project_directory.txt'}
    original_records = {r['path']: r for r in before['project_files']}
    records = copy.deepcopy(original_records)
    changed = {name for name in allowed if name not in records or sha(ROOT / name) != records[name]['sha256']}
    for name, record in records.items():
        if name not in allowed:
            assert sha(ROOT / name) == record['sha256'], name
    for name in changed:
        path = ROOT / name
        records[name] = dict(path=name, bytes=path.stat().st_size, sha256=sha(path))
    updated = copy.deepcopy(before)
    updated['project_files'] = sorted(records.values(), key=lambda r: r['path'])
    assert updated['files'] == before['files']
    write(manifest_path, updated)
    rules = {r['path']: r for r in release['repository_file_updates']}
    previous_hashes = {name: row['sha256'] for name, row in original_records.items()}
    previous_hashes[manifest_path.relative_to(ROOT).as_posix()] = old_manifest_sha
    for name in changed | {manifest_path.relative_to(ROOT).as_posix()}:
        rule = rules.get(name, {})
        previous = set(rule.get('previous_sha256', []))
        if name in previous_hashes:
            previous.add(previous_hashes[name])
        if rule.get('sha256'):
            previous.add(rule['sha256'])
        previous.update(r['base_sha256'] for r in release['overlay_files'] if r['path'] == name)
        rules[name] = dict(path=name, sha256=sha(ROOT / name), previous_sha256=sorted(previous))
    release['repository_file_updates'] = sorted(rules.values(), key=lambda r: r['path'])
    release['local_gen_rasr_revision'].update(scenarios=list(read(portable.recipe_file('Gen_RaSR'))['scenarios']),
        scenario=read(folder / 'run.json')['scenario'], independent_run_recipes=True, local_only=True)
    assert release['archives'] == read(folder / 'release-before-entrypoint.json')['archives']
    write(ROOT / 'release.json', release)
    receipt = dict(local_only=True, changed_or_added=sorted(changed), previous_SP_ST_files_verified=sp_count,
                   previous_ablations=previous_runs,
                   previous_SP_ST_files_changed=False, formal_asset_records_unchanged=True,
                   archives_changed=False, github_modified=False)
    write(folder / 'metadata-update.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


def attempt_accounting(folder, spec, authorization):
    """Separate successful prompt slots from explicitly authorized failed attempts."""
    slots = spec['calls']
    maximum = authorization['maximum_cli_calls']
    if maximum == slots and not (folder / 'resume-authorization.json').exists():
        return dict(completed_calls=slots, failed_calls=0, actual_cli_calls=slots)
    resume = read(folder / 'resume-authorization.json')
    failures = resume['failed_attempts']
    if (resume['run'] != folder.name or resume['method'] != 'Gen_RaSR'
            or resume['maximum_total_cli_calls'] != maximum or maximum != slots + len(failures)
            or not resume.get('human_authorized') or not failures):
        raise ValueError('Resume budget differs from its explicit authorization')
    seen = set()
    for failed in failures:
        call = failed['call']
        if not re.fullmatch(r'call-[0-9]{2}', call) or call in seen:
            raise ValueError('Invalid or duplicate authorized retry slot')
        seen.add(call)
        paths = {}
        for item in failed['files']:
            path = portable.inside(ROOT, item['path'])
            if sha(path) != item['sha256'] or path.stat().st_size != item['bytes']:
                raise ValueError('Archived failure checksum mismatch')
            paths[path.name] = path
        if not {'exit.json', 'stdout.txt', 'stderr.txt', 'worker-error.json', 'request.json', 'prompt.txt'} <= set(paths):
            raise ValueError('Archived failure receipt is incomplete')
        request = read(paths['request.json'])
        if sha(paths['prompt.txt']) != request['prompt_sha256'] or sha(folder / 'calls' / call / 'prompt.txt') != request['prompt_sha256']:
            raise ValueError('Retry changed the original prompt')
        if not read(paths['worker-error.json']).get('error'):
            raise ValueError('Archived receipt is not a failed attempt')
    return dict(completed_calls=slots, failed_calls=len(failures), actual_cli_calls=slots + len(failures))


def verify_format_repairs(folder):
    """Validate explicitly reviewed one-field formatting repairs, not new behaviors."""
    import ast
    auth_path = folder / 'format-repair-authorization.json'
    repairs = sorted((folder / 'calls').glob('*/format-repair.json'))
    if not auth_path.exists():
        if repairs:
            raise ValueError('Format repair lacks explicit authorization')
        return 0
    authorization = read(auth_path)
    expected = [portable.inside(folder, name) for name in authorization['repairs']]
    if (authorization['run'] != folder.name or authorization['method'] != 'Gen_RaSR'
            or not authorization.get('human_authorized') or sorted(expected) != repairs):
        raise ValueError('Unexpected format repair scope')
    for path in repairs:
        call = path.parent
        receipt = read(path)
        if not receipt.get('human_authorized') or receipt.get('model_called_again') is not False:
            raise ValueError('Format repair is not authorized as a local correction')
        if receipt['operation'] != 'delete_one_adjacent_duplicated_device_field':
            raise ValueError('Unsupported format repair')
        archived = {}
        for item in receipt['original_files']:
            original = portable.inside(ROOT, item['path'])
            if sha(original) != item['sha256'] or original.stat().st_size != item['bytes']:
                raise ValueError('Format repair archive checksum mismatch')
            archived[original.name] = item['sha256']
        if not {'stdout.txt', 'stderr.txt', 'prompt.txt', 'request.json', 'exit.json', 'worker-error.json'} <= set(archived):
            raise ValueError('Format repair archive is incomplete')
        if any(sha(call / name) != archived[name] for name in ('stdout.txt', 'prompt.txt', 'request.json', 'exit.json')):
            raise ValueError('Format repair changed an original CLI receipt')
        if sha(call / 'stdout.txt') != receipt['raw_stdout_sha256'] or sha(call / 'response.txt') != receipt['response_sha256']:
            raise ValueError('Format repair output checksum mismatch')
        from codex_backend import CodexClient
        original = CodexClient.extract_sequence_block((call / 'stdout.txt').read_text(encoding='utf-8'))
        before = ast.literal_eval(original[4:-4].strip())
        after = CodexClient.parse_sequence_block((call / 'response.txt').read_text(encoding='utf-8'))
        seq, field = receipt['sequence_index'], receipt['field_index']
        if not (0 <= seq < len(before) and field >= 1 and field % 4 == 3):
            raise ValueError('Invalid duplicated-device deletion position')
        row = before[seq]
        if not (field + 1 < len(row) and row[field-1] == row[field] == receipt['removed_value']
                and row[field+1].startswith(row[field] + ':')):
            raise ValueError('Deleted field is not an adjacent duplicated device')
        expected_rows = copy.deepcopy(before)
        del expected_rows[seq][field]
        if after != expected_rows:
            raise ValueError('Repair changed more than its single authorized field')
    return len(repairs)


def complete(folder):
    _, saved, spec = portable.run_spec(folder.name)
    authorization = read(folder / 'generation-authorization.json')
    scenario, budget = saved['scenario'], spec['calls']
    if saved['method'] != 'Gen_RaSR' or authorization['scenario'] != scenario:
        raise ValueError('Authorization belongs to another method/scenario')
    accounting = attempt_accounting(folder, spec, authorization)
    if (folder / 'stage.json').exists() or (folder / 'result.json').exists():
        raise ValueError('Stages have already started; inspect them instead of automatically retraining')
    write(folder / 'effective_recipe.json', spec)
    started = time.time()
    while True:
        errors = list((folder / 'calls').glob('call-*/worker-error.json'))
        if errors:
            raise ValueError('Generation failure retained; downstream stages stopped: ' + str(errors[0]))
        calls = sorted((folder / 'calls').glob('call-*'))
        if len(calls) != budget:
            raise ValueError('Queue size differs from the approved budget')
        if all((call / 'response.txt').exists() for call in calls):
            break
        if time.time() - started > 7200:
            raise ValueError('Generation wait expired; no additional model calls were made')
        time.sleep(5)
    sys.path.insert(0, str(ROOT / 'SmartGen'))
    from codex_backend import CodexClient
    changes = read(folder / 'ablation.json')['changes']
    assert len(changes) == len(spec['templates']) == budget
    counts = []
    for call, template, change in zip(calls, spec['templates'], changes):
        assert read(call / 'exit.json')['returncode'] == 0
        assert sha(call / 'prompt.txt') == read(call / 'request.json')['prompt_sha256']
        original = portable.inside(ROOT, template['prompt'])
        changed, _ = portable.remove_gcad_prompt_guidance(original.read_text(encoding='utf-8'),
            spec.get('allow_absent_gcad_guidance', False))
        assert (call / 'prompt.txt').read_text(encoding='utf-8') == changed
        assert sha(original) == change['source_prompt_sha256']
        assert read(call / 'input_audit.json')['records'] == read(ROOT / template['audit'])['records']
        counts.append(len(CodexClient.parse_sequence_block((call / 'response.txt').read_text(encoding='utf-8'))))
    repaired = verify_format_repairs(folder)
    write(folder / 'generation-summary.json', dict(**accounting,
        raw_text_sequences=sum(counts), sequences_per_call=counts,
        format_corrected_calls=repaired,
        actual_model=spec['model'], reused_full_model_responses=False,
        all_prompts_only_removed_GCAD=True, all_SSC_example_records_unchanged=True))
    stages = [('postprocess', ['postprocess', '--run', folder.name]),
              ('train', ['train', '--run', folder.name]),
              ('evaluate', ['evaluate', '--method', 'Gen_RaSR', '--scenario', scenario,
                            '--run', folder.name, '--device', 'cuda'])]
    for name, arguments in stages:
        print('START ' + name, flush=True)
        write(folder / 'stage.json', dict(stage=name, state='running', started_unix=time.time()))
        with (folder / (name + '-command.log')).open('w', encoding='utf-8') as log:
            process = subprocess.run([sys.executable, '-u', 'smartgen.py'] + arguments,
                                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        write(folder / 'stage.json', dict(stage=name, state='finished' if process.returncode == 0 else 'failed',
                                         returncode=process.returncode, finished_unix=time.time()))
        if process.returncode:
            raise ValueError('Stage failed; inspect without automatic retry: ' + name)
        print('FINISH ' + name, flush=True)
    result = read(folder / 'result.json')
    selection, calibration = read(folder / 'selection.json'), read(folder / 'detector/calibration.json')
    full = read(ROOT / 'formal_experiments/Gen_GCAD_RaSR' / scenario / 'result.json')['metrics']['f1_score']
    gcad = read(ROOT / 'formal_experiments/Gen_GCAD' / scenario / 'result.json')['metrics']['f1_score']
    original = authorization['original_gen_reference']['f1_score']
    current = result['metrics']['f1_score']
    summary = dict(scenario=scenario, method='Gen+RaSR', metrics=result['metrics'],
        original_Gen=authorization['original_gen_reference'], Gen_GCAD_F1=gcad, Gen_GCAD_RaSR_F1=full,
        difference_from_Gen_percentage_points=100*(current-original),
        difference_from_full_percentage_points=100*(current-full),
        within_requested_comparison_range=original < current < full,
        generation=read(folder / 'generation-summary.json'), selection=selection,
        tof=read(folder / 'tof.json'), calibration=calibration,
        test_used_for_parameter_selection=False, parameter_searches=0,
        new_scenarios_run=1, github_modified=False, existing_formal_records_overwritten=False)
    write(folder / 'summary.json', summary)
    lines = [scenario + ' Gen+RaSR 实验结果', '',
             '方法：保留RaSR C/T/S增强、SSC、GSS；移除GCAD方向关系提示。',
             '实际Codex调用：{}次（成功任务{}个，保留失败尝试{}次）；没有复用完整组生成响应。'.format(
                 accounting['actual_cli_calls'], budget, accounting['failed_calls']),
             'Prompt示例：{}条，其中RaSR增强{}条；无强制配额。'.format(
                 selection['actual_prompt_examples'], selection['actual_J_prompt_examples']), '',
             '原Gen（论文报告）：{:.6f}%'.format(100*original),
             'Gen+GCAD（已有正式组）：{:.6f}%'.format(100*gcad),
             'Gen+RaSR（本次实测）：{:.6f}%'.format(100*current),
             'Gen+GCAD+RaSR（已有正式组）：{:.6f}%'.format(100*full), '', '本次完整指标：']
    lines.extend('{}: {}'.format(k, v) for k, v in result['metrics'].items())
    lines.extend(['', '原Gen来源：' + authorization['original_gen_reference']['source'],
                  '数据、配置、生成记录、TOF、模型及连续评分均保存在本运行目录。',
                  '未覆盖已有正式组及之前各组消融记录，未上传GitHub。'])
    (folder / 'report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def seal(folder):
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    if (folder / 'files.json').exists():
        raise ValueError('Run already sealed; preserve the original manifest')
    _, saved, spec = portable.run_spec(folder.name)
    summary, result = read(folder / 'summary.json'), read(folder / 'result.json')
    m = result['metrics']
    with np.load(folder / 'detector/continuous_scores.npz') as scores:
        y, p, values = scores['labels'], scores['predictions'], scores['scores']
        counts = dict(TP=int(((y == 1) & (p == 1)).sum()), TN=int(((y == 0) & (p == 0)).sum()),
                      FP=int(((y == 0) & (p == 1)).sum()), FN=int(((y == 1) & (p == 0)).sum()))
        assert all(m[k] == v for k, v in counts.items())
        assert abs(m['f1_score']-2*m['TP']/(2*m['TP']+m['FP']+m['FN'])) < 1e-14
        assert abs(m['auroc']-roc_auc_score(y, values)) < 1e-14
        assert abs(m['auprc']-average_precision_score(y, values)) < 1e-14
        test_count = len(y)
    assert summary['calibration']['target_test_read'] is False
    assert summary['calibration']['parameters'] == spec['detector']
    authorization = read(folder / 'generation-authorization.json')
    accounting = attempt_accounting(folder, spec, authorization)
    assert all(summary['generation'][key] == value for key, value in accounting.items())
    assert summary['generation'].get('format_corrected_calls', 0) == verify_format_repairs(folder)
    manifest = read(ROOT / 'formal_experiments/_internal/release-manifest.json')
    assert manifest['files'] == read(folder / 'release-manifest-before-entrypoint.json')['files']
    suites = ET.parse(folder / 'tests.xml').getroot().findall('testsuite')
    assert sum(int(s.attrib.get(k, 0)) for s in suites for k in ('failures', 'errors', 'skipped')) == 0
    tests = sum(int(s.attrib['tests']) for s in suites)
    verification = read(folder / 'verification.json')
    assert verification['verified'] and verification['full']
    previous = previous_ablation_checks(folder)
    sp_count = previous.get('SP-ST', {}).get('files_verified', 0)
    code = []
    for record in manifest['project_files']:
        if record['path'].endswith('.py') or record['path'].startswith('configs/'):
            assert sha(ROOT / record['path']) == record['sha256'], record['path']
            code.append(dict(path=record['path'], sha256=record['sha256']))
    write(folder / 'code-fingerprints.json', dict(code_copied=False, files=code))
    files = [dict(path=p.relative_to(folder).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(folder.rglob('*')) if p.is_file() and '__pycache__' not in p.parts
             and p.name not in {'files.json', 'seal.json'}]
    write(folder / 'files.json', dict(files=files))
    receipt = dict(scenario=saved['scenario'], method='Gen_RaSR', completed=True,
        sealed_file_count=len(files), sealed_bytes=sum(f['bytes'] for f in files), f1_score=m['f1_score'],
        actual_generation_calls=accounting['actual_cli_calls'], completed_generation_slots=spec['calls'],
        failed_generation_attempts=accounting['failed_calls'], generated_rows=summary['tof']['input_count'],
        tof_retained_rows=summary['tof']['final_count'], train_rows=summary['calibration']['train_count'],
        validation_rows=summary['calibration']['validation_count'], test_rows=test_count,
        metrics_match_saved_predictions=True, tests_passed=tests, file_verification=verification,
        previous_SP_ST_files_verified=sp_count, previous_SP_ST_files_changed=False, previous_ablations=previous,
        existing_formal_records_changed=False, github_modified=False, parameter_searches=0)
    write(folder / 'seal.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['metadata', 'complete', 'seal', 'replay-profile'])
    parser.add_argument('--run', required=True)
    parser.add_argument('--profile')
    parser.add_argument('--output', help='Fresh repository-relative file within runs/, for replay-profile')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    folder = portable.run_folder(args.run)
    if not folder.is_dir():
        parser.error('Prepare the authorized run first')
    if args.action == 'replay-profile':
        if not args.profile or not args.output:
            parser.error('replay-profile requires --profile and --output')
        replay_profile(folder, args.profile, args.output, args.device)
    else:
        globals()[args.action](folder)


if __name__ == '__main__':
    main()
