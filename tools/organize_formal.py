"""Collect the human-selected 9+8 results without training or changing metrics.

User-facing summaries are intentionally short. Original configuration,
scores and full run records stay in the separate internal view.
"""
import argparse
import ast
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import zipfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('//wsl.localhost/Ubuntu-22.04/home/heyang/projects/SmartGen_GCAD' if os.name == 'nt' else '/home/heyang/projects/SmartGen_GCAD')
SUITE = ROOT / 'formal_experiments'
OTHER = ROOT / 'other_experiments'
PUBLIC = ROOT / 'publication/formal_17'
RECORDS = ROOT / 'rasr_research/formal_records'
ORDER = [d + '-' + t for d in ('SP', 'US', 'FR') for t in ('ST', 'DT', 'MT')]
TASKS = {'ST': ('winter', 'spring'), 'DT': ('daytime', 'night'), 'MT': ('single', 'multiple')}
METRICS = ('f1_score', 'precision', 'recall', 'FPR', 'FNR', 'auroc', 'auprc', 'accuracy', 'TP', 'TN', 'FP', 'FN')
GENERATION = {
    'SP-ST': 'formal-20261124', 'US-ST': 'formal-20261124',
    'FR-ST': 'formal-fr-st-20261124', 'SP-DT': 'formal-sp-dt-20261125',
    'US-DT': 'formal-us-dt-20261125', 'FR-DT': 'formal-fr-dt-20261125',
    'SP-MT': 'formal-sp-mt-20261125', 'US-MT': 'formal-us-mt-20261125',
}
ARCHIVE_NAME = 'smartgen-formal-17-core-20261129.zip'
SUPPLEMENT_NAME = 'smartgen-formal-17-gen-gcad-20261129.zip'
CONTROL_FILES = {'manifest.json', 'release-manifest.json', 'verification.json',
                 'publication.json', 'bundle-receipt.json', 'upload-plan.json',
                 'organization-completion.json', 'layout-correction.json', 'migration-verification.json'}


def active_code_paths():
    directories = ('SmartGen', 'rasr_research', 'rasr_research/pipeline',
                   'rasr_research/evaluation', 'rasr_research/support', 'rasr_research/archiving')
    return [p for directory in directories for p in (ROOT / directory).glob('*.py')]


def required_research_code():
    pool = {p.stem: p for p in active_code_paths() if p.name != '__init__.py'}
    pending = ['formal_experiment', 'prepare_b3_source', 'codex_worker', 'tune_detector', 'ssc_input',
               'tune_mt_stability', 'calibrate_mt_source', 'evaluate_mt_boundary', 'verify_mt_boundary_bundle', 'save_formal']
    needed = set()
    while pending:
        name = pending.pop()
        if name in needed or name not in pool:
            continue
        needed.add(name)
        for node in ast.walk(ast.parse(pool[name].read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and node.module:
                pending.append(node.module.split('.')[-1])
                pending.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                pending.extend(alias.name.split('.')[-1] for alias in node.names)
    return needed


def project_files():
    """Reference canonical project files; never create a second source tree."""
    needed = required_research_code()
    paths = [p for p in active_code_paths() if p.stem in needed or p.name == '__init__.py']
    paths += list((ROOT / 'SmartGen').glob('*_keys_best.txt'))
    paths += [ROOT / name for name in ('environment.yml', 'LICENSE',
              'tools/organize_formal.py', 'tools/publish_formal_suite.py', 'project_directory.txt',
              'rasr_research/generation-policy.json', 'tests/test_formal_organization.py',
              'tests/test_project_layout.py', 'tests/test_active_assets.py')]
    paths += [ROOT / name for name in ('smartgen.py', 'tools/__init__.py', 'tools/portable_project.py', 'tools/build_portable.py',
              'tools/check_portable.py', 'requirements-runtime.txt', 'README.md', '.gitignore', '.gitattributes',
              'tests/test_portable_project.py')]
    paths += list((ROOT / 'configs').glob('*.json')) + list((ROOT / 'docs').glob('*.md'))
    return sorted(set(paths))


def upload_allowed(relative):
    """Nine Gen+GCAD and eight RaSR groups; no other experiments."""
    path = Path(relative); parts = path.parts
    if not parts or parts[0] in ('other_experiments', 'legacy_records', 'legacy_code'):
        return False
    if parts[0] == 'code':
        return False
    if parts[0] == 'Gen_GCAD':
        return len(parts) >= 2 and parts[1] in ORDER
    if parts[0] == 'Gen_GCAD_RaSR' and (len(parts) < 2 or parts[1] not in GENERATION):
        return False
    if parts[:2] == ('datasets', 'augmentation'):
        return len(parts) == 4 and parts[2] in GENERATION and path.name in {
            'I.pkl', 'B3_J.pkl', 'relations.npz', 'split.json', 'manifest.json'}
    if parts[0] == '_internal':
        return path.name == 'release-manifest.json'
    if parts[0] == 'Gen_GCAD_RaSR' and '_internal' in parts:
        rest = parts[parts.index('_internal') + 1:]
        if not rest or rest[0] in ('selected-run',):
            return False
        if len(rest) == 1 and rest[0] in ('result.json', 'registered_entry.json'):
            return False
        if rest[0] == 'generation' and path.name == 'result.json':
            return False
    return True


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def native_path(value):
    text = str(value).replace('\\', '/')
    if os.name == 'nt' and text.startswith('/mnt/c/'):
        return Path('C:/' + text[len('/mnt/c/'):])
    if os.name == 'nt' and text.startswith('/home/heyang/projects/SmartGen_GCAD/'):
        return SOURCE / text[len('/home/heyang/projects/SmartGen_GCAD/'):]
    return Path(value)


def output(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    path.write_text(value, encoding='utf-8')


def metrics(value):
    result = {k: value[k] for k in METRICS if k in value}
    if all(k in result for k in ('TP', 'TN', 'FP', 'FN')):
        tp, tn, fp, fn = (result[k] for k in ('TP', 'TN', 'FP', 'FN'))
        expected = 2 * tp / (2 * tp + fp + fn) if tp else 0.
        assert abs(expected - result['f1_score']) < 1e-12
        result.setdefault('accuracy', (tp + tn) / (tp + tn + fp + fn))
    return result


class Collector:
    def __init__(self):
        self.files = {}; self.selected = set(); self.trusted = {}

    def trust_archive(self, archive, record):
        for item in record.get('files', []):
            self.trusted[str((archive / item['path']).resolve())] = (item['size'], item['sha256'])

    def add(self, source, dest):
        source = native_path(source); dest = Path(dest)
        assert source.is_file(), source
        assert dest.is_relative_to(SUITE) if hasattr(dest, 'is_relative_to') else SUITE in dest.parents
        assert source.name not in ('auth.json', 'credentials.json', '.env')
        expected = self.trusted.get(str(source.resolve()))
        if expected:
            assert source.stat().st_size == expected[0]
            digest = expected[1]
        else:
            digest = sha(source)
        if dest.exists():
            assert sha(dest) == digest, 'Refuse changing existing snapshot: ' + str(dest)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, dest)
            assert sha(dest) == digest, 'Copied file differs from source/archive checksum'
        name = dest.relative_to(SUITE).as_posix()
        self.files[name] = dict(path=name, bytes=source.stat().st_size, sha256=digest, original=str(source))
        self.selected.add(source.resolve())

    def tree(self, source, dest, predicate=lambda p: True):
        source = Path(source)
        if not source.exists():
            return
        for path in sorted(source.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and predicate(path):
                name = path.relative_to(source)
                if path.name.lower() == 'readme.md':
                    name = name.with_name('archive_readme.txt')
                self.add(path, Path(dest) / name)


def group_summary(folder, scenario, method, values, reference=None):
    values = metrics(values)
    item = dict(id=scenario + '-' + method.replace('+', '_'), scenario=scenario,
                method=method, status='正式实验组', metrics=values)
    if reference is not None:
        item['Gen_GCAD_F1'] = reference['f1_score']
        item['F1提升_百分点'] = 100 * (values['f1_score'] - reference['f1_score'])
        assert item['F1提升_百分点'] > 0
    output(folder / 'result.json', item)
    text = [scenario + ' ' + method + ' 正式实验结果', '',
            'F1：{:.6f}%'.format(100 * values['f1_score']),
            'Precision：{:.6f}%'.format(100 * values['precision']),
            'Recall：{:.6f}%'.format(100 * values['recall']),
            'FPR：{:.6f}%'.format(100 * values['FPR']),
            'FNR：{:.6f}%'.format(100 * values['FNR'])]
    for name in ('auroc', 'auprc'):
        if name in values:
            text.append(name.upper() + '：{:.10f}'.format(values[name]))
    if reference is not None:
        text += ['', '对应 Gen+GCAD F1：{:.6f}%'.format(100 * reference['f1_score']),
                 '加入 RaSR 后 F1 提升：{:.6f} 个百分点'.format(item['F1提升_百分点'])]
    text += ['', '数据：data/', '模型：models/', '详细运行记录：_internal/', '']
    output(folder / 'report.txt', '\n'.join(text))
    return item


def add_baselines(collect, registry):
    groups = []; archives = {}
    for archive in sorted((SOURCE / 'experiment_archive/formal').iterdir()):
        if not (archive / 'manifest.json').exists():
            continue
        record = read(archive / 'manifest.json'); config = record['config']
        collect.trust_archive(archive, record)
        task = next(k for k, v in TASKS.items() if v == (config['original_environment'], config['target_environment']))
        scenario = config['dataset'].upper() + '-' + task
        assert scenario not in archives
        archives[scenario] = archive
        folder = SUITE / 'Gen_GCAD' / scenario
        values = dict(record['metrics']['metrics'])
        entry = next((g for g in registry['formal_groups'] if g['scenario'] == scenario), None)
        if entry:
            reference = entry['Gen_GCAD_reference_metrics']
            assert abs(values['f1_score'] - reference['f1_score']) < 1e-12
            for name in ('auroc', 'auprc'):
                if name in reference:
                    values[name] = reference[name]
        elif scenario == 'FR-MT':
            values.update(read(RECORDS / 'cross-mt-20261126-evidence-v3.json')['datasets']['fr']['historical_score_audit']['metrics'])
        groups.append(group_summary(folder, scenario, 'Gen+GCAD', values))
        print('COLLECT Gen+GCAD ' + scenario, flush=True)
        for path in sorted(archive.rglob('*')):
            if not path.is_file():
                continue
            name = path.relative_to(archive)
            if path.suffix == '.pth':
                destination = folder / 'models' / name
            elif path.suffix == '.pkl':
                destination = folder / 'data' / name
            elif path.suffix == '.npz':
                destination = folder / '_internal/scores' / name
            else:
                if path.name.lower() == 'readme.md':
                    name = name.with_name('archive_readme.txt')
                destination = folder / '_internal/archive' / name
            collect.add(path, destination)
        # Record the historical commit, not an extra copy of the project code.
        commit = record.get('provenance', {}).get('generation_manifest', {}).get('git_commit')
        if commit:
            output(folder / '_internal/code.json', dict(git_commit=commit,
                project_path='SmartGen', code_copied_into_results=False))
    assert set(archives) == set(ORDER)
    return groups, archives


def add_rasr(collect, registry):
    groups = []
    for entry in sorted(registry['formal_groups'], key=lambda g: ORDER.index(g['scenario'])):
        scenario = entry['scenario']; dataset = scenario[:2].lower()
        folder = SUITE / 'Gen_GCAD_RaSR' / scenario
        result_path = ROOT / entry['result'].replace('\\', '/')
        assert sha(result_path) == entry['result_sha256']
        group = group_summary(folder, scenario, 'Gen+GCAD+RaSR', entry['metrics'], entry['Gen_GCAD_reference_metrics'])
        collect.add(result_path, folder / '_internal/result.json')
        output(folder / '_internal/registered_entry.json', entry)
        generation_root = ROOT / 'rasr_research/runs' / GENERATION[scenario]
        generation = generation_root / dataset / 'seed-2024/B3'
        # Only the selected detector belongs in the 17-group model collection.
        separate = 'tuned' in entry['id'] or scenario == 'US-MT'
        for path in sorted(generation.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or any('failed' in x for x in path.parts):
                continue
            rel = path.relative_to(generation)
            if separate and 'anomaly_runs' in rel.parts:
                continue
            if path.suffix == '.pth':
                destination = folder / 'models/generation' / rel
            elif path.suffix == '.pkl':
                destination = folder / 'data/generation' / rel
            else:
                destination = folder / '_internal/generation' / rel
            collect.add(path, destination)
        for name in ('protocol.json', 'active-scope.json', 'active-scope-us.json', 'compression.json'):
            if (generation_root / name).exists():
                collect.add(generation_root / name, folder / '_internal/generation-root' / name)
        collect.tree(generation_root / dataset / 'selection/B3', folder / '_internal/SSC')
        source_env, target_env = TASKS[scenario[-2:]]
        archived = list((SOURCE / 'experiment_archive/formal').glob(dataset + '_' + source_env + '_to_' + target_env + '_*'))
        assert len(archived) == 1
        collect.add(archived[0] / 'artifacts/ssc/model.pth', folder / 'models/ssc/model.pth')
        collect.tree(archived[0] / 'artifacts/gss', folder / '_internal/gss')
        collect.tree(archived[0] / 'artifacts/gcad', folder / '_internal/gcad')
        if separate:
            selected = (ROOT / 'rasr_research/runs/stability-us-mt-20261126/evaluation/B3'
                        if scenario == 'US-MT' else result_path.parent / 'B3')
            for path in sorted(selected.rglob('*')):
                if not path.is_file():
                    continue
                rel = path.relative_to(selected)
                if path.suffix == '.pth':
                    destination = folder / 'models/detector' / rel
                elif path.suffix == '.pkl':
                    destination = folder / 'data/detector' / rel
                else:
                    destination = folder / '_internal/detector' / rel
                collect.add(path, destination)
            for path in sorted(result_path.parent.glob('*.json')):
                collect.add(path, folder / '_internal/selected-run' / path.name)
            if scenario == 'US-MT':
                collect.tree(result_path.parent / 'B3', folder / '_internal/selected-scores')
                protocol = read(result_path.parent / 'protocol.json')
                collect.add(protocol['arms']['B3']['source_scores'], folder / '_internal/selected-scores/source-scores.npz')
                pool = read(ROOT / 'rasr_research/runs/stability-us-mt-20261126/protocol.json')['input']['B3']
                collect.add(pool['path'], folder / 'data/detector/final-TOF.pkl')
        else:
            detectors = list((generation / 'runtime/anomaly_runs').glob('*/detector.pth'))
            assert len(detectors) == 1
        source_env = TASKS[scenario[-2:]][0]
        candidates = [ROOT / 'rasr_research/runs/b3-source-20261124' / dataset / 'prepared',
                      ROOT / 'rasr_research/runs/b3-source-20261125' / (dataset + '-' + source_env) / 'prepared']
        prepared = candidates[0] if source_env == 'winter' else candidates[1]
        if source_env == 'winter' and dataset in ('sp', 'us'):
            prepared = ROOT / 'rasr_research/runs/pilot-20261124' / dataset / 'prepared'
        assert prepared.exists(), prepared
        collect.tree(prepared, SUITE / 'datasets/augmentation' / scenario, lambda p: not p.name.startswith('B1'))
        group['data_directory'] = str(folder.relative_to(SUITE) / 'data')
        groups.append(group)
        print('COLLECT Gen+GCAD+RaSR ' + scenario, flush=True)
    assert len(groups) == 8
    return groups


def add_common(collect, archives):
    # This directory contains results and data only. Code stays at its real path.
    for dataset in ('sp', 'us', 'fr'):
        assert (SUITE / 'datasets/semantic_embeddings' / (dataset + '_embeddings.json')).is_file(), 'Restore shared assets from the formal data archive first'
    for scenario in ORDER:
        ds = scenario[:2].lower(); origin, target = TASKS[scenario[-2:]]
        for name in ('trn.pkl', 'split_trn.pkl'):
            path = SOURCE / 'SmartGen/IoT_data' / ds / origin / name
            if path.exists():
                collect.add(path, SUITE / 'datasets/source' / ds / origin / name)
        path = SOURCE / 'SmartGen/IoT_data' / ds / target / 'split_test.pkl'
        collect.add(path, SUITE / 'datasets/test' / ds / target / 'normal.pkl')
        attack = {'spring': 'heater', 'night': 'time', 'multiple': 'tv'}[target]
        path = SOURCE / 'SmartGen/attack' / ds / ('labeled_' + ds + '_' + target + '_attack_' + attack + '.pkl')
        collect.add(path, SUITE / 'datasets/test' / ds / target / 'attack.pkl')
    # Full, unchanged legacy records are the internal edition, not the reading overview.
    collect.tree(RECORDS, SUITE / '_internal/legacy_records')
    if not (SUITE / '_internal/previous_project_readme.txt').exists():
        collect.add(ROOT / 'README.md', SUITE / '_internal/previous_project_readme.txt')


def collect_other(collect, registry):
    records = []
    old_runs = ROOT / 'rasr_research/runs'
    for base in sorted(old_runs.iterdir()):
        if not base.is_dir():
            continue
        if base.name.startswith('runtime-'):
            records.append(dict(directory=base.name, files=0, bytes=0, cache_kept_at_original_path=str(base)))
            continue
        count = size = 0
        for path in sorted(base.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or path.resolve() in collect.selected:
                continue
            if path.name in ('auth.json', 'credentials.json', '.env'):
                raise ValueError('Unexpected credential file: ' + str(path))
            dest = OTHER / 'runs' / path.relative_to(old_runs)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                # Immutable binary outputs may share storage; text is independently copied.
                if path.suffix in ('.pth', '.pkl', '.npz'):
                    try:
                        os.link(path, dest)
                    except OSError:
                        shutil.copy2(path, dest)
                else:
                    shutil.copy2(path, dest)
            assert dest.stat().st_size == path.stat().st_size
            count += 1; size += path.stat().st_size
        if count:
            records.append(dict(directory=base.name, files=count, bytes=size))
            print('OTHER ' + base.name + ' files=' + str(count), flush=True)
    summary = [dict(id=r['id'], scenario=r.get('scenario'), status='其他实验记录', metrics=metrics(r['metrics']) if 'metrics' in r else {},
                    original_result=r.get('result')) for r in registry.get('supporting_groups', [])]
    output(OTHER / 'other_results.json', dict(groups=summary, directories=records))
    output(OTHER / 'index.txt', '其他实验记录\n\n未纳入17组正式结果的运行材料统一整理在runs/。\n原工作路径保留兼容，数据没有删除。\n\n' +
           '\n'.join(r['directory'] + '：' + str(r['files']) + '个文件' for r in records) + '\n')
    return records


def resume():
    """Finish indexing already collected files; never repeat expensive source copies."""
    registry = read(RECORDS / 'registry.json'); collect = Collector(); groups = []
    for family in ('Gen_GCAD', 'Gen_GCAD_RaSR'):
        for folder in sorted((SUITE / family).iterdir()):
            groups.append(read(folder / 'result.json'))
    assert len(groups) == 17
    for entry in registry['formal_groups']:
        scenario = entry['scenario']; dataset = scenario[:2].lower()
        folder = SUITE / 'Gen_GCAD_RaSR' / scenario
        root = ROOT / 'rasr_research/runs' / GENERATION[scenario]
        generation = root / dataset / 'seed-2024/B3'
        for path in generation.rglob('*'):
            if path.is_file():
                relative = path.relative_to(generation)
                if any((folder / prefix / relative).exists() for prefix in ('models/generation', 'data/generation', '_internal/generation')):
                    collect.selected.add(path.resolve())
        for path in (root / dataset / 'selection/B3').rglob('*'):
            if path.is_file():
                collect.selected.add(path.resolve())
        for name in ('protocol.json', 'active-scope.json', 'active-scope-us.json', 'compression.json'):
            if (folder / '_internal/generation-root' / name).exists():
                collect.selected.add((root / name).resolve())
        result = ROOT / entry['result'].replace('\\', '/')
        collect.selected.add(result.resolve())
        if 'tuned' in entry['id'] or scenario == 'US-MT':
            selected = ROOT / 'rasr_research/runs/stability-us-mt-20261126/evaluation/B3' if scenario == 'US-MT' else result.parent / 'B3'
            collect.selected.update(p.resolve() for p in selected.rglob('*') if p.is_file())
            collect.selected.update(p.resolve() for p in result.parent.glob('*.json'))
        source_env = TASKS[scenario[-2:]][0]
        prepared = (ROOT / 'rasr_research/runs/pilot-20261124' / dataset / 'prepared' if source_env == 'winter' and dataset in ('sp', 'us') else
            ROOT / 'rasr_research/runs/b3-source-20261124/fr/prepared' if source_env == 'winter' else
            ROOT / 'rasr_research/runs/b3-source-20261125' / (dataset + '-' + source_env) / 'prepared')
        collect.selected.update(p.resolve() for p in prepared.rglob('*') if p.is_file() and not p.name.startswith('B1'))
    others = collect_other(collect, registry)
    write_index(groups)
    files = []
    for path in sorted(SUITE.rglob('*')):
        if path.is_file() and path.name not in CONTROL_FILES:
            files.append(dict(path=path.relative_to(SUITE).as_posix(), bytes=path.stat().st_size, sha256=sha(path), original=None))
    output(SUITE / '_internal/manifest.json', dict(version=1, groups=17, files=files,
        other_directories=len(others), experiments_started=0, original_paths_preserved=True))
    print('INDEXED COLLECTED FILES ' + str(len(files)), flush=True)


def write_index(groups):
    groups.sort(key=lambda g: (g['method'].count('+'), ORDER.index(g['scenario'])))
    summary = dict(正式组数=17, Gen_GCAD组数=9, Gen_GCAD_RaSR组数=8, groups=groups)
    output(SUITE / 'results.json', summary)
    for group in groups:
        name = 'Gen_GCAD' if group['method'] == 'Gen+GCAD' else 'Gen_GCAD_RaSR'
        folder = SUITE / name / group['scenario']
        files = []
        for directory in ('data', 'models'):
            for path in sorted((folder / directory).rglob('*')):
                if path.is_file():
                    files.append(dict(path=path.relative_to(folder).as_posix(), bytes=path.stat().st_size))
        output(folder / 'files.json', dict(scenario=group['scenario'], method=group['method'], files=files))
    rows = []
    for scenario in ORDER:
        old = next(g for g in groups if g['scenario'] == scenario and g['method'] == 'Gen+GCAD')
        new = next((g for g in groups if g['scenario'] == scenario and g['method'] == 'Gen+GCAD+RaSR'), None)
        rows.append((scenario, 100 * old['metrics']['f1_score'], 100 * new['metrics']['f1_score'] if new else None,
                     new['F1提升_百分点'] if new else None))
    text = ['正式实验目录', '', '共17组：9组Gen+GCAD，8组Gen+GCAD+RaSR。', '',
            'formal_experiments/', '  index.html          点击浏览各组报告',
            '  results.json        17组完整指标', '  Gen_GCAD/              9组正式结果',
            '  Gen_GCAD_RaSR/         8组正式结果', '  datasets/              共用源数据、测试数据及增强数据',
            '  _internal/             完整配置、日志及原始记录',
            '../SmartGen/             原项目代码（不复制到结果目录）',
            '../rasr_research/        实验运行脚本（保留原路径）',
            '../other_experiments/    其他实验，单独存放', '', '各组目录：']
    for scenario in ORDER:
        text.append('  Gen_GCAD/' + scenario + '/    report.txt、result.json、data/、models/、_internal/')
    for scenario in ORDER:
        if any(g['scenario'] == scenario and g['method'] == 'Gen+GCAD+RaSR' for g in groups):
            text.append('  Gen_GCAD_RaSR/' + scenario + '/    report.txt、result.json、data/、models/、_internal/')
    text += ['', 'F1结果（%）  Gen+GCAD  Gen+GCAD+RaSR  提升（百分点）']
    text += ['{}  {:.6f}  {}  {}'.format(s, old, '{:.6f}'.format(new) if new is not None else '未纳入本组',
              '+{:.6f}'.format(gain) if gain is not None else '—') for s, old, new, gain in rows]
    output(SUITE / 'directory.txt', '\n'.join(text) + '\n')
    body = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>17组正式实验</title>',
            '<style>body{font:16px/1.7 system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#172438}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}a{color:#1763b1}details{margin:24px 0}</style>',
            '<h1>17组正式实验</h1><p>9组 Gen+GCAD，8组 Gen+GCAD+RaSR。下表展示各场景的正式F1结果。</p>',
            '<table><tr><th>场景</th><th>Gen+GCAD</th><th>Gen+GCAD+RaSR</th><th>F1提升</th></tr>']
    for s, old, new, gain in rows:
        old_link = '<a href="Gen_GCAD/{}/report.txt">{:.6f}%</a>'.format(s, old)
        new_link = '<a href="Gen_GCAD_RaSR/{}/report.txt">{:.6f}%</a>'.format(s, new) if new is not None else '未纳入本组'
        body.append('<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>'.format(s, old_link, new_link,
            '+{:.6f}个百分点'.format(gain) if gain is not None else '—'))
    body += ['</table><p>ST：冬季→春季；DT：白天→夜间；MT：单人→多人。</p>',
             '<p><a href="directory.txt">展开目录</a> · <a href="results.json">完整指标</a> · <a href="../other_experiments/index.txt">其他实验</a></p>',
             '<details><summary>数据与代码位置</summary><p>各组的 data 保存生成数据，models 保存模型；datasets 保存共用数据。项目代码保留在上一级 SmartGen、rasr_research 和 tools 中，不复制到结果目录。完整运行记录另存 _internal。</p></details></html>']
    output(SUITE / 'index.html', '\n'.join(body))
    readme = ['# SmartGen GCAD 与 RaSR 实验项目', '',
              '本项目使用 SmartGen 生成跨环境行为数据，结合 GCAD 关系建模与 RaSR 多关系数据增强。', '',
              '当前正式结果共 **17 组：9 组 Gen+GCAD，8 组 Gen+GCAD+RaSR**。加入 RaSR 的这 8 组 F1 均高于对应的 Gen+GCAD 记录。', '',
              '## 正式结果', '',
              '| 场景 | Gen+GCAD F1 | Gen+GCAD+RaSR F1 | 提升（百分点） |',
              '|---|---:|---:|---:|']
    for s, old, new, gain in rows:
        old_link = '[{:.6f}%](formal_experiments/Gen_GCAD/{}/report.txt)'.format(old, s)
        new_link = '[{:.6f}%](formal_experiments/Gen_GCAD_RaSR/{}/report.txt)'.format(new, s) if new is not None else '—'
        readme.append('| {} | {} | {} | {} |'.format(s, old_link, new_link, '+{:.6f}'.format(gain) if gain is not None else '—'))
    readme += ['', 'ST：冬季→春季；DT：白天→夜间；MT：单人→多人。', '',
               '## 查看文件', '',
               '- [目录索引](formal_experiments/directory.txt)',
               '- [完整指标](formal_experiments/results.json)',
               '- 本地可打开 `formal_experiments/index.html`，点击各组查看报告。',
               '- 各组的 `report.txt`、`result.json`、`config.json` 分别保存报告、指标与运行配置，详细运行档案另存 `_internal`。',
               '- 未纳入上述 17 组的运行材料单独放在 `other_experiments`。', '',
               '```text', 'formal_experiments/', '├── index.html / directory.txt / results.json',
               '├── Gen_GCAD/           # 9组：各组含报告、数据、模型和内部记录',
               '├── Gen_GCAD_RaSR/      # 8组：各组含报告、数据、模型和内部记录',
               '├── datasets/           # 共用源数据、测试数据、增强数据和语义向量',
               '└── _internal/          # 原始记录、文件清单和校验结果',
               'SmartGen/               # 原项目代码，与结果目录分开',
               'rasr_research/          # 实验运行脚本',
               'other_experiments/      # 其他实验，与正式组分开', '```', '',
               '## 数据与模型', '',
               '本地及待上传版均保留17组正式实验，两个互补ZIP包含9组Gen+GCAD和8组Gen+GCAD+RaSR所需数据、模型与代码；不在结果目录复制代码。上传继续暂停。', '',
               '## 使用', '',
               '项目沿用现有 Python 与 PyTorch 环境。主流程为：真实源数据 → TSS → RaSR C/T/S 插入与替换增强 → SSC → Codex 生成 → TOF → 异常检测；Gen+GCAD 组不使用 RaSR 增强。', '',
               '仅检查归档完整性，不运行实验：', '',
               '```bash', 'python tools/organize_formal.py --action verify', '```', '',
               '当前暂停实验，不自动启动生成、训练或追加重复。', '']
    if not (ROOT / 'docs/MIGRATION.md').exists():
        output(ROOT / 'README.md', '\n'.join(readme))
    output(SUITE / 'usage.txt', '使用说明\n\n先看directory.txt或index.html。\nresults.json保存17组完整指标。\n各组data为生成数据，models为模型，_internal为完整运行记录。\ndatasets保存共用源数据、固定测试数据、关系增强数据及语义向量。\n项目代码保留在项目根目录的SmartGen、rasr_research和tools，不复制到本结果目录。\n\n在项目根目录运行 python tools/organize_formal.py --action verify 可仅校验文件，不启动实验。\n历史代码版本使用各组_internal/code.json的git_commit定位。\n')


def build():
    normalize_names()
    registry = read(RECORDS / 'registry.json'); assert len(registry['formal_groups']) == 8
    collect = Collector()
    groups, archives = add_baselines(collect, registry)
    groups.extend(add_rasr(collect, registry))
    add_common(collect, archives)
    others = collect_other(collect, registry)
    write_index(groups)
    # Include generated result summaries, never duplicate project source code.
    for path in sorted(SUITE.rglob('*')):
        if path.is_file() and path.name not in CONTROL_FILES:
            name = path.relative_to(SUITE).as_posix()
            collect.files.setdefault(name, dict(path=name, bytes=path.stat().st_size, sha256=sha(path), original=None))
    output(SUITE / '_internal/manifest.json', dict(version=1, groups=17,
        files=sorted(collect.files.values(), key=lambda r: r['path']), other_directories=len(others),
        experiments_started=0, original_paths_preserved=True))
    print('COLLECTED ' + json.dumps(dict(groups=len(groups), files=len(collect.files), other_directories=len(others))), flush=True)


def verify():
    manifest_path = SUITE / '_internal/manifest.json'
    if not manifest_path.exists():
        manifest_path = SUITE / '_internal/release-manifest.json'
    manifest = read(manifest_path); result = read(SUITE / 'results.json')
    assert not (SUITE / 'code').exists(), 'Results must not contain duplicate project code'
    assert not list(SUITE.rglob('*.py')), 'Results must not contain project source files'
    count = len(result['groups']); assert count in (8, 17)
    assert sum(r['method'] == 'Gen+GCAD' for r in result['groups']) == (9 if count == 17 else 0)
    assert sum(r['method'] == 'Gen+GCAD+RaSR' for r in result['groups']) == 8
    for record in manifest['files']:
        path = SUITE / record['path']
        assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], path
        if path.suffix in ('.py', '.json', '.txt', '.yml', '.md', '.html'):
            assert not re.search(rb'(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|sk-(?:proj-)?[A-Za-z0-9_-]{30,})', path.read_bytes()), 'Possible credential: ' + str(path)
    for record in manifest.get('project_files', []):
        path = ROOT / record['path']
        assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], path
    for group in result['groups']:
        metrics(group['metrics'])
        folder = SUITE / ('Gen_GCAD' if group['method'] == 'Gen+GCAD' else 'Gen_GCAD_RaSR') / group['scenario']
        assert list((folder / 'models').rglob('*.pth'))
        assert list((folder / 'data').rglob('*.pkl'))
        assert read(folder / 'result.json')['metrics'] == group['metrics']
    verification = dict(verified=True, groups=count, files=len(manifest['files']),
                        bytes=sum(r['bytes'] for r in manifest['files']), new_experiments=0)
    output(SUITE / '_internal/verification.json', verification)
    print('VERIFIED ' + json.dumps(verification), flush=True)


def normalize_names():
    # The human changed the requested naming while collection was in flight.
    # Rename generated reading files only; raw results/configuration stay intact.
    roots = [SUITE, OTHER] + list((SUITE / 'Gen_GCAD').glob('*')) + list((SUITE / 'Gen_GCAD_RaSR').glob('*'))
    for directory in roots:
        for path in directory.glob('hy_*'):
            if path.is_file():
                destination = path.with_name(path.name[3:])
                assert not destination.exists(), destination
                path.rename(destination)


def refresh():
    """Refresh only the reading edition and its generated inventory."""
    existing = read(SUITE / '_internal/manifest.json')
    assert not (SUITE / 'code').exists(), 'Remove the explicitly retired copy before refreshing'
    mixed = SUITE / '_internal/legacy_records'
    if mixed.exists():
        local_archive = OTHER / '_internal/legacy_records'
        assert not local_archive.exists(), local_archive
        local_archive.parent.mkdir(parents=True, exist_ok=True)
        mixed.rename(local_archive)
    normalize_names()
    write_index(read(SUITE / 'results.json')['groups'])
    registry = read(RECORDS / 'registry.json')
    output(SUITE / '_internal/selected_registry.json', dict(formal_groups=registry['formal_groups']))
    archived = {}
    for path in (SUITE / 'Gen_GCAD').glob('*/_internal/archive/manifest.json'):
        record = read(path); config = record['config']
        task = next(k for k, v in TASKS.items() if v == (config['original_environment'], config['target_environment']))
        archived[config['dataset'].upper() + '-' + task] = config
        commit = record.get('provenance', {}).get('generation_manifest', {}).get('git_commit')
        if commit:
            output(path.parents[1] / 'code.json', dict(git_commit=commit,
                project_path='SmartGen', code_copied_into_results=False))
    for group in read(SUITE / 'results.json')['groups']:
        scenario = group['scenario']; source = archived[scenario]
        family = 'Gen_GCAD' if group['method'] == 'Gen+GCAD' else 'Gen_GCAD_RaSR'
        plain = dict(dataset=source['dataset'], source_environment=source['original_environment'],
                     target_environment=source['target_environment'], method=group['method'],
                     compression_threshold=source['threshold'], generator_model=source['model'],
                     detector=dict(epochs=15, learning_rate=.001, weight_decay=0., batch_size=32,
                                   score='mean', percentile=source['validation_percentile'], seed=2024),
                     data_directory='data', model_directory='models')
        plain['detector']['input_feature'] = {'ST': 'action', 'DT': 'hour', 'MT': 'device'}[scenario[-2:]]
        if family == 'Gen_GCAD_RaSR':
            entry = next(g for g in registry['formal_groups'] if g['scenario'] == scenario)
            if isinstance(entry.get('protocol'), dict):
                plain['detector'].update(entry['protocol'])
            if 'parameters' in entry:
                plain['detector'].update(entry['parameters'])
            plain['augmentation'] = dict(relations=['C', 'T', 'S'], window=2, temporal_decay=.8,
                                          semantic_attempts=2, statistical_attempts=2)
            if scenario == 'US-MT':
                original = read(SUITE / family / scenario / '_internal/selected-run/protocol.json')
                plain['detector'].update(threshold=original['arms']['B3']['nominal_threshold'],
                    rtol=original['rtol'], atol=original['atol'], calibration_percentile=original['percentile'])
        output(SUITE / family / scenario / 'config.json', plain)
        output(SUITE / family / scenario / '_internal/execution.json', dict(
            scenario=scenario, method=group['method'], metrics=group['metrics'], config=plain,
            data_and_model_inventory='files.json', original_record_preserved_locally=True))
    originals = {r['path']: r.get('original') for r in existing['files']}
    records = []
    for path in sorted(SUITE.rglob('*')):
        if path.is_file() and path.name not in CONTROL_FILES:
            name = path.relative_to(SUITE).as_posix()
            records.append(dict(path=name, bytes=path.stat().st_size, sha256=sha(path), original=originals.get(name)))
    existing['files'] = records
    output(SUITE / '_internal/manifest.json', existing)
    print('READING EDITION REFRESHED', flush=True)


def make_public_view():
    """Publish all seventeen already selected formal groups."""
    selected = read(SUITE / 'results.json')['groups']
    assert len(selected) == 17
    result = dict(group_count=17, Gen_GCAD_group_count=9, Gen_GCAD_RaSR_group_count=8, groups=selected)
    output(PUBLIC / 'results.json', result)
    directory = ['17组正式实验迁移目录', '', '9组 Gen+GCAD + 8组 Gen+GCAD+RaSR，均含完整数据、模型、报告和配置。', '',
                 'formal_experiments/', '  results.json', '  index.html']
    web = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Gen GCAD RaSR 实验结果</title>',
           '<style>body{font:16px/1.7 system-ui;max-width:1050px;margin:40px auto;padding:24px}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}</style>',
           '<h1>17组正式实验结果</h1><p>9组 Gen+GCAD + 8组 Gen+GCAD+RaSR</p><table><tr><th>方法与场景</th><th>F1</th><th>提升（百分点）</th><th>文件</th></tr>']
    for group in selected:
        scenario = group['scenario']; f1 = 100 * group['metrics']['f1_score']; ref = 100 * group.get('Gen_GCAD_F1',group['metrics']['f1_score']); gain = group.get('F1提升_百分点',0)
        family = 'Gen_GCAD' if group['method']=='Gen+GCAD' else 'Gen_GCAD_RaSR'
        directory.append('  ' + family + '/' + scenario + '/  report.txt  result.json  config.json  files.json  data/  models/  _internal/')
        web.append('<tr><td>{} {}</td><td>{:.6f}%</td><td>{}</td><td><a href="{}/{}/report.txt">报告</a> · <a href="{}/{}/config.json">配置</a></td></tr>'.format(group['method'],scenario,f1,'+{:.6f}'.format(gain) if family=='Gen_GCAD_RaSR' else '—',family,scenario,family,scenario))
    directory += ['  datasets/  共用源数据、固定测试数据及关系增强数据', '  _internal/  完整执行记录与校验清单',
                  '../SmartGen/  原项目代码，与结果目录分开', '../rasr_research/  实验运行脚本', '']
    # The portable quickstart is maintained in the canonical README, not regenerated.
    output(PUBLIC / 'README.md', (ROOT / 'README.md').read_text(encoding='utf-8'))
    output(PUBLIC / 'directory.txt', '\n'.join(directory))
    output(PUBLIC / 'index.html', '\n'.join(web + ['</table></html>']))
    output(PUBLIC / 'usage.txt', '查看 index.html 或 results.json。\n统一入口 python smartgen.py --help；迁移步骤 docs/MIGRATION.md；命令说明 docs/COMMANDS.md。\npython smartgen.py verify --full 仅校验，不运行实验。\n')
    output(PUBLIC / 'upload-plan.json', dict(status='held_until_human_confirms_lab_wifi', groups=17,
        branch='codex/smartgen-gcad-rasr', main_changed=False, new_experiments=0,
        included=['9 Gen+GCAD groups', '8 Gen+GCAD+RaSR groups', 'required code/data/models/configs'],
        excluded=['unselected ablations', 'other experiments'], automatic_upload=False))
    return result


def bundle():
    verify()
    manifest = read(SUITE / '_internal/manifest.json')
    public = make_public_view()
    overrides = {'results.json': PUBLIC / 'results.json', 'directory.txt': PUBLIC / 'directory.txt',
                 'index.html': PUBLIC / 'index.html', 'usage.txt': PUBLIC / 'usage.txt'}
    released = []
    for record in manifest['files']:
        if not upload_allowed(record['path']):
            continue
        actual = overrides.get(record['path'], SUITE / record['path'])
        released.append(dict(record, sha256=sha(actual), bytes=actual.stat().st_size))
    code = [dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in project_files()]
    output(SUITE / '_internal/release-manifest.json', dict(groups=17, files=released, project_files=code,
        layout='project_code_at_root_results_in_formal_experiments',
        Gen_GCAD_groups_included=True, Gen_GCAD_group_count=9, Gen_GCAD_RaSR_group_count=8, other_experiments_included=False))
    destination = ROOT / 'rasr_research/backups' / ARCHIVE_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    assets = []
    union = set()
    for supplement, filename in ((False, ARCHIVE_NAME),(True,SUPPLEMENT_NAME)):
        target = destination.with_name(filename)
        building = target.with_name('.' + filename + '.building')
        assert not building.exists(), 'Inspect an interrupted build before retrying'
        with zipfile.ZipFile(building,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as archive:
            for record in released:
                name = record['path']
                if name.startswith('Gen_GCAD/') != supplement:
                    continue
                archive.write(overrides.get(name,SUITE/name),'formal_experiments/'+name)
            if not supplement:
                for record in code:
                    archive.write(ROOT/record['path'],record['path'])
                archive.write(SUITE/'_internal/release-manifest.json','formal_experiments/_internal/release-manifest.json')
        with zipfile.ZipFile(building) as archive:
            assert archive.testzip() is None
            names=archive.namelist()
            assert len(names)==len(set(names)) and not union.intersection(names)
            assert not any('other_experiments/' in p or '/legacy_records/' in p or p.startswith('legacy_code/') for p in names)
            assert not any(p.startswith('formal_experiments/code/') or (p.startswith('formal_experiments/') and p.endswith('.py')) for p in names)
            union.update(names)
        assert building.stat().st_size < 2_000_000_000
        building.replace(target)
        assets.append(dict(archive=filename,bytes=target.stat().st_size,sha256=sha(target),
                           role='Gen_GCAD_9_results' if supplement else 'project_RaSR_8_shared_assets'))
    assert all(r['path'] in union for r in code)
    for family,expected in (('Gen_GCAD',9),('Gen_GCAD_RaSR',8)):
        assert len({Path(p).parts[2] for p in union if p.startswith('formal_experiments/'+family+'/')})==expected
    set_digest=hashlib.sha256(json.dumps(assets,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    receipt = dict(archive=ARCHIVE_NAME, archives=assets, bytes=sum(a['bytes'] for a in assets),
        uncompressed_bytes=sum(r['bytes'] for r in released)+sum(r['bytes'] for r in code)+(SUITE/'_internal/release-manifest.json').stat().st_size,
        bundle_set_sha256=set_digest, groups=17, Gen_GCAD_group_count=9, Gen_GCAD_RaSR_group_count=8,
        zip_crc_verified=True, project_code_files=len(code),layout='project_code_at_root_results_in_formal_experiments',
        Gen_GCAD_groups_included=True,other_experiments_included=False,files=len(union))
    output(SUITE / '_internal/bundle-receipt.json', receipt)
    plan = read(ROOT / 'configs/publication.json')
    output(PUBLIC / 'release.json', dict(receipt, release_tag=plan['release_tag'], branch=plan['branch'],
        download_base='https://github.com/' + plan['repository'] + '/releases/download/' + plan['release_tag'] + '/',
        availability='pending_explicit_upload'))
    output(SUITE / '_internal/upload-plan.json', dict(status='held_until_human_confirms_lab_wifi',
        automatic_upload=False, branch='codex/smartgen-gcad-rasr', main_changed=False,
        local_group_count=17, upload_group_count=17, archives=assets,
        archive_bytes=receipt['bytes'], bundle_set_sha256=set_digest,
        layout=receipt['layout'], project_code_source='original project paths, no result-directory copy',
        Gen_GCAD_groups_included=True, other_experiments_included=False,
        new_experiments=0, new_generation_calls=0, github_updated_this_round=False))
    print('BUNDLE ' + json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=('build', 'resume', 'refresh', 'verify', 'bundle'), required=True)
    args = parser.parse_args()
    globals()[args.action]()


if __name__ == '__main__':
    main()
