"""Publish and replay the explicitly selected US-DT complete-model update.

The old complete-model record and the original 18-group data packages are immutable.
No generation, fitting, threshold selection, broad Git staging, or force push.
"""
import argparse
import base64
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.error
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'tools'))
from tools import portable_project as p
from tools import gen_rasr_release as family

SOURCE = ROOT/'runs/us-dt-full-coverage-20261207'
GROUP = ROOT/'formal_experiments/Gen_GCAD_RaSR/US-DT'
VARIANT = GROUP/'variants/coverage-20261207'
TAG = 'smartgen-us-dt-coverage-20261209'
ARCHIVE = ROOT/'rasr_research/backups/smartgen-us-dt-coverage-20261209.zip'
STATE = ROOT/'runs/continuation-20261207'


def selected_reference():
    """Return the user-selected measured reference, not a test-tuned substitute."""
    selection = p.read(VARIANT/'selection.json')
    assert selection['human_selected'] and selection['source_run'] == SOURCE.relative_to(ROOT).as_posix()
    assert p.read(VARIANT/'result.json')['metrics'] == p.read(VARIANT/'_internal/result.json')['metrics']
    return p.read(VARIANT/'result.json')['metrics']['f1_score']


def prepare():
    seal = p.read(SOURCE/'seal.json')
    assert seal['original_formal_files_changed'] is False
    for item in p.read(SOURCE/'files.json')['files']:
        assert p.digest(SOURCE/item['path']) == item['sha256']
    if (VARIANT/'files.json').exists():
        verify(); return
    VARIANT.mkdir(parents=True, exist_ok=True)
    original = p.read(SOURCE/'result.json')
    result = {key: original[key] for key in ['scenario','method','variant','count','threshold','metrics',
        'checkpoint_sha256','own_existing_TOF_rows','new_generation_calls','training_runs','target_confirmations']}
    result.update(status='正式实验组', id='US-DT-Gen_GCAD_RaSR-coverage-20261207',
                  source_run=SOURCE.relative_to(ROOT).as_posix(),
                  original_formal_result_preserved=True)
    p.write(VARIANT/'result.json', result)
    selection = dict(scenario='US-DT', method='Gen+GCAD+RaSR', human_selected=True,
        authority='Human 2026-12-09: save and upload complete model 99.656652% and Gen+RaSR 97.019499%; retain old 92.300557%, then continue FR-DT',
        source_run=SOURCE.relative_to(ROOT).as_posix(), old_formal_result_preserved=True)
    p.write(VARIANT/'selection.json', selection)
    # Small provenance records remain readable in Git; models/data use the ZIP.
    (VARIANT/'_internal').mkdir(exist_ok=True)
    for name in ['recipe.json', 'calibration.json', 'declaration.json', 'confirmation-lock.json',
                 'replay.json', 'tests.xml', 'verification.json', 'seal.json', 'files.json',
                 'run_control.py', 'seal_control.py', 'formal-before.json', 'train.log', 'result.json']:
        shutil.copy2(SOURCE/name, VARIANT/'_internal'/name)
    report = (SOURCE/'report.txt').read_text(encoding='utf-8').replace(
        '此次新结果先作为独立修复记录保存；尚未替换正式汇总，尚未上传GitHub。',
        '本组已由用户确认为正式实验组，旧92.300557%组原样保留。正式更新索引：formal_experiments/selected_updates.json；发布信息：本目录release.json。')
    (VARIANT/'report.txt').write_text(report, encoding='utf-8')
    spec = copy.deepcopy(p.read(SOURCE/'recipe.json'))
    spec['detector']['threshold'] = result['threshold']
    plan = {}
    for origin, target in [('detector.pth', 'models/detector.pth'), ('train.pkl', 'data/train.pkl'),
                           ('validation.pkl', 'data/validation.pkl'), ('continuous_scores.npz', 'data/predictions.npz'),
                           ('validation_scores.npz', 'data/validation_scores.npz')]:
        path = SOURCE/origin; dest = VARIANT/target
        plan[dest.relative_to(ROOT).as_posix()] = family.ref(path)
    for key, target in [('detector', 'models/detector.pth'), ('cached_scores', 'data/predictions.npz'),
                        ('saved_training', 'data/train.pkl'), ('saved_validation', 'data/validation.pkl')]:
        name = (VARIANT/target).relative_to(ROOT).as_posix()
        spec['assets'][key] = dict(path=name, sha256=plan[name]['sha256'])
    p.write(VARIANT/'portable.json', spec)
    p.write(VARIANT/'bundle-manifest.json', dict(files=[
        dict(path=name, bytes=item['bytes'], sha256=item['sha256'], original_source=item['path'])
        for name, item in sorted(plan.items())]))
    if ARCHIVE.exists():
        raise ValueError('Archive exists without registered metadata; inspect rather than replace')
    with zipfile.ZipFile(ARCHIVE, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
        for name, item in plan.items(): bundle.write(ROOT/item['path'], name)
    item = dict(archive=ARCHIVE.name, bytes=ARCHIVE.stat().st_size, sha256=p.digest(ARCHIVE),
        url='https://github.com/heyanggg/genGcad/releases/download/'+TAG+'/'+ARCHIVE.name)
    p.write(VARIANT/'release.json', dict(schema_version=1, branch=family.BRANCH, archives=[item],
        release_tag=TAG, requires_base_release='release.json at repository root'))
    p.write(GROUP/'variants/index.json', dict(scenario='US-DT',
        selected_variant=VARIANT.relative_to(ROOT).as_posix(),
        original_result=(GROUP/'result.json').relative_to(ROOT).as_posix(),
        original_result_preserved=True, variants=[dict(path=VARIANT.relative_to(ROOT).as_posix(), metrics=result['metrics'])]))
    update = dict(schema_version=1, original18_records_preserved=True,
        description='Explicitly selected formal updates; use these where a scenario has an updated record',
        updates=[dict(scenario='US-DT', method='Gen+GCAD+RaSR',
            selected_result=(VARIANT/'result.json').relative_to(ROOT).as_posix(), metrics=result['metrics'],
            original_result=(GROUP/'result.json').relative_to(ROOT).as_posix(),
            release=(VARIANT/'release.json').relative_to(ROOT).as_posix())])
    updates = ROOT/'formal_experiments/selected_updates.json'
    if updates.exists():
        old = p.read(updates)
        others = [row for row in old['updates'] if (row['scenario'], row['method']) != ('US-DT', 'Gen+GCAD+RaSR')]
        update['updates'] = others + update['updates']
    p.write(updates, update)
    root_release = p.read(ROOT/'release.json')
    root_release['additional_formal_records'] = 'formal_experiments/selected_updates.json'
    p.write(ROOT/'release.json', root_release)
    paths = [x for x in sorted(VARIANT.rglob('*')) if x.is_file() and x.suffix in ('.json', '.txt', '.xml', '.py', '.log')]
    p.write(VARIANT/'files.json', dict(files=[family.ref(x) for x in paths]))
    print('PREPARED US-DT complete update '+str(item['bytes']), flush=True)


def verify():
    for item in p.read(VARIANT/'files.json')['files']:
        path = p.inside(ROOT, item['path'])
        assert path.stat().st_size == item['bytes'] and p.digest(path) == item['sha256']
    for item in p.read(VARIANT/'bundle-manifest.json')['files']:
        path = p.inside(ROOT, item['path'])
        assert path.is_file() and path.stat().st_size == item['bytes'] and p.digest(path) == item['sha256']
    for item in p.read(VARIANT/'_internal/formal-before.json')['files']:
        assert p.digest(p.inside(ROOT, item['path'])) == item['sha256']
    for item in p.read(VARIANT/'release.json')['archives']:
        path = ROOT/'rasr_research/backups'/item['archive']
        assert path.stat().st_size == item['bytes'] and p.digest(path) == item['sha256']
        with zipfile.ZipFile(path) as bundle:
            expected = {row['path']: row for row in p.read(VARIANT/'bundle-manifest.json')['files']}
            assert set(bundle.namelist()) == set(expected)
            for name in bundle.namelist():
                assert hashlib.sha256(bundle.read(name)).hexdigest() == expected[name]['sha256']
    assert selected_reference() == p.read(VARIANT/'_internal/seal.json')['metrics']['f1_score']
    print('VERIFIED US-DT complete update', flush=True)


def replay(output, device):
    import numpy as np
    import torch
    from baseline1 import setup_seed
    from rasr_research.evaluation.tune_detector import model_for, vocabulary_size
    spec = p.read(VARIANT/'portable.json'); target = p.inside(ROOT, output)
    assert ROOT/'runs' in target.parents and not target.exists()
    setup_seed(spec['seed']); dev = torch.device(device)
    model = model_for(vocabulary_size('us'), dev)
    model.load_state_dict(torch.load(p.asset(spec, 'detector', True), map_location=dev))
    rows, labels = p.test_rows(spec); values = p.scores(model, rows, spec, dev)
    predictions = p.decide(values, spec)
    with np.load(p.asset(spec, 'cached_scores', True)) as cached:
        assert np.array_equal(labels, cached['labels'])
        assert np.array_equal(predictions, cached['predictions'])
        assert np.allclose(values, cached['scores'], rtol=2e-4, atol=2e-6)
    metrics = p.metrics(labels, values, predictions)
    assert metrics == p.read(VARIANT/'result.json')['metrics']
    p.write(target, dict(verified=True, method='Gen+GCAD+RaSR', scenario='US-DT', metrics=metrics,
        generation_calls=0, training_runs=0, cached_predictions_equal=True))
    print(json.dumps(metrics), flush=True)


def publish():
    from publish_formal_suite import GitHub, BASE
    verify()
    proof = p.read(STATE/'US-DT-complete-portable-replay.json')
    assert proof['verified'] and proof['metrics'] == p.read(VARIANT/'result.json')['metrics']
    client = GitHub(); expected = p.read(STATE/'publication-progress.json')['head']
    head = client.api('GET', BASE+'/git/ref/heads/'+family.BRANCH)['object']['sha']
    assert head == expected, 'Remote changed; inspect rather than overwrite'
    try: release = client.api('GET', BASE+'/releases/tags/'+TAG)
    except urllib.error.HTTPError as error:
        if error.code != 404: raise
        release = client.api('POST', BASE+'/releases', dict(tag_name=TAG, target_commitish=head,
            name='US-DT 完整模型正式更新 99.656652%', draft=False, prerelease=False,
            body='复用原68条生成数据，所选完整模型与正常覆盖划分；旧92.300557%组保留。不含其他尝试。'))
    metadata = p.read(VARIANT/'release.json'); item = metadata['archives'][0]
    uploaded = client.upload_asset(release, item, ARCHIVE)
    assert uploaded['digest'] == 'sha256:'+item['sha256']
    assert uploaded['browser_download_url'] == item['url']
    files = [p.inside(ROOT, x['path']) for x in p.read(VARIANT/'files.json')['files']]
    files += [VARIANT/'files.json', GROUP/'variants/index.json', ROOT/'formal_experiments/selected_updates.json',
              Path(__file__).resolve(), ROOT/'tests/test_us_dt_formal.py', ROOT/'docs/US_DT_UPDATE.txt']
    contents = {x.relative_to(ROOT).as_posix(): family.exact_text(x) for x in files}
    remote = client.api('GET', BASE+'/contents/README.md?ref='+head)
    readme = base64.b64decode(remote['content']).decode('utf-8')
    marker = '<!-- US_DT_COMPLETE_UPDATE -->'
    if marker not in readme:
        section = (marker+'\n## US-DT 完整模型正式更新\n\n'
            '当前所选完整模型 F1 为 **99.656652%**，旧92.300557%记录保留。'
            '先读[正式更新索引](formal_experiments/selected_updates.json)与[恢复说明](docs/US_DT_UPDATE.txt)。\n\n')
        boundary = '<!-- GEN_RASR_FORMAL -->'
        readme = readme.replace(boundary, section+boundary) if boundary in readme else readme+'\n\n'+section
    contents['README.md'] = readme
    manifest, root_metadata = family.publication_metadata(readme,
        p.read(ROOT/'formal_experiments/_internal/release-manifest.json'), p.read(ROOT/'release.json'))
    contents['formal_experiments/_internal/release-manifest.json'] = manifest
    contents['release.json'] = root_metadata
    base_tree = client.api('GET', BASE+'/git/commits/'+head)['tree']['sha']
    tree = client.api('POST', BASE+'/git/trees', dict(base_tree=base_tree,
        tree=[dict(path=name, mode='100644', type='blob', content=value) for name,value in contents.items()]))
    commit = client.api('POST', BASE+'/git/commits', dict(tree=tree['sha'], parents=[head],
        message='Save selected US-DT complete-model update; retain original formal record'))
    assert client.api('GET', BASE+'/git/ref/heads/'+family.BRANCH)['object']['sha'] == head
    client.api('PATCH', BASE+'/git/refs/heads/'+family.BRANCH, dict(sha=commit['sha'], force=False))
    assert client.api('GET', BASE+'/git/ref/heads/'+family.BRANCH)['object']['sha'] == commit['sha']
    p.write(STATE/'publication-progress.json', dict(head=commit['sha'], parent=head, branch=family.BRANCH))
    tree = client.api('GET', BASE+'/git/trees/'+commit['sha']+'?recursive=1')
    assert not tree['truncated']
    blobs = {r['path']: r['sha'] for r in tree['tree'] if r['type']=='blob'}
    for name,value in contents.items():
        raw=value.encode('utf-8')
        assert blobs[name] == hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    original = client.api('GET', BASE+'/contents/formal_experiments/Gen_GCAD_RaSR/US-DT/result.json?ref='+commit['sha'])
    assert json.loads(base64.b64decode(original['content'])) == p.read(GROUP/'result.json')
    p.write(STATE/'US-DT-complete-publication.json', dict(github_uploaded=True, verified=True,
        commit=commit['sha'], branch=family.BRANCH, release=release['html_url'],
        original_record_preserved=True, archives=metadata['archives'], git_blob_bytes_verified=len(contents)))
    print('PUBLISHED US-DT complete update '+commit['sha'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'verify', 'restore', 'replay', 'publish'])
    parser.add_argument('--allow-upload', action='store_true')
    parser.add_argument('--directory', default='..'); parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--output'); parser.add_argument('--device', default='cuda', choices=['cpu','cuda'])
    args = parser.parse_args()
    if args.action == 'publish':
        if not args.allow_upload: parser.error('Explicit upload authorization required')
        publish()
    elif args.action == 'restore':
        from tools.restore_incremental import restore
        restore(p.read(VARIANT/'release.json'), args.directory, ROOT, check_only=args.check_only)
    elif args.action == 'replay': replay(args.output, args.device)
    else: globals()[args.action]()
