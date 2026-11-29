"""Archive and publish the explicitly selected original FR-MT B3 increment.

No ML imports, generation, training, inference, or upload of later trials.
The two already published 17-group archives are immutable prerequisites.
"""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import sys
import time
import zipfile

from organize_formal import ROOT, SUITE, Collector, read, output, sha, metrics

TAG = 'smartgen-formal-18-fr-mt-20261129'
ARCHIVE = 'smartgen-formal-18-fr-mt-20261129.zip'
STATE = ROOT / 'migration_check/fr-mt-publication'
GROUP = SUITE / 'Gen_GCAD_RaSR/FR-MT'


def entry(path):
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=sha(path))


def prepare():
    STATE.mkdir(parents=True, exist_ok=True)
    before = read(SUITE / '_internal/bundle-receipt.json')
    core = ROOT / 'rasr_research/backups' / before['archives'][0]['archive']
    with zipfile.ZipFile(core) as bundle:
        base_bytes = bundle.read('formal_experiments/_internal/release-manifest.json')
        original_manifest = json.loads(base_bytes)
    assert original_manifest['groups'] == 17
    base_hashes = {'formal_experiments/' + r['path']: r['sha256'] for r in original_manifest['files']}
    base_hashes.update({r['path']: r['sha256'] for r in original_manifest['project_files']})
    base_hashes['formal_experiments/_internal/release-manifest.json'] = hashlib.sha256(base_bytes).hexdigest()
    prior = ROOT / 'rasr_research/runs/formal-fr-mt-20261126'
    run = prior / 'fr/seed-2024/B3'
    selected = read(run / 'result.json')
    values = metrics(selected['detection']['metrics'])
    assert abs(values['f1_score'] - 0.9836065573770492) < 1e-15
    assert (values['TP'], values['TN'], values['FP'], values['FN']) == (90, 87, 3, 0)
    authorization = read(ROOT / 'runs/fr-mt-final-20261129/upload-policy.json')['explicit_exception']
    assert authorization['allow_this_result_below_reference'] and authorization['experiments_stopped']
    collect = Collector()
    for path in sorted(run.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts:
            continue
        relative = path.relative_to(run)
        if relative.parts[0] == 'detector':
            prefix = 'models/detector' if path.suffix == '.pth' else 'data/detector' if path.suffix == '.pkl' else '_internal/detector'
            target = GROUP / prefix / path.relative_to(run / 'detector')
        else:
            prefix = 'models/generation' if path.suffix == '.pth' else 'data/generation' if path.suffix == '.pkl' else '_internal/generation'
            target = GROUP / prefix / relative
        collect.add(path, target)
    for filename in ('protocol.json', 'generation-lock.json', 'detector-lock.json', 'prompt-proof.json', 'completion.json'):
        collect.add(prior / filename, GROUP / '_internal/generation-root' / filename)
    collect.tree(prior / 'fr/selection/B3', GROUP / '_internal/SSC')
    base_group = SUITE / 'Gen_GCAD/FR-MT'
    collect.add(base_group / 'models/artifacts/ssc/model.pth', GROUP / 'models/ssc/model.pth')
    for name in ('gss', 'gcad'):
        collect.tree(base_group / '_internal/archive/artifacts' / name, GROUP / '_internal' / name)
    prepared = ROOT / 'rasr_research/runs/b3-source-20261126/fr-single/prepared'
    manifest = read(prepared / 'manifest.json')
    for filename, digest in manifest['output_sha256'].items():
        assert sha(prepared / filename) == digest
    for filename in ('I.pkl', 'B3_J.pkl', 'relations.npz', 'split.json', 'manifest.json'):
        collect.add(prepared / filename, SUITE / 'datasets/augmentation/FR-MT' / filename)
    config = read(base_group / 'config.json')
    config.update(method='Gen+GCAD+RaSR', augmentation=dict(relations=['C', 'T', 'S'], window=2,
        temporal_decay=.8, semantic_attempts=2, statistical_attempts=2))
    config['detector']['threshold'] = read(run / 'detector/calibration.json')['threshold']
    output(GROUP / 'config.json', config)
    result = dict(id='FR-MT-Gen_GCAD_RaSR', scenario='FR-MT', method='Gen+GCAD+RaSR',
        status='正式实验组', metrics=values, Gen_GCAD_F1=read(base_group / 'result.json')['metrics']['f1_score'])
    output(GROUP / 'result.json', result)
    output(GROUP / 'report.txt', 'FR-MT Gen+GCAD+RaSR 正式实验结果\n\n' +
        '\n'.join('{}：{:.6f}%'.format(k, 100 * values[v]) for k, v in
        [('F1','f1_score'),('Precision','precision'),('Recall','recall'),('FPR','FPR'),('FNR','FNR')]) +
        '\nAUROC：{:.10f}\nAUPRC：{:.10f}\nTP / TN / FP / FN：90 / 87 / 3 / 0\n\n'.format(values['auroc'], values['auprc']) +
        '真实生成调用9次；最终数据90条；Prompt示例176条，其中增强示例95条。\n' +
        '数据：data/\n模型：models/\n配置：config.json\n完整原始记录：_internal/\n')
    output(GROUP / '_internal/selection.json', dict(authorization=authorization,
        selected_original_run=str(run.relative_to(ROOT)), subsequent_trials_included=False,
        source_result_sha256=sha(run / 'result.json'), new_generation_calls=0, new_training_runs=0))
    recipe = read(ROOT / 'configs/gen_gcad.json')['scenarios']['FR-MT']
    templates, budgets = [], {str(d): 0 for d in range(7)}
    for call in sorted((GROUP / '_internal/generation/codex').glob('call-*')):
        audit = read(call / 'input_audit.json')
        day = int(audit['category'].split('_')[0]); cap = audit['example_upper_budget']; budgets[str(day)] += cap
        templates.append(dict(category=audit['category'], day=day, examples=cap,
            prompt=(call / 'prompt.txt').relative_to(ROOT).as_posix(), audit=(call / 'input_audit.json').relative_to(ROOT).as_posix()))
    assert len(templates) == 9
    paths = {k: ROOT / recipe['assets'][k]['path'] for k in ('source_raw','source_tss','normal','attack')}
    paths.update(originals=SUITE/'datasets/augmentation/FR-MT/I.pkl', variants=SUITE/'datasets/augmentation/FR-MT/B3_J.pkl',
        relations=SUITE/'datasets/augmentation/FR-MT/relations.npz', parent_split=SUITE/'datasets/augmentation/FR-MT/split.json',
        embeddings=SUITE/'datasets/semantic_embeddings/fr_embeddings.json', ssc=GROUP/'models/ssc/model.pth',
        detector=GROUP/'models/detector/detector.pth', cached_scores=GROUP/'_internal/detector/continuous_scores.npz')
    for key, pattern in [('tof_model','models/generation/runtime/check_model/*.pth'),
                         ('raw_generated','data/generation/runtime/filter_data/**/*_seq.pkl'),
                         ('tof_generated','data/generation/runtime/filter_data/**/*_seq_filter_true.pkl')]:
        matches = list(GROUP.glob(pattern)); assert len(matches) == 1, (key, matches); paths[key] = matches[0]
    det = dict(config['detector'], split='all', calibration_source='training', calibration_views=False, scoring_batch_size=1)
    portable = read(ROOT / 'configs/portable.json')
    portable['scenarios']['FR-MT'] = dict(dataset='fr', source='single', target='multiple', seed=2024,
        compression_threshold=.915, model='gpt-5.6-sol', reasoning_effort='none', detector=det,
        calls=9, day_example_budget=budgets, templates=templates,
        assets={k:dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for k,p in paths.items()}, metrics=result)
    output(ROOT / 'configs/portable.json', portable)
    inventory = [entry(p) for p in sorted(GROUP.rglob('*')) if p.is_file() and p.name != 'files.json']
    output(GROUP / 'files.json', dict(scenario='FR-MT', files=[dict(r,path=str(Path(r['path']).relative_to(GROUP.relative_to(ROOT)))) for r in inventory]))
    prior_results = read(ROOT / 'publication/formal_17/results.json')
    groups = [g for g in prior_results['groups'] if g['scenario'] != 'FR-MT' or g['method'] != 'Gen+GCAD+RaSR'] + [result]
    assert len(groups) == 18
    overview = dict(正式组数=18, Gen_GCAD组数=9, Gen_GCAD_RaSR组数=9, groups=groups)
    output(SUITE / 'results.json', overview)
    output(SUITE / 'registry.json', dict(schema_version=3, selected_group_count=18,
        Gen_GCAD_group_count=9, Gen_GCAD_RaSR_group_count=9, formal_groups=groups, overview='formal_experiments/results.json'))
    output(SUITE / 'directory.txt', '18组正式实验\n9组Gen+GCAD、9组Gen+GCAD+RaSR\n\n' +
        '\n'.join('{} {} F1={:.6f}%'.format(g['scenario'],g['method'],100*g['metrics']['f1_score']) for g in groups) + '\n')
    output(SUITE / 'usage.txt', '先看index.html或results.json。恢复18组使用tools/restore_incremental.py。\nFR-MT保存原始98.3607%结果。已有17组数据不变，后续尝试不发布。\n')
    output(SUITE / 'index.html', '<!doctype html><meta charset="utf-8"><title>18组正式实验结果</title><h1>正式实验结果</h1><table>' +
        ''.join('<tr><td>{}</td><td>{}</td><td>{:.6f}%</td></tr>'.format(html.escape(g['scenario']),html.escape(g['method']),100*g['metrics']['f1_score']) for g in groups) + '</table>')
    # Preserve the exact published base manifest, not a reserialized approximation.
    base_copy = SUITE / '_internal/base-17-release-manifest.json'
    if base_copy.exists():
        assert base_copy.read_bytes() == base_bytes
    else:
        base_copy.write_bytes(base_bytes)
    updated = {r['path']: dict(r) for r in original_manifest['files']}
    for path in list(GROUP.rglob('*')) + list((SUITE/'datasets/augmentation/FR-MT').rglob('*')):
        if path.is_file():
            record=entry(path); record['path']=path.relative_to(SUITE).as_posix(); updated[record['path']]=record
    for path in [SUITE/name for name in ('results.json','registry.json','directory.txt','usage.txt','index.html')] + [base_copy]:
        record=entry(path); record['path']=path.relative_to(SUITE).as_posix(); updated[record['path']]=record
    project = {r['path']:entry(ROOT/r['path']) for r in original_manifest['project_files']}
    for name in ('tools/restore_incremental.py','tools/add_fr_mt_release.py','docs/FR_MT_RELEASE.txt'):
        project[name] = entry(ROOT/name)
    released = dict(groups=18, files=sorted(updated.values(),key=lambda r:r['path']), project_files=sorted(project.values(),key=lambda r:r['path']),
        layout='project_code_at_root_results_in_formal_experiments',Gen_GCAD_groups_included=True)
    output(SUITE/'_internal/release-manifest.json',released)
    members = {('formal_experiments/'+r['path']):SUITE/r['path'] for r in released['files']
        if 'formal_experiments/'+r['path'] not in base_hashes or r['sha256'] != base_hashes['formal_experiments/'+r['path']]}
    members.update({r['path']:ROOT/r['path'] for r in released['project_files'] if r['sha256'] != base_hashes.get(r['path'])})
    members['formal_experiments/_internal/release-manifest.json']=SUITE/'_internal/release-manifest.json'
    overlays = [dict(path=name,base_sha256=base_hashes[name],new_sha256=sha(path)) for name,path in members.items() if name in base_hashes]
    archive = ROOT/'rasr_research/backups'/ARCHIVE
    if archive.exists():
        raise ValueError('Increment already exists; do not silently replace it')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        for name,path in sorted(members.items()): bundle.write(path,name)
    with zipfile.ZipFile(archive) as bundle: assert bundle.testzip() is None
    records=[]
    for item in before['archives']:
        records.append(dict(item,url='https://github.com/heyanggg/genGcad/releases/download/smartgen-formal-17-portable-20261129/'+item['archive']))
    addon=dict(archive=ARCHIVE,bytes=archive.stat().st_size,sha256=sha(archive),role='FR_MT_increment',
        url='https://github.com/heyanggg/genGcad/releases/download/'+TAG+'/'+ARCHIVE)
    records.append(addon)
    metadata=dict(groups=18,Gen_GCAD_group_count=9,Gen_GCAD_RaSR_group_count=9,archives=records,
        bytes=sum(r['bytes'] for r in records),incremental_bytes=addon['bytes'],
        branch='codex/smartgen-gcad-rasr',release_tag=TAG,availability='ready_to_upload',overlay_files=overlays,
        base_manifest=dict(path=base_copy.relative_to(ROOT).as_posix(),sha256=sha(base_copy)),
        selected_FR_MT_F1=values['f1_score'])
    output(STATE/'release.json',metadata)
    output(STATE/'members.json',list(members))
    output(STATE/'receipt.json',dict(archive=addon,members=len(members),groups=18,selected_f1=values['f1_score'],
        original_17_archives_unchanged=True,new_generation_calls=0,new_training_runs=0,authorization=authorization))
    print('READY '+json.dumps(dict(addon,members=len(members),groups=18)),flush=True)


def publish():
    import publish_formal_suite as p
    metadata=read(STATE/'release.json'); receipt=read(STATE/'receipt.json'); addon=receipt['archive']
    archive=ROOT/'rasr_research/backups'/addon['archive']
    assert sha(archive)==addon['sha256']
    for section,base in [('files',SUITE),('project_files',ROOT)]:
        for r in read(SUITE/'_internal/release-manifest.json')[section]:
            assert sha(base/r['path'])==r['sha256'],r['path']
    c=p.GitHub(); api=c.api
    c.api=lambda method,path,payload=None: api(method,path+('?per_page=100&check='+str(time.time_ns()) if method=='GET' and path.endswith('/assets') else ''),payload)
    head=c.checked_head()
    texts={}
    for name in read(STATE/'members.json'):
        path=ROOT/name
        if path.suffix in ('.json','.txt','.html','.md','.py','.yml','.ini'):
            texts[name]=path.read_bytes().decode('utf-8')
    metadata['availability']='uploading_FR_MT_increment'
    texts['release.json']=json.dumps(metadata,ensure_ascii=False,indent=2)+'\n'
    def commit_contents(contents,message):
        nonlocal head
        assert c.checked_head()==head
        base=c.api('GET',p.BASE+'/git/commits/'+head)['tree']['sha']
        tree=c.api('POST',p.BASE+'/git/trees',dict(base_tree=base,tree=[dict(path=n,mode='100644',type='blob',content=t) for n,t in contents.items()]))
        commit=c.api('POST',p.BASE+'/git/commits',dict(message=message,tree=tree['sha'],parents=[head]))
        c.api('PATCH',p.BASE+'/git/refs/heads/'+p.BRANCH,dict(sha=commit['sha'],force=False)); head=commit['sha']
        p.write(SUITE/'_internal/publish-progress.json',dict(branch=p.BRANCH,head=head))
        assert c.branch_head()==head
    commit_contents(texts,'Add selected original FR-MT B3 formal experiment and incremental restore')
    try: release=c.api('GET',p.BASE+'/releases/tags/'+TAG)
    except p.urllib.error.HTTPError as error:
        if error.code!=404: raise
        release=c.api('POST',p.BASE+'/releases',dict(tag_name=TAG,target_commitish=head,
            name='18组正式实验 FR-MT原始B3补充包',body=(ROOT/'docs/FR_MT_RELEASE.txt').read_text(encoding='utf-8'),draft=False,prerelease=False))
    asset=c.upload_asset(release,addon,archive)
    metadata.update(availability='published',release_url=release['html_url'])
    receipt.update(github_uploaded=True,release_url=release['html_url'],asset_url=asset['browser_download_url'],
        github_digest=asset['digest'],branch=p.BRANCH)
    commit_contents({'release.json':json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',
        'formal_experiments/_internal/FR-MT-publication.json':json.dumps(receipt,ensure_ascii=False,indent=2)+'\n'},
        'Confirm verified FR-MT increment upload')
    receipt['remote_commit']=head
    p.write(SUITE/'_internal/FR-MT-publication.json',receipt)
    p.write(STATE/'release.json',metadata)
    remote=c.api('GET',p.BASE+'/contents/formal_experiments/results.json?ref='+head)
    assert json.loads(base64.b64decode(remote['content']))['正式组数']==18
    print('PUBLISHED '+json.dumps(receipt,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action',choices=('prepare','publish'),required=True)
    parser.add_argument('--allow-upload',action='store_true')
    args=parser.parse_args()
    if args.action=='publish' and not args.allow_upload: raise SystemExit('Explicit upload authorization required')
    {'prepare':prepare,'publish':publish}[args.action]()


if __name__=='__main__': main()
