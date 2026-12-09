"""Selected Gen+RaSR records: incremental packaging, restoration and replay.

No training, generation, test-based parameter selection or environment changes.
Original sealed records and the eighteen-group release remain unchanged.
"""
import argparse
import base64
import copy
import hashlib
import http.client
import json
from pathlib import Path
import shutil
import sys
import urllib.error
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from tools import portable_project as p
FAMILY=ROOT/'formal_experiments/Gen_RaSR'
STATE=ROOT/'runs/continuation-20261207'
BRANCH='codex/smartgen-gcad-rasr'
TAG='gen-rasr-formal-20261207'
SOURCES={
 'SP-ST':('gen-rasr-sp-st-20261204','gen-rasr-sp-st-20261204'),
 'US-ST':('gen-rasr-us-st-20261204','gen-rasr-us-st-20261204'),
 'FR-ST':('gen-rasr-fr-st-20261204','gen-rasr-fr-st-20261204'),
 'SP-MT':('gen-rasr-sp-mt-fullpool-20261204','gen-rasr-sp-mt-20261204'),
 'US-MT':('gen-rasr-us-mt-20261204','gen-rasr-us-mt-20261204'),
 'FR-MT':('gen-rasr-fr-mt-rerun-20261207','gen-rasr-fr-mt-rerun-20261207'),
 'SP-DT':('gen-rasr-sp-dt-pool-calibration-20261207','gen-rasr-sp-dt-20261207'),
 'US-DT':('gen-rasr-us-dt-20261207','gen-rasr-us-dt-20261207'),
 'FR-DT':('gen-rasr-fr-dt-20261209','gen-rasr-fr-dt-20261209'),
}

def ref(path):
    return dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=p.digest(path))

def exact_text(path):
    """Git Data API text content must preserve CRLF as well as UTF-8 bytes."""
    return Path(path).read_bytes().decode('utf-8')

def changed_tree_entries(contents,existing_blobs):
    """Avoid resending unchanged code/reports after an incremental addition."""
    entries=[]
    for name,value in contents.items():
        raw=value.encode('utf-8')
        sha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if existing_blobs.get(name)!=sha:
            entries.append(dict(path=name,mode='100644',type='blob',content=value))
    return entries

def post_git_tree_chunked(client,base_tree,entries):
    """Send the same authorized Git Data request in bounded TLS writes.

    Match the already working Release asset transport instead of urllib's
    single large send through its proxy route. Credentials stay in memory.
    """
    body=json.dumps(dict(base_tree=base_tree,tree=entries),ensure_ascii=False).encode('utf-8')
    connection=http.client.HTTPSConnection('api.github.com',timeout=60)
    try:
        connection.putrequest('POST','/repos/heyanggg/genGcad/git/trees')
        for key,value in {'Authorization':'Bearer '+client.token,'Accept':'application/vnd.github+json',
            'User-Agent':'SmartGen-formal-organization','Content-Type':'application/json',
            'Content-Length':str(len(body))}.items():connection.putheader(key,value)
        connection.endheaders()
        for offset in range(0,len(body),64*1024):connection.send(body[offset:offset+64*1024])
        response=connection.getresponse();raw=response.read()
        if response.status!=201:raise RuntimeError('Git tree HTTP '+str(response.status)+'; inspect remote before retrying')
        return json.loads(raw)
    finally:connection.close()

def register_selected():
    registry=p.read(FAMILY/'registry.json')
    for scenario in SOURCES:
        folder=FAMILY/scenario
        if (folder/'seal.json').exists():continue
        source=ROOT/'runs'/SOURCES[scenario][0]
        seal=p.read(source/'seal.json'); assert seal['completed']
        for item in p.read(source/'files.json')['files']:
            assert p.digest(p.inside(source,item['path']))==item['sha256']
        summary=p.read(source/'summary.json')
        reference=None
        if scenario=='US-DT':
            # The sealed original summary refers to the unchanged old full group.
            # A later explicit human selection authorizes the new full reference;
            # never edit the sealed summary to make the old comparison look true.
            from tools.us_dt_formal import selected_reference, VARIANT
            upper=selected_reference()
            assert summary['original_Gen']['f1_score'] < summary['metrics']['f1_score'] < upper
            reference=dict(authority=p.read(VARIANT/'selection.json')['authority'],
                original_full_reference_f1=summary['Gen_GCAD_RaSR_F1'],
                selected_full_reference_f1=upper,
                selected_full_result=(VARIANT/'result.json').relative_to(ROOT).as_posix(),
                original_sealed_summary_unchanged=True)
        else:assert summary['within_requested_comparison_range']
        folder.mkdir(exist_ok=True)
        for target,origin in [('recipe.json','recipe.json'),('calibration.json','detector/calibration.json'),
            ('result.json','result.json'),('predictions.npz','detector/continuous_scores.npz'),
            ('report.txt','report.txt'),('summary.json','summary.json'),('generation-summary.json','generation-summary.json')]:
            original=source/origin
            if origin=='recipe.json' and not original.exists():original=source/'effective_recipe.json'
            shutil.copy2(original,folder/target)
        p.write(folder/'selection.json',dict(scenario=scenario,method='Gen_RaSR',
            status='正式消融实验组',source_run=source.relative_to(ROOT).as_posix(),
            authority='Human 2026-12-07: upload selected formal groups and each newly successful group before continuing',
            source_records_preserved=True,new_generation_calls=0,new_training_runs=0))
        if reference:
            p.write(folder/'comparison-reference.json',reference)
            # Keep the initial execution comparison as provenance, while the
            # public report uses the explicitly selected complete-model update.
            shutil.copy2(source/'summary.json',folder/'source-execution-summary.json')
            current=copy.deepcopy(summary)
            current['initial_full_model_reference_f1']=current['Gen_GCAD_RaSR_F1']
            current['Gen_GCAD_RaSR_F1']=reference['selected_full_reference_f1']
            current['difference_from_full_percentage_points']=100*(current['metrics']['f1_score']-current['Gen_GCAD_RaSR_F1'])
            current['within_requested_comparison_range']=True
            current['comparison_reference']=reference
            p.write(folder/'summary.json',current)
            (folder/'report.txt').write_text(
                'US-DT Gen+RaSR 正式消融实验组\n\n'
                'F1：{:.6f}%\nPrecision：{:.6f}%\nRecall：{:.6f}%\nFPR：{:.6f}%\nFNR：{:.6f}%\n'.format(
                    *(100*summary['metrics'][k] for k in ['f1_score','precision','recall','FPR','FNR']))+
                'AUROC：{auroc}\nAUPRC：{auprc}\nTP/TN/FP/FN：{TP}/{TN}/{FP}/{FN}\n'.format(**summary['metrics'])+
                '\n所选完整模型F1：{:.6f}%；原Gen参考：{:.4f}%。\n'.format(100*reference['selected_full_reference_f1'],100*summary['original_Gen']['f1_score'])+
                '18次独立生成，72条原始序列，TOF保留71条，56条训练、15条验证；不修改RaSR。\n'
                '本组使用自己的模型、生成数据和原p93规则，未借用完整模型权重或数据。\n'
                '原始执行汇总及旧完整模型参照见source-execution-summary.json；当前选择见comparison-reference.json。\n',encoding='utf-8')
        p.write(folder/'assets.json',dict(path_base='repository root',
            files=[ref(source/'detector'/name) for name in ['detector.pth','train.pkl','validation.pkl']]))
        p.write(folder/'seal.json',dict(scenario=scenario,method='Gen_RaSR',
            f1_score=summary['metrics']['f1_score'],files=[ref(f) for f in sorted(folder.iterdir()) if f.is_file()],
            source_files_unchanged=True,new_generation_calls=0,new_training_runs=0))
        registry['formal_groups'].append(dict(id=scenario+'-Gen_RaSR',scenario=scenario,
            method='Gen_RaSR',status='正式消融实验组',path=folder.relative_to(ROOT).as_posix(),metrics=summary['metrics']))
    registry['scope']='Gen_RaSR formal selections; original eighteen-group registry unchanged'
    p.write(FAMILY/'registry.json',registry)

def prepare():
    register_selected()
    archives=[]
    for scenario,(model_run,generation_run) in SOURCES.items():
        folder=FAMILY/scenario
        for item in p.read(folder/'seal.json')['files']:
            assert p.digest(p.inside(ROOT,item['path']))==item['sha256']
        own=ROOT/'runs'/model_run;gen=ROOT/'runs'/generation_run
        spec=copy.deepcopy(p.read(folder/'recipe.json'))
        spec['detector']['threshold']=p.read(folder/'calibration.json')['threshold']
        plan={}
        def add(source,destination):
            assert source.is_file()
            name=destination.relative_to(ROOT).as_posix()
            if name in plan:assert plan[name]==ref(source)
            plan[name]=ref(source)
        add(own/'detector/detector.pth',folder/'models/detector.pth')
        assert p.digest(own/'detector/detector.pth')==p.read(folder/'calibration.json')['checkpoint_sha256']
        for name in ['train.pkl','validation.pkl']:
            add(own/'detector'/name,folder/'data/detector'/name)
        add(folder/'predictions.npz',folder/'data/predictions.npz')
        tof=p.read(gen/'tof.json')
        add(p.inside(gen,tof['data']),folder/'data/tof.pkl')
        raw=p.inside(gen,tof['data'].replace('_seq_filter_true.pkl','_seq.pkl'))
        add(raw,folder/'data/generated.pkl')
        for base,target in [(gen/'calls',folder/'_internal/generation/calls'),
                            (gen/'runtime/check_model',folder/'models/tof')]:
            for source in sorted(base.rglob('*')):
                if source.is_file() and '__pycache__' not in source.parts:
                    add(source,target/source.relative_to(base))
        for name in ['lineage.json','generation-summary.json','selection.json','tof.json','tof.log',
            'generation-authorization.json','history-review.json','format-repair-authorization.json','attempt-authorization.json']:
            if (gen/name).is_file():add(gen/name,folder/'_internal/generation'/name)
        if scenario.endswith('-DT'):
            for name in ['run.json','calibration-declaration.json','confirmation-lock.json','history-review.json',
                         'summary.json','code-fingerprints.json','tests.xml','verification.json','seal.json','files.json']:
                if (own/name).is_file():add(own/name,folder/'_internal/selected'/name)
        # Required raw receipts of approved retry/format repair are provenance,
        # not extra experimental groups or alternative models.
        if scenario=='US-MT':
            assets=p.read(folder/'assets.json')['files']
            for item in assets:
                if item['path'].startswith(('runs/us-mt-format-repair-20261205/original-call-18/',
                                           'runs/us-mt-resume-20261204/failed-attempt-call-07/')):
                    add(p.inside(ROOT,item['path']),folder/'_internal/provenance'/item['path'])
        for key,name in [('detector','models/detector.pth'),('tof_generated','data/tof.pkl'),
                         ('raw_generated','data/generated.pkl'),('cached_scores','data/predictions.npz')]:
            dest=folder/name
            spec['assets'][key]=dict(path=dest.relative_to(ROOT).as_posix(),sha256=plan[dest.relative_to(ROOT).as_posix()]['sha256'])
        p.write(folder/'portable.json',spec)
        records=[dict(path=dest,bytes=item['bytes'],sha256=item['sha256'],original_source=item['path']) for dest,item in sorted(plan.items())]
        p.write(folder/'bundle-manifest.json',dict(scenario=scenario,files=records,
            includes_only_selected_model=True,alternative_experiment_models_included=False))
        archive=ROOT/'rasr_research/backups'/('gen-rasr-'+scenario.lower()+'-formal-20261207.zip')
        if not archive.exists():
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as bundle:
                for dest,item in plan.items():bundle.write(p.inside(ROOT,item['path']),dest)
        # All ZIP members must match this exact immutable mapping; no trial data.
        with zipfile.ZipFile(archive) as bundle:
            assert set(bundle.namelist())==set(plan)
            for member in bundle.infolist():
                item=plan[member.filename]
                assert member.file_size==item['bytes']
                with bundle.open(member) as stream:
                    h=hashlib.sha256()
                    for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
                    assert h.hexdigest()==item['sha256']
        archives.append(dict(archive=archive.name,bytes=archive.stat().st_size,sha256=p.digest(archive),
            scenario=scenario,url='https://github.com/heyanggg/genGcad/releases/download/'+TAG+'/'+archive.name))
        print('PACKED '+scenario+' '+str(archive.stat().st_size),flush=True)
    groups=p.read(FAMILY/'registry.json')['formal_groups']
    p.write(FAMILY/'release.json',dict(schema_version=1,method='Gen_RaSR',branch=BRANCH,release_tag=TAG,
        groups=[g['scenario'] for g in groups],archives=archives,bytes=sum(a['bytes'] for a in archives),
        requires_base_release='release.json at repository root',availability='prepared'))
    p.write(FAMILY/'results.json',dict(method='Gen+RaSR',groups=groups))
    (FAMILY/'directory.txt').write_text('Gen+RaSR 正式消融实验\n\n'+
        '\n'.join(g['scenario']+'：'+format(g['metrics']['f1_score']*100,'.6f')+'% → '+g['scenario']+'/report.txt' for g in groups)+
        '\n\n完整数据与所选模型见本目录release.json；用法见docs/GEN_RASR.md。\n',encoding='utf-8')
    p.write(STATE/'package-receipt.json',dict(archives=archives,bytes=sum(a['bytes'] for a in archives),
        selected_groups=list(SOURCES),other_experiment_groups_included=False))

def publish():
    from publish_formal_suite import GitHub,BASE
    client=GitHub();metadata=p.read(FAMILY/'release.json')
    validate_publication()
    before=p.read(STATE/'remote-before.json')
    head=client.api('GET',BASE+'/git/ref/heads/'+BRANCH)['object']['sha']
    progress=STATE/'publication-progress.json'
    expected=p.read(progress)['head'] if progress.exists() else before['head']
    assert head==expected,'Remote changed; inspect before retrying'
    try:release=client.api('GET',BASE+'/releases/tags/'+TAG)
    except urllib.error.HTTPError as error:
        if error.code!=404:raise
        release=client.api('POST',BASE+'/releases',dict(tag_name=TAG,target_commitish=head,
            name='Gen+RaSR 正式消融实验',body='、'.join(SOURCES)+'。仅收录所选结果、独立生成原件和对应模型，不含其他实验组。',draft=True,prerelease=False))
    for item in metadata['archives']:
        path=ROOT/'rasr_research/backups'/item['archive']
        assert p.digest(path)==item['sha256']
        asset=client.upload_asset(release,item,path)
        item['url']=asset['browser_download_url']
        p.write(STATE/(item['scenario']+'-upload.json'),dict(name=item['archive'],bytes=asset['size'],
            digest=asset['digest'],url=asset['browser_download_url']))
    metadata.update(availability='published',release_url=release['html_url'])
    p.write(FAMILY/'release.json',metadata)
    contents={}
    for scenario in SOURCES:
        for f in (FAMILY/scenario).iterdir():
            if f.is_file() and f.suffix in ('.json','.txt','.md'):
                contents[f.relative_to(ROOT).as_posix()]=exact_text(f)
    for name in ['release.json','results.json','directory.txt']:
        contents['formal_experiments/Gen_RaSR/'+name]=exact_text(FAMILY/name)
    # The public registry contains only selected groups; original local history
    # remains intact in the local registry and original sealed records.
    contents['formal_experiments/Gen_RaSR/registry.json']=json.dumps(dict(
        schema_version=1,formal_groups=p.read(FAMILY/'registry.json')['formal_groups'],
        release='formal_experiments/Gen_RaSR/release.json'),ensure_ascii=False,indent=2)+'\n'
    # Executable files are an explicit checksummed project manifest, never a
    # blanket commit of this dirty worktree. Large data and local runs are absent.
    manifest=p.read(ROOT/'formal_experiments/_internal/release-manifest.json')
    for item in manifest['project_files']:
        name=item['path']
        assert p.digest(p.inside(ROOT,name))==item['sha256']
        if name!='README.md':contents[name]=exact_text(ROOT/name)
    for name in ['tools/gen_rasr_release.py','tests/test_gen_rasr_release.py','docs/GEN_RASR.md']:
        contents[name]=exact_text(ROOT/name)
    remote=client.api('GET',BASE+'/contents/README.md?ref='+head)
    readme=base64.b64decode(remote['content']).decode('utf-8')
    marker='<!-- GEN_RASR_FORMAL -->'
    section=(marker+'\n## Gen+RaSR 正式消融实验\n\n'+
        '收录'+str(len(SOURCES))+'组Gen+RaSR所选正式实验，见[结果汇总](formal_experiments/Gen_RaSR/results.json)及[恢复与复评说明](docs/GEN_RASR.md)。'+
        '报告、配置和代码可直接阅读；数据与所选模型按组存放于本目录release.json列出的Release附件。原18组记录不变。\n')
    if marker in readme:
        # This generated section is the final section, not arbitrary user prose.
        prefix,existing=readme.split(marker,1)
        if '\n## ' in existing.split('\n## ',1)[-1]:
            raise ValueError('README has later sections; inspect rather than overwrite them')
        readme=prefix+section
    else:readme+='\n\n'+section
    contents['README.md']=readme
    code_manifest,root_release=publication_metadata(readme,manifest,p.read(ROOT/'release.json'))
    contents['formal_experiments/_internal/release-manifest.json']=code_manifest
    contents['release.json']=root_release
    tree_sha=client.api('GET',BASE+'/git/commits/'+head)['tree']['sha']
    baseline=client.api('GET',BASE+'/git/trees/'+tree_sha+'?recursive=1')
    assert not baseline['truncated']
    existing_blobs={row['path']:row['sha'] for row in baseline['tree'] if row['type']=='blob'}
    changed=changed_tree_entries(contents,existing_blobs)
    print('CHANGED_GIT_FILES '+str(len(changed)),flush=True)
    tree=post_git_tree_chunked(client,tree_sha,changed)
    commit=client.api('POST',BASE+'/git/commits',dict(message='Publish selected Gen+RaSR formal experiments and verified portable assets',
        tree=tree['sha'],parents=[head]))
    assert client.api('GET',BASE+'/git/ref/heads/'+BRANCH)['object']['sha']==head
    client.api('PATCH',BASE+'/git/refs/heads/'+BRANCH,dict(sha=commit['sha'],force=False))
    p.write(progress,dict(head=commit['sha'],parent=head,branch=BRANCH))
    assert client.api('GET',BASE+'/git/ref/heads/'+BRANCH)['object']['sha']==commit['sha']
    published_tree=client.api('GET',BASE+'/git/trees/'+commit['sha']+'?recursive=1')
    assert not published_tree['truncated']
    blobs={row['path']:row['sha'] for row in published_tree['tree'] if row['type']=='blob'}
    for name,value in contents.items():
        raw=value.encode('utf-8')
        expected_blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        assert blobs.get(name)==expected_blob,'Published bytes differ: '+name
    client.api('PATCH',BASE+'/releases/'+str(release['id']),dict(draft=False,target_commitish=commit['sha'],
        name='Gen+RaSR 正式消融实验',body='、'.join(SOURCES)+'。仅收录所选结果、独立生成原件和对应模型，不含其他实验组。'))
    for scenario in SOURCES:
        remote=client.api('GET',BASE+'/contents/formal_experiments/Gen_RaSR/'+scenario+'/result.json?ref='+commit['sha'])
        assert json.loads(base64.b64decode(remote['content']))==p.read(FAMILY/scenario/'result.json')
    receipt=dict(github_uploaded=True,branch=BRANCH,commit=commit['sha'],parent=head,
        release=release['html_url'],groups=list(SOURCES),archives=metadata['archives'],
        nonformal_groups_uploaded=False,original18_records_unchanged=True,main_branch_changed=False,
        git_blob_bytes_verified=len(contents))
    receipt['changed_git_files']=len(changed)
    p.write(STATE/'publication.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False,indent=2),flush=True)

def publication_metadata(readme,manifest,release_metadata):
    """Match the preserved remote README without changing local frozen manifests."""
    manifest=copy.deepcopy(manifest);metadata=copy.deepcopy(release_metadata)
    def serialize(value):return json.dumps(value,ensure_ascii=False,indent=2)+'\n'
    previous_manifest=hashlib.sha256(serialize(manifest).encode()).hexdigest()
    readme_bytes=readme.encode('utf-8')
    item=next(row for row in manifest['project_files'] if row['path']=='README.md')
    previous_readme=item['sha256']
    item.update(bytes=len(readme_bytes),sha256=hashlib.sha256(readme_bytes).hexdigest())
    manifest_text=serialize(manifest)
    rules={row['path']:row for row in metadata['repository_file_updates']}
    for name,new_sha,previous in [
        ('README.md',item['sha256'],previous_readme),
        ('formal_experiments/_internal/release-manifest.json',
         hashlib.sha256(manifest_text.encode()).hexdigest(),previous_manifest)]:
        row=rules.get(name,{})
        allowed=set(row.get('previous_sha256',[]));allowed.add(previous)
        if row.get('sha256'):allowed.add(row['sha256'])
        allowed.update(r['base_sha256'] for r in metadata.get('overlay_files',[]) if r['path']==name)
        rules[name]=dict(path=name,sha256=new_sha,previous_sha256=sorted(allowed))
    metadata['repository_file_updates']=sorted(rules.values(),key=lambda row:row['path'])
    return manifest_text,serialize(metadata)

def validate_publication():
    """A previous five-group verification cannot authorize an added sixth group."""
    metadata=p.read(FAMILY/'release.json')
    registry=p.read(FAMILY/'registry.json')['formal_groups']
    proof=p.read(STATE/'replay-verification.json')
    expected=set(SOURCES)
    rows=proof['groups']
    assert proof['verified'] and len(rows)==len(expected)
    assert {row['scenario'] for row in rows}==expected
    assert len(registry)==len(expected) and {row['scenario'] for row in registry}==expected
    assert set(metadata['groups'])==expected
    assert len(metadata['archives'])==len(expected)
    assert {row['scenario'] for row in metadata['archives']}==expected
    for row in rows:
        assert row['method']=='Gen_RaSR' and row['cached_predictions_equal']
        assert row['generation_calls']==row['training_runs']==0
        assert row['metrics']==p.read(FAMILY/row['scenario']/'result.json')['metrics']

def verify():
    count=0
    for scenario in SOURCES:
        folder=FAMILY/scenario
        for item in p.read(folder/'seal.json')['files']:
            path=p.inside(ROOT,item['path'])
            assert path.stat().st_size==item['bytes'] and p.digest(path)==item['sha256']
        for item in p.read(folder/'bundle-manifest.json')['files']:
            path=p.inside(ROOT,item['path'])
            assert path.stat().st_size==item['bytes'] and p.digest(path)==item['sha256']
            count+=1
        spec=p.read(folder/'portable.json')
        for key in spec['assets']:p.asset(spec,key,True)
    print(json.dumps(dict(verified=True,files=count,groups=list(SOURCES))))

def refresh():
    """Draft upload URLs are temporary; save final published URLs without reupload."""
    from publish_formal_suite import GitHub,BASE
    client=GitHub();progress=p.read(STATE/'publication-progress.json')
    head=client.api('GET',BASE+'/git/ref/heads/'+BRANCH)['object']['sha']
    assert head==progress['head']
    release=client.api('GET',BASE+'/releases/tags/'+TAG)
    assert not release['draft'] and release['tag_name']==TAG
    assets=client.api('GET',BASE+'/releases/'+str(release['id'])+'/assets')
    metadata=p.read(FAMILY/'release.json')
    for item in metadata['archives']:
        saved=next(a for a in assets if a['name']==item['archive'])
        assert saved['size']==item['bytes'] and saved['digest']=='sha256:'+item['sha256']
        item['url']=saved['browser_download_url']
        assert '/'+TAG+'/' in item['url']
    metadata.update(availability='published',release_url=release['html_url'])
    p.write(FAMILY/'release.json',metadata)
    contents={'formal_experiments/Gen_RaSR/release.json':exact_text(FAMILY/'release.json'),
              'tools/gen_rasr_release.py':exact_text(Path(__file__))}
    tree_sha=client.api('GET',BASE+'/git/commits/'+head)['tree']['sha']
    tree=client.api('POST',BASE+'/git/trees',dict(base_tree=tree_sha,
        tree=[dict(path=n,mode='100644',type='blob',content=v) for n,v in contents.items()]))
    commit=client.api('POST',BASE+'/git/commits',dict(message='Verify final Gen+RaSR Release download links and asset digests',
        tree=tree['sha'],parents=[head]))
    assert client.api('GET',BASE+'/git/ref/heads/'+BRANCH)['object']['sha']==head
    client.api('PATCH',BASE+'/git/refs/heads/'+BRANCH,dict(sha=commit['sha'],force=False))
    assert client.api('GET',BASE+'/git/ref/heads/'+BRANCH)['object']['sha']==commit['sha']
    p.write(STATE/'publication-progress.json',dict(head=commit['sha'],parent=head,branch=BRANCH))
    receipt=p.read(STATE/'publication.json')
    receipt.update(commit=commit['sha'],release=release['html_url'],archives=metadata['archives'],
        published_links_and_asset_digests_verified=True)
    p.write(STATE/'publication.json',receipt)
    print(json.dumps(dict(commit=commit['sha'],release=release['html_url'],verified_assets=len(assets)),indent=2),flush=True)

def restore(directory,check_only=False):
    from restore_incremental import restore as original_restore
    original_restore(p.read(FAMILY/'release.json'),directory,ROOT,check_only=check_only)
    if not check_only:
        for scenario in SOURCES:
            restore_prediction_alias(FAMILY/scenario)

def restore_prediction_alias(folder):
    """Keep the original tiny prediction record beside its immutable seal."""
    source=folder/'data/predictions.npz';target=folder/'predictions.npz'
    expected=p.read(folder/'portable.json')['assets']['cached_scores']['sha256']
    assert p.digest(source)==expected
    if target.exists():
        if p.digest(target)!=expected:raise ValueError('Refusing changed original predictions: '+str(target))
    else:shutil.copy2(source,target)

def replay(scenario,output,device):
    import numpy as np
    import torch
    from baseline1 import setup_seed
    from rasr_research.evaluation.tune_detector import model_for,vocabulary_size
    folder=FAMILY/scenario;spec=p.read(folder/'portable.json')
    target=p.inside(ROOT,output)
    assert ROOT/'runs' in target.parents and not target.exists()
    setup_seed(spec['seed']);dev=torch.device(device)
    model=model_for(vocabulary_size(spec['dataset']),dev)
    model.load_state_dict(torch.load(p.asset(spec,'detector',True),map_location=dev))
    rows,labels=p.test_rows(spec);values=p.scores(model,rows,spec,dev)
    predictions=p.decide(values,spec)
    with np.load(p.asset(spec,'cached_scores',True)) as saved:
        assert np.array_equal(labels,saved['labels'])
        assert np.allclose(values,saved['scores'],rtol=2e-4,atol=2e-6)
        assert np.array_equal(predictions,saved['predictions'])
    result=dict(scenario=scenario,method='Gen_RaSR',metrics=p.metrics(labels,values,predictions),
        generation_calls=0,training_runs=0,cached_predictions_equal=True)
    assert result['metrics']['f1_score']==p.read(folder/'result.json')['metrics']['f1_score']
    p.write(target,result);print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','publish','refresh','restore','verify','replay'])
    parser.add_argument('--allow-upload',action='store_true')
    parser.add_argument('--directory',default='..');parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--scenario',choices=list(SOURCES));parser.add_argument('--output')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    if args.action in ('publish','refresh'):
        if not args.allow_upload:parser.error('Explicit upload authorization required')
        globals()[args.action]()
    elif args.action=='restore':restore(args.directory,args.check_only)
    elif args.action=='replay':replay(args.scenario,args.output,args.device)
    else:globals()[args.action]()
