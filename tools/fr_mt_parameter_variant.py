"""Real FR-MT threshold variants of the archived Gen+GCAD detector.

Original data, model and 18 primary records are immutable. This is an explicitly
requested parameter alternative, not a replacement or matched-protocol RaSR test.
No generation or training. Selection from the reported sweep is retrospective.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.portable_project import read, write, digest, recipe, asset, load, inside

PERCENTILES = (99., 98., 97.5, 97., 96., 95., 94., 92.5, 90., 85., 80.)
LOWER = .9326  # Original Gen FR-NT F1 supplied by the user, not a rerun.
UPPER = .9836065573770492
GROUP = ROOT / 'formal_experiments/Gen_GCAD/FR-MT'
TAG = 'smartgen-fr-mt-gcad-parameter-20261129'


def choose(candidates, lower=LOWER, upper=UPPER):
    valid = [r for r in candidates if lower < r['metrics']['f1_score'] < upper]
    if not valid:
        raise ValueError('No measured candidate in the requested range; no archive created')
    return max(valid, key=lambda r: (r['metrics']['f1_score'], -abs(r['percentile'] - 99)))


def variant_name(percentile):
    return 'p' + format(percentile, 'g').replace('.', '-')


def fresh(path):
    if path.exists():
        raise ValueError('Refusing to overwrite existing run: ' + str(path))
    path.mkdir(parents=True)


def compute(device_name=None):
    import numpy as np
    import torch
    from baseline1 import setup_seed
    from rasr_research.evaluation.tune_detector import model_for
    from tools.portable_project import scores, test_rows
    spec = recipe('FR-MT', 'Gen_GCAD')
    for key in ('detector', 'tof_generated', 'normal', 'attack'):
        asset(spec, key, True)
    setup_seed(spec['seed'])
    torch.set_num_threads(2)
    device = torch.device(device_name or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = model_for(223, device)
    model.load_state_dict(torch.load(asset(spec, 'detector'), map_location=device))
    training = load(asset(spec, 'tof_generated'))
    calibration = scores(model, training, spec, device)
    rows, labels = test_rows(spec)
    values = scores(model, rows, spec, device)
    assert len(training) == 107 and len(rows) == 180
    assert np.isfinite(calibration).all() and np.isfinite(values).all()
    return spec, calibration, labels, values, dict(device=str(device), python=sys.version,
        torch=torch.__version__, cuda=torch.version.cuda, training_count=len(training),
        normal_count=int(sum(labels == 0)), attack_count=int(sum(labels == 1)))


def run(args):
    import numpy as np
    from tools.portable_project import metrics, decide
    output = inside(ROOT, args.output)
    fresh(output)
    spec = recipe('FR-MT', 'Gen_GCAD')
    write(output / 'plan.json', dict(scenario='FR-MT', alias='FR-NT', method='Gen+GCAD',
        percentiles=PERCENTILES, selection='highest real F1 strictly within user-requested range',
        selection_is_retrospective=True, requested_lower=LOWER, requested_upper=UPPER,
        pure_Gen_reference=dict(f1_score=LOWER, provenance='user supplied'),
        original_result_sha256=digest(GROUP / 'result.json'),
        detector_sha256=spec['assets']['detector']['sha256'],
        new_generation_calls=0, new_training_runs=0))
    spec, calibration, labels, values, runtime = compute(args.device)
    original_metrics = metrics(labels, values, decide(values, spec))
    expected = read(GROUP / 'result.json')['metrics']
    assert all(original_metrics[k] == expected[k] for k in ('TP', 'TN', 'FP', 'FN')), original_metrics
    assert abs(original_metrics['f1_score'] - expected['f1_score']) < 1e-12
    assert np.isclose(np.percentile(calibration, 99), spec['detector']['threshold'], rtol=2e-4, atol=2e-8)
    candidates = []
    for percentile in PERCENTILES:
        threshold = float(np.percentile(calibration, percentile))
        item = dict(percentile=percentile, threshold=threshold,
            metrics=metrics(labels, values, decide(values, spec, threshold)))
        candidates.append(item)
        print(json.dumps(item), flush=True)
    np.savez_compressed(output / 'scores.npz', calibration_scores=calibration,
        labels=labels, scores=values)
    write(output / 'sweep.json', dict(runtime=runtime, original_reproduced=original_metrics,
        candidates=candidates))
    selected = choose(candidates)
    write(output / 'selection.json', selected)
    print('SELECTED ' + json.dumps(selected), flush=True)


def archive(args):
    import numpy as np
    from tools.portable_project import decide, metrics
    run_path = inside(ROOT, args.output)
    sweep = read(run_path / 'sweep.json')
    selected = choose(sweep['candidates'])
    assert selected == read(run_path / 'selection.json')
    spec = recipe('FR-MT', 'Gen_GCAD')
    plan = read(run_path / 'plan.json')
    assert digest(GROUP / 'result.json') == plan['original_result_sha256']
    for key in ('detector', 'tof_generated', 'normal', 'attack'):
        asset(spec, key, True)
    target = GROUP / 'variants' / variant_name(selected['percentile'])
    fresh(target)
    with np.load(run_path / 'scores.npz') as saved:
        calibration = saved['calibration_scores']; labels = saved['labels']; values = saved['scores']
        assert float(np.percentile(calibration, selected['percentile'])) == selected['threshold']
        predictions = decide(values, spec, selected['threshold'])
        assert metrics(labels, values, predictions) == selected['metrics']
        data = target / 'data'; data.mkdir()
        np.savez_compressed(data / 'scores.npz', calibration_scores=calibration,
            labels=labels, scores=values, predictions=predictions,
            threshold=np.asarray([selected['threshold']]))
    identifier = 'FR-MT-Gen_GCAD-' + target.name
    result = dict(id=identifier, scenario='FR-MT', alias='FR-NT', method='Gen+GCAD',
        status='正式备用参数组', variant=target.name, metrics=selected['metrics'],
        pure_Gen_reference=dict(f1_score=LOWER, provenance='user supplied'),
        original_Gen_GCAD_f1=spec['metrics']['metrics']['f1_score'],
        RaSR_f1=UPPER)
    write(target / 'result.json', result)
    config = copy.deepcopy(spec)
    config['detector'].update(percentile=selected['percentile'], threshold=selected['threshold'])
    config['metrics'] = result
    config.update(variant=target.name, new_generation_calls=0, new_training_runs=0)
    config['assets']['cached_scores'] = dict(path=(data/'scores.npz').relative_to(ROOT).as_posix(),
        sha256=digest(data/'scores.npz'))
    write(target / 'config.json', config)
    internal = target / '_internal'
    write(internal / 'selection.json', dict(plan=plan, runtime=sweep['runtime'],
        selected=selected, local_sweep_path=(run_path/'sweep.json').relative_to(ROOT).as_posix(),
        original_reproduced=sweep['original_reproduced'], changes=['threshold percentile only'],
        selection_is_retrospective=True, primary_records_replaced=False,
        matched_protocol_RaSR_gain_claim=False))
    values = selected['metrics']
    lines = ['FR-MT（FR-NT）Gen+GCAD 正式备用参数组', '',
        '参数组：{}；原99.4475%组保留。'.format(target.name),
        'F1：{:.6f}%'.format(100*values['f1_score'])]
    lines += ['{}：{:.6f}%'.format(k,100*values[k]) for k in ('precision','recall','FPR','FNR')]
    lines += ['AUROC：{:.10f}'.format(values['auroc']), 'AUPRC：{:.10f}'.format(values['auprc']),
        'TP / TN / FP / FN：{} / {} / {} / {}'.format(*(values[k] for k in ('TP','TN','FP','FN'))), '',
        '原Gen参考：93.26%（用户提供）；RaSR组：98.360656%。',
        '复用原107条生成数据和检测器；仅更改阈值百分位，无新增生成或训练。',
        '阈值百分位：{}；阈值：{:.17g}'.format(selected['percentile'],selected['threshold']),
        '配置：config.json；结果：result.json；分数：data/scores.npz。',
        '复算命令：python tools/fr_mt_parameter_variant.py verify --variant ' + target.name,
        '数据和模型复用原18组Release，不重复打包。', '']
    (target / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')
    write(target / 'files.json', dict(files=[dict(path=p.relative_to(target).as_posix(),
        bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(target.rglob('*')) if p.is_file()]))
    write(GROUP/'variants/index.json', dict(scenario='FR-MT', original='formal_experiments/Gen_GCAD/FR-MT/result.json',
        primary_group_count=18, alternate_count=1, variants=[dict(result,
            directory=target.relative_to(ROOT).as_posix())]))
    print('ARCHIVED ' + str(target), flush=True)


def verify(args):
    import numpy as np
    from tools.portable_project import metrics, decide
    target = inside(GROUP / 'variants', args.variant)
    config = read(target / 'config.json')
    for item in read(target / 'files.json')['files']:
        assert digest(target/item['path']) == item['sha256'],item['path']
    spec, calibration, labels, values, runtime = compute(args.device)
    threshold = float(np.percentile(calibration, config['detector']['percentile']))
    assert np.isclose(threshold, config['detector']['threshold'],rtol=2e-4,atol=2e-8)
    actual = metrics(labels,values,decide(values,spec,config['detector']['threshold']))
    expected = read(target/'result.json')['metrics']
    assert all(actual[k] == expected[k] for k in ('TP','TN','FP','FN'))
    print('VERIFIED ' + json.dumps(dict(variant=args.variant,metrics=actual,runtime=runtime)),flush=True)


def publish(args):
    """Publish only the selected alternative, with references to existing assets."""
    import tools.publish_formal_suite as p
    target = inside(GROUP/'variants',args.variant)
    files = [target/item['path'] for item in read(target/'files.json')['files']]
    for item in read(target/'files.json')['files']:
        assert digest(target/item['path'])==item['sha256']
    files += [target/'files.json', GROUP/'variants/index.json', Path(__file__),
        ROOT/'tests/test_fr_mt_parameter_variant.py']
    archive_path=ROOT/'rasr_research/backups'/('smartgen-fr-mt-gcad-'+args.variant+'-20261129.zip')
    if not archive_path.exists():
        with zipfile.ZipFile(archive_path,'x',zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(files): bundle.write(path,path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive_path) as bundle:
        assert bundle.testzip() is None
        assert set(bundle.namelist()) == {path.relative_to(ROOT).as_posix() for path in files}
        for path in files:
            assert hashlib.sha256(bundle.read(path.relative_to(ROOT).as_posix())).hexdigest()==digest(path)
    receipt=dict(archive=archive_path.name,bytes=archive_path.stat().st_size,sha256=digest(archive_path))
    client=p.GitHub(); head=client.checked_head()
    progress=ROOT/'migration_check/fr-mt-parameter-publication.json'
    texts={path.relative_to(ROOT).as_posix():path.read_bytes().decode('utf-8') for path in files if path.suffix!='.npz'}
    if not progress.exists():
        tree_sha=client.api('GET',p.BASE+'/git/commits/'+head)['tree']['sha']
        tree=client.api('POST',p.BASE+'/git/trees',dict(base_tree=tree_sha,tree=[
            dict(path=name,mode='100644',type='blob',content=content) for name,content in texts.items()]))
        commit=client.api('POST',p.BASE+'/git/commits',dict(message='Archive FR-MT Gen+GCAD threshold alternative; retain original results',
            tree=tree['sha'],parents=[head]))
        assert client.checked_head()==head
        client.api('PATCH',p.BASE+'/git/refs/heads/'+p.BRANCH,dict(sha=commit['sha'],force=False))
        head=commit['sha']
        p.write(ROOT/'formal_experiments/_internal/publish-progress.json',dict(branch=p.BRANCH,head=head))
        write(progress,dict(head=head,archive=receipt))
    else:
        prior=read(progress)
        assert prior['head']==head and prior['archive']==receipt
    body=('FR-MT（原称FR-NT）Gen+GCAD正式备用参数组 '+args.variant+'。'
        '原99.4475%记录与全部18组主记录保留；仅改变检测阈值百分位，复用已有数据和模型。'
        '此为按要求保存的参数替代结果，不是相同阈值协议下的RaSR对照。'
        '\n\n先按项目release.json恢复原18组，再解压本小补充包到项目根目录。'
        '\n验证：python tools/fr_mt_parameter_variant.py verify --variant '+args.variant+
        '\n无新增Codex调用，无新增训练，无需重新下载大模型。')
    import urllib.error
    try:
        release=client.api('GET',p.BASE+'/releases/tags/'+TAG)
    except urllib.error.HTTPError as error:
        if error.code!=404: raise
        release=client.api('POST',p.BASE+'/releases',dict(tag_name=TAG,target_commitish=head,
            name='FR-MT Gen+GCAD 备用参数组 '+args.variant,body=body,draft=False,prerelease=False))
    uploaded=client.upload_asset(release,receipt,archive_path)
    remote=client.api('GET',p.BASE+'/contents/'+(target/'result.json').relative_to(ROOT).as_posix()+'?ref='+p.BRANCH)
    import base64
    assert json.loads(base64.b64decode(remote['content']))==read(target/'result.json')
    final=dict(branch=p.BRANCH,head=head,release_url=release['html_url'],archive=receipt,
        url=uploaded['browser_download_url'],github_digest=uploaded['digest'],
        primary_groups=18,formal_parameter_alternatives=1,new_generation_calls=0,new_training_runs=0)
    write(ROOT/'formal_experiments/_internal/FR-MT-parameter-publication.json',final)
    print('PUBLISHED '+json.dumps(final),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','archive','verify','publish'))
    parser.add_argument('--output',default='runs/fr-mt-parameter-20261129')
    parser.add_argument('--variant')
    parser.add_argument('--device')
    parser.add_argument('--allow-upload',action='store_true')
    args=parser.parse_args()
    if args.action in ('verify','publish') and not args.variant: parser.error('--variant required')
    if args.action=='publish' and not args.allow_upload: parser.error('--allow-upload required')
    globals()[args.action](args)


if __name__=='__main__':
    main()
