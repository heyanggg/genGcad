"""Path-independent launcher for the existing SmartGen + GCAD + RaSR pipeline.

Only generate contacts Codex, and only after explicit budget authorization.
Frozen formal results are read-only; every new action writes to runs/<name>.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stdout
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import platform
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'SmartGen'))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    # Pickles/checkpoints are executable formats: use only this trusted project archive.
    with Path(path).open('rb') as handle:
        return pickle.load(handle)


def dump(path, value):
    from experiment import atomic_pickle_dump
    atomic_pickle_dump(path, value)


def inside(root, relative):
    root = Path(root).resolve()
    # Reject Windows absolute/drive forms on Linux as well as traversal on either OS.
    text = str(relative).replace('\\', '/')
    if text.startswith('/') or re.match(r'^[A-Za-z]:', text) or '..' in text.split('/'):
        raise ValueError('Unsafe relative path: ' + text)
    candidate = (root / text).resolve()
    if root not in candidate.parents:
        raise ValueError('Path escapes root: ' + text)
    return candidate


def recipe_file(method='Gen_GCAD_RaSR'):
    names = {'Gen_GCAD': 'gen_gcad.json', 'Gen_GCAD_RaSR': 'portable.json', 'Gen_RaSR': 'gen_rasr.json'}
    if method not in names:
        raise ValueError('Unknown method: ' + method)
    return ROOT / 'configs' / names[method]


def recipe(scenario, method='Gen_GCAD_RaSR'):
    config = read(recipe_file(method))
    if scenario not in config['scenarios']:
        raise ValueError('Scenario not configured for ' + method + ': ' + scenario)
    if method != 'Gen_RaSR':
        return config['scenarios'][scenario]
    base = inside(ROOT, config['reference_recipe'])
    if digest(base) != config['reference_recipe_sha256']:
        raise ValueError('Reference recipe changed; review the Gen_RaSR configuration before resuming')
    spec = read(base)['scenarios'][scenario]
    if spec['calls'] != config['scenarios'][scenario]['maximum_generation_calls']:
        raise ValueError('Scenario call budget differs from its explicit configuration')
    spec['method'] = method
    spec.pop('metrics', None)
    spec['detector'].pop('threshold', None)
    # A removed-guidance experiment must never borrow the full model's outputs.
    for name in ('detector', 'tof_generated', 'raw_generated', 'cached_scores',
                 'saved_training', 'saved_validation', 'tof_model'):
        spec['assets'].pop(name, None)
    if config['scenarios'][scenario].get('allow_absent_gcad_guidance', False):
        evidence = ROOT / 'formal_experiments/Gen_GCAD_RaSR' / scenario / '_internal/registered_entry.json'
        if read(evidence)['gcad_comparison_state']['guidance_enabled'] is not False:
            raise ValueError('Archived record does not authorize already-absent GCAD guidance')
        spec['allow_absent_gcad_guidance'] = True
        spec['assets']['gcad_absence_reference'] = dict(path=evidence.relative_to(ROOT).as_posix(), sha256=digest(evidence))
    return spec


def remove_gcad_prompt_guidance(prompt, allow_absent=False):
    """Remove exactly the archived GCAD paragraph and JSON, not GSS or examples."""
    marker = 'Directional behavior relationship guidance: '
    if allow_absent and marker not in prompt:
        if 'Directional behavior relationship guidance' in prompt or 'directional_relationships' in prompt:
            raise ValueError('Malformed guidance cannot be treated as absent')
        return prompt, dict(start=0, end=0, removed_characters=0,
            removed_sha256=hashlib.sha256(b'').hexdigest(), removed_relationships=0,
            unchanged_prefix_and_suffix=True, source_guidance_absent=True)
    if prompt.count(marker) != 1:
        raise ValueError('Expected exactly one GCAD guidance block; no generation authorized')
    start = prompt.index(marker)
    json_start = prompt.find('{"lag_unit":', start)
    task = prompt.find('Your task:', start)
    if json_start < 0 or task < 0 or json_start >= task:
        raise ValueError('Unrecognized GCAD guidance boundary')
    value, size = json.JSONDecoder().raw_decode(prompt[json_start:])
    if set(value) != {'lag_unit', 'directional_relationships'} or not value['directional_relationships']:
        raise ValueError('Malformed or empty GCAD guidance')
    end = json_start + size
    if end > task:
        raise ValueError('GCAD JSON overlaps task instructions')
    result = prompt[:start] + prompt[end:]
    if marker in result:
        raise ValueError('GCAD guidance remains after removal')
    removed = prompt[start:end]
    return result, dict(start=start, end=end, removed_characters=len(removed),
        removed_sha256=hashlib.sha256(removed.encode('utf-8')).hexdigest(),
        removed_relationships=len(value['directional_relationships']),
        unchanged_prefix_and_suffix=True)


def asset(spec, key, check=False):
    item = spec['assets'][key]
    path = inside(ROOT, item['path'])
    if not path.is_file():
        raise FileNotFoundError(str(path) + '\nDownload/extract the matching Release archive first; see docs/MIGRATION.md.')
    if check and digest(path) != item['sha256']:
        raise ValueError('Asset checksum mismatch: ' + item['path'])
    return path


def run_folder(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError('Run name must be 1-80 letters, digits, hyphens or underscores')
    return inside(ROOT, 'runs/' + name)


def run_spec(name):
    folder = run_folder(name)
    saved = read(folder / 'run.json')
    method=saved.get('method','Gen_GCAD_RaSR')
    snapshot = saved.get('recipe_snapshot') if method == 'Gen_RaSR' else None
    if method == 'Gen_RaSR' and snapshot is None and (folder / 'files.json').is_file():
        # The first sealed ablation predates snapshots in run.json. Its existing
        # file manifest already authenticates effective_recipe.json; do not edit it.
        matches = [r for r in read(folder / 'files.json')['files'] if r['path'] == 'effective_recipe.json']
        if len(matches) != 1:
            raise ValueError('Sealed Gen_RaSR run has no unique effective recipe')
        snapshot = matches[0]
    if snapshot is not None:
        path = inside(folder, snapshot['path'])
        if digest(path) != snapshot['sha256']:
            raise ValueError('Frozen run recipe checksum mismatch')
        spec = read(path)
        if spec.get('method') != method or spec['calls'] != saved['calls'] or spec['seed'] != saved['seed']:
            raise ValueError('Frozen recipe belongs to another run protocol')
    else:
        spec = recipe(saved['scenario'],method)
        if saved['recipe_sha256'] != digest(recipe_file(method)):
            raise ValueError('Recipes changed after this run was created; retain the original recipe file')
    spec['assets'].update(saved.get('augmentation_assets', {}))
    return folder, saved, spec


@contextmanager
def cwd(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def status(args):
    for method in ('Gen_GCAD','Gen_GCAD_RaSR'):
        for scenario, spec in read(recipe_file(method))['scenarios'].items():
            missing = [k for k in spec['assets'] if not (ROOT / spec['assets'][k]['path']).is_file()]
            values = spec['metrics'].get('metrics', spec['metrics'])
            print('{} {}  F1={:.6%}  {}'.format(method,scenario,values['f1_score'],
                  'READY' if not missing else 'MISSING '+','.join(missing)))
    print('No experiments started. New runs: ' + str(ROOT / 'runs'))


def doctor(args):
    result = dict(python=platform.python_version(), platform=platform.platform(), root=str(ROOT),
                  codex_executable=shutil.which('codex'), dependencies={}, missing=[])
    for name in ('numpy', 'torch', 'sklearn', 'scipy', 'pytest'):
        try:
            module = importlib.import_module(name)
            result['dependencies'][name] = module.__version__
        except ImportError:
            result['missing'].append(name)
    if 'torch' in sys.modules:
        torch = sys.modules['torch']
        result.update(cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                      gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    result['reference'] = dict(python='3.8.20', torch='2.2.0', cuda='11.8')
    result['generation_called'] = False
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result['missing']:
        raise SystemExit(1)


def verify(args):
    count = 0
    specs=[s for m in ('Gen_GCAD','Gen_GCAD_RaSR') for s in read(recipe_file(m))['scenarios'].values()]
    for spec in specs:
        for key in spec['assets']:
            asset(spec, key, check=True)
            count += 1
        for item in spec['templates']:
            audit = read(inside(ROOT, item['audit']))
            if digest(inside(ROOT, item['prompt'])) != audit['prompt_sha256']:
                raise ValueError('Prompt checksum mismatch')
    manifest_path = ROOT / 'formal_experiments/_internal/release-manifest.json'
    if args.full:
        manifest = read(manifest_path)
        records = [(ROOT / 'formal_experiments', r) for r in manifest['files']]
        records += [(ROOT, r) for r in manifest['project_files']]
        for root, record in records:
            path = inside(root, record['path'])
            if not path.is_file() or digest(path) != record['sha256'] or path.stat().st_size != record['bytes']:
                raise ValueError('Release file differs: ' + str(path))
        count += len(records)
    print(json.dumps(dict(verified=True, checks=count, full=args.full, generation_calls=0)))


def restore(args):
    archive = Path(args.archive).resolve()
    if digest(archive) != args.sha256.lower():
        raise ValueError('Archive SHA256 differs; no files extracted')
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate archive members')
        members = []
        for item in bundle.infolist():
            if item.is_dir():
                continue
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Archive symlinks are not allowed')
            dest = inside(ROOT, item.filename)
            members.append((item, dest))
        # Preflight all collisions before writing any file. Never overwrite newer source.
        for item, dest in members:
            if dest.exists():
                with bundle.open(item) as source:
                    incoming = hashlib.sha256(source.read()).hexdigest()
                if not dest.is_file() or digest(dest) != incoming:
                    raise ValueError('Existing file differs; use an empty directory or matching release: ' + str(dest))
        if getattr(args,'check_only',False):
            return
        for item, dest in members:
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(item) as source, dest.open('xb') as output:
                    shutil.copyfileobj(source, output)
    print('Restored matching files without overwriting existing content. Run: python smartgen.py verify --full')


def restore_set(args):
    metadata=read(args.metadata)
    items=metadata['archives']
    if len({r['archive'] for r in items})!=len(items):
        raise ValueError('Duplicate archive names in metadata')
    requests=[SimpleNamespace(archive=inside(Path(args.directory),r['archive']),sha256=r['sha256'],check_only=True) for r in items]
    # Validate every archive/collision before extracting either complementary package.
    for request in requests:
        restore(request)
    for request in requests:
        request.check_only=False
        restore(request)
    print('Restored complete 17-group package set. Run: python smartgen.py verify --full')


def scores(model, rows, spec, device):
    import numpy as np
    import torch
    from rasr_research.evaluation.tune_detector import score, arrays
    det = spec['detector']
    if det['input_feature'] == 'full_quadruple':
        # Existing baseline1 full_quadruple adapter: retain every original field.
        vocab = {'sp': 235, 'us': 269, 'fr': 223}[spec['dataset']]
        model.eval()
        values = []
        for start in range(0, len(rows), det['scoring_batch_size']):
            batch = rows[start:start + det['scoring_batch_size']]
            padded = np.asarray([(list(row) + [vocab - 1] * 40)[:40] for row in batch], dtype=np.int64)
            src = torch.as_tensor(padded, device=device)
            valid = src.ne(vocab - 1)
            logits = model(src, src_key_padding_mask=~valid)
            losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), src, reduction='none')
            if det['score'] == 'mean':
                result = (losses * valid).sum(1) / valid.sum(1)
            elif det['score'] == 'max':
                result = losses.masked_fill(~valid, -torch.inf).max(1).values
            elif det['score'] == 'top2':
                top = losses.masked_fill(~valid, -torch.inf).topk(2, dim=1).values
                result = torch.where(torch.isfinite(top), top, torch.zeros_like(top)).sum(1) / valid.sum(1).clamp(max=2)
            else:
                raise ValueError('Unknown full-quadruple scoring mode')
            values.extend(result.detach().cpu().numpy().astype(np.float64).tolist())
        return np.asarray(values, dtype=np.float64)
    field = {'action': 3, 'hour': 1, 'device': 2}[det['input_feature']]
    vocab = {'sp': 235, 'us': 269, 'fr': 223}[spec['dataset']]
    if det['scoring_batch_size'] == 64:
        return score(model, rows, vocab, device, field)[:, ['mean', 'max', 'top2'].index(det['score'])].astype(np.float64)
    # Match the original batch1, autograd-enabled scoring path (including rounding).
    model.eval()
    values = []
    for row in rows:
        src = torch.as_tensor(arrays([row], vocab, field), device=device)
        valid = src.ne(vocab - 1)
        logits = model(src, src_key_padding_mask=~valid)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab), src.reshape(-1), reduction='none')
        values.append(float((loss.reshape(-1, 10) * valid).sum() / valid.sum()))
    return np.asarray(values, dtype=np.float64)


def decide(values, spec, threshold=None):
    import numpy as np
    det = spec['detector']
    threshold = det['threshold'] if threshold is None else threshold
    margin = det.get('rtol', 0.) * abs(threshold) + det.get('atol', 0.)
    return ((values >= threshold) | (np.abs(values - threshold) <= margin)).astype(np.int64)


def metrics(labels, values, predictions):
    from rasr_research.evaluation.evaluate_mt_boundary import metrics_from_predictions
    return metrics_from_predictions(labels, values, predictions)


def test_rows(spec):
    import numpy as np
    normal = load(asset(spec, 'normal', True))
    attacks = load(asset(spec, 'attack', True))
    return normal + [r[0] for r in attacks], np.asarray([0] * len(normal) + [r[1] for r in attacks], dtype=np.int64)


def evaluate(args):
    import numpy as np
    import torch
    from baseline1 import setup_seed
    from rasr_research.evaluation.tune_detector import model_for, vocabulary_size
    if args.method == 'Gen_RaSR' and not args.run:
        raise ValueError('Gen_RaSR has no borrowed checkpoint; evaluate requires its own trained --run')
    if args.run:
        folder, saved, spec = run_spec(args.run)
        if not args.output and not args.limit and (folder / 'files.json').exists():
            raise ValueError('Run is sealed; use --output with a fresh file to reproduce without overwriting it')
        if saved['scenario'] != args.scenario:
            raise ValueError('Run and scenario differ')
        if saved.get('method','Gen_GCAD_RaSR')!=args.method:
            raise ValueError('Run and method differ')
        checkpoint = folder / 'detector/detector.pth'
        threshold = read(folder / 'detector/calibration.json')['threshold']
    else:
        spec = recipe(args.scenario,args.method)
        checkpoint = asset(spec, 'detector', True)
        threshold = spec['detector']['threshold']
    setup_seed(spec['seed'])
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    rows, labels = test_rows(spec)
    if args.limit:
        # A deterministic sample across normal and attack regions, not just first normals.
        indices = np.unique(np.linspace(0, len(rows) - 1, min(args.limit, len(rows)), dtype=int))
        rows, labels = [rows[i] for i in indices], labels[indices]
    else:
        indices = np.arange(len(rows))
    model = model_for(vocabulary_size(spec['dataset']), device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    values = scores(model, rows, spec, device)
    pred = decide(values, spec, threshold)
    result = dict(scenario=args.scenario, method=args.method, count=len(rows), device=str(device), threshold=threshold,
                  checkpoint_sha256=digest(checkpoint), generation_calls=0)
    if len(set(labels)) == 2:
        result['metrics'] = metrics(labels, values, pred)
    if not args.run and 'cached_scores' in spec['assets']:
        with np.load(asset(spec, 'cached_scores', True)) as saved:
            if not np.array_equal(labels, saved['labels'][indices]):
                raise ValueError('Test label/order mismatch')
            reference = saved['scores'][indices]
            result.update(max_abs_score_difference=float(np.max(np.abs(values-reference))),
                          cached_predictions_equal=bool(np.array_equal(pred, saved['predictions'][indices])),
                          score_arrays_close=bool(np.allclose(values, reference, rtol=2e-4, atol=2e-6)))
    if args.output:
        write(Path(args.output), result)
    if args.run and not args.limit and not args.output:
        np.savez_compressed(folder / 'detector/continuous_scores.npz', labels=labels, scores=values,
                            predictions=pred, threshold=np.asarray([threshold]))
        write(folder / 'result.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not args.run and 'score_arrays_close' in result and (not result['score_arrays_close'] or not result['cached_predictions_equal']):
        raise SystemExit('Restoration check differs; retain the report and inspect device/runtime. Nothing was retrained.')


def prepare(args):
    if args.method == 'Gen_RaSR' and args.reuse_responses:
        raise ValueError('Gen_RaSR requires new responses to its changed prompts; cannot reuse full-model responses')
    if args.method=='Gen_GCAD':
        if args.rerun_ssc or args.reuse_responses or args.augmentation_run:
            raise ValueError('Gen_GCAD preparation restores detector inputs only; no new generation is scheduled')
        spec=recipe(args.scenario,args.method)
        folder=run_folder(args.run)
        if folder.exists():
            raise ValueError('Choose an unused run name')
        for key in spec['assets']:
            asset(spec,key,True)
        folder.mkdir(parents=True)
        write(folder/'run.json',dict(scenario=args.scenario,method=args.method,seed=spec['seed'],
              recipe_sha256=digest(recipe_file(args.method)),selection='archived-detector-data',calls=0))
        print('Prepared archived Gen+GCAD detector inputs; no generation: '+str(folder))
        return
    spec = recipe(args.scenario,args.method)
    if args.reuse_responses and (args.rerun_ssc or args.augmentation_run):
        raise ValueError('Archived responses can only accompany the identical archived SSC prompts')
    overrides = {}
    if args.augmentation_run:
        base = run_folder(args.augmentation_run) / 'augmentation'
        manifest = read(base / 'manifest.json')
        if (manifest['dataset'], manifest['source_environment']) != (spec['dataset'], spec['source']):
            raise ValueError('Prepared augmentation belongs to another source scene')
        for key, name in [('originals','I.pkl'),('variants','B3_J.pkl'),('relations','relations.npz'),('parent_split','split.json')]:
            path = base / name
            if digest(path) != manifest['output_sha256'][name]:
                raise ValueError('Prepared augmentation hash mismatch')
            overrides[key] = dict(path=path.relative_to(ROOT).as_posix(), sha256=digest(path))
        spec['assets'].update(overrides)
    if overrides and not args.rerun_ssc:
        raise ValueError('New augmentation requires --rerun-ssc; existing prompts cannot represent a changed input')
    folder = run_folder(args.run)
    if folder.exists():
        raise ValueError('Run already exists; use its generate/postprocess/train commands, or choose another name')
    for key in spec['assets']:
        asset(spec, key, True)
    folder.mkdir(parents=True)
    frozen_recipe = {}
    if args.method == 'Gen_RaSR':
        write(folder / 'recipe.json', spec)
        frozen_recipe['recipe_snapshot'] = dict(path='recipe.json', sha256=digest(folder / 'recipe.json'))
    write(folder / 'run.json', dict(scenario=args.scenario, method=args.method, seed=spec['seed'], calls=spec['calls'],
        recipe_sha256=digest(recipe_file(args.method)), selection='rerun-ssc' if args.rerun_ssc else 'archived-ssc',
        generation_requires_explicit_opt_in=True, augmentation_assets=overrides, **frozen_recipe))
    if args.rerun_ssc:
        from rasr_research.pipeline.formal_experiment import queue
        templates = [dict(t, path=str(inside(ROOT, t['prompt'])), sha256=digest(inside(ROOT, t['prompt']))) for t in spec['templates']]
        ds = spec['dataset']
        protocol = {'datasets': {ds: dict(prepared_source=str(asset(spec, 'originals').parent),
            reference_config={'threshold': spec['compression_threshold']}, ssc_checkpoint=str(asset(spec, 'ssc')),
            ssc_checkpoint_sha256=spec['assets']['ssc']['sha256'], categories=templates,
            day_example_budget=spec['day_example_budget'], examples_per_run=sum(t['examples'] for t in templates))}}
        queue(SimpleNamespace(output=folder), protocol, ds, 'B3', seeds=[spec['seed']])
        source = folder / ds / ('seed-' + str(spec['seed'])) / 'B3/codex'
        shutil.move(str(source), str(folder / 'calls'))
    else:
        for index, t in enumerate(spec['templates']):
            call = folder / f'calls/call-{index:02d}'
            call.mkdir(parents=True)
            shutil.copy2(inside(ROOT, t['prompt']), call / 'prompt.txt')
            shutil.copy2(inside(ROOT, t['audit']), call / 'input_audit.json')
            write(call / 'request.json', dict(model=spec['model'], reasoning_effort=spec['reasoning_effort'],
                  prompt_sha256=digest(call / 'prompt.txt')))
            if args.reuse_responses:
                from rasr_research.pipeline.formal_experiment import verify_response_receipt
                archived = inside(ROOT, t['prompt']).parent
                verify_response_receipt(archived)
                for filename in ('response.txt', 'exit.json', 'stdout.txt', 'stderr.txt'):
                    if (archived / filename).exists():
                        shutil.copy2(archived / filename, call / filename)
                verify_response_receipt(call)
    if args.method == 'Gen_RaSR':
        changes = []
        for call in sorted((folder / 'calls').glob('call-*')):
            original = (call / 'prompt.txt').read_text(encoding='utf-8')
            changed, evidence = remove_gcad_prompt_guidance(original, spec.get('allow_absent_gcad_guidance', False))
            source_hash = digest(call / 'prompt.txt')
            (call / 'prompt.txt').write_text(changed, encoding='utf-8')
            current_hash = digest(call / 'prompt.txt')
            audit = read(call / 'input_audit.json')
            audit.update(method='Gen_RaSR', source_full_prompt_sha256=source_hash,
                         prompt_sha256=current_hash, gcad_prompt_removal=evidence)
            write(call / 'input_audit.json', audit)
            request = read(call / 'request.json')
            request.update(prompt_sha256=current_hash, method='Gen_RaSR')
            write(call / 'request.json', request)
            changes.append(dict(call=call.name, source_prompt_sha256=source_hash,
                                prompt_sha256=current_hash, **evidence))
        write(folder / 'ablation.json', dict(method='Gen_RaSR', scenario=args.scenario,
              reference_method='Gen_GCAD_RaSR', only_change='remove GCAD directional prompt guidance',
              reused_ssc_examples=not args.rerun_ssc, forced_origin_quota=None,
              reused_generated_responses=False, new_generation_calls=0, changes=changes))
    audits = [read(p / 'input_audit.json') for p in sorted((folder / 'calls').glob('call-*'))]
    write(folder / 'selection.json', dict(mode='I+J joint original SSC', forced_origin_quota=None,
        reused_archived_selection=not args.rerun_ssc, original_count=len(load(asset(spec, 'originals'))),
        augmentation_count=len(load(asset(spec, 'variants'))), calls=len(audits),
        actual_prompt_examples=sum(a['actual_examples'] for a in audits),
        actual_J_prompt_examples=sum(r['origin']=='J' for a in audits for r in a['records']), new_generation_calls=0))
    print('Prepared, PAUSED, no model calls: ' + str(folder))


def augment(args):
    spec = recipe(args.scenario)
    base = run_folder(args.run)
    if base.exists():
        raise ValueError('Choose an unused augmentation run name')
    from rasr_research.pipeline.prepare_b3_source import prepare as source_prepare
    source_prepare(ROOT, spec['dataset'], base/'augmentation', spec['source'],
                   raw_path=asset(spec,'source_raw',True), tss_path=asset(spec,'source_tss',True),
                   embeddings_path=asset(spec,'embeddings',True))
    print('Prepared C/T/S and B3_J with the existing algorithm, no generation/training: ' + str(base))


def generate(args):
    if not args.allow_generation or args.max_calls <= 0:
        raise ValueError('Requires --allow-generation and a positive --max-calls; no request made')
    folder, saved, spec = run_spec(args.run)
    if saved.get('method')=='Gen_GCAD':
        raise ValueError('This archived Gen_GCAD run is for train --archived-data; no generation queue')
    # Codex exec requires Git. A standalone ZIP has no .git; fail before any attempt.
    git = shutil.which('git')
    if git is None:
        raise ValueError('Install Git before generation; offline checks/training do not require it')
    check = subprocess.run([git, '-C', str(ROOT), 'rev-parse', '--is-inside-work-tree'],
                           capture_output=True, text=True, timeout=15)
    if check.returncode or check.stdout.strip() != 'true':
        raise ValueError('Standalone ZIP: run git init in the project root before generation. This does not upload anything; no request made.')
    from codex_backend import CodexClient
    calls = sorted((folder / 'calls').glob('call-*'))
    if len(calls) != spec['calls']:
        raise ValueError('Queue count differs from fixed scenario budget')
    pending = []
    for call in calls:
        request = read(call / 'request.json')
        if digest(call / 'prompt.txt') != request['prompt_sha256']:
            raise ValueError('Prompt changed after preparation')
        if (call / 'response.txt').exists():
            if not CodexClient.is_valid_response((call / 'response.txt').read_text(encoding='utf-8')):
                raise ValueError('Saved response invalid: ' + str(call))
            from rasr_research.pipeline.formal_experiment import verify_response_receipt
            verify_response_receipt(call)
            continue
        if (call / 'attempt.json').exists():
            raise ValueError('A previous attempt failed/interrupted; inspect it before authorizing another run: ' + str(call))
        pending.append(call)
    for call in pending[:args.max_calls]:
        client = CodexClient(model=spec['model'], reasoning_effort=spec['reasoning_effort'],
                             working_directory=folder, audit_directory=call)
        write(call / 'attempt.json', dict(model=spec['model'], prompt_sha256=digest(call / 'prompt.txt')))
        response = client.generate((call / 'prompt.txt').read_text(encoding='utf-8'))
        (call / 'response.txt').write_text(response, encoding='utf-8')
        print('Completed ' + call.name, flush=True)
    print('Stopped at explicit invocation budget; repeat command to process remaining unattempted calls.')


def postprocess(args):
    folder, saved, spec = run_spec(args.run)
    if saved.get('method')=='Gen_GCAD':
        raise ValueError('Use the already archived TOF data: train --archived-data')
    if (folder / 'tof.json').exists():
        raise ValueError('TOF already completed; existing result retained')
    from codex_backend import CodexClient
    from rasr_research.pipeline.formal_experiment import verify_response_receipt
    from extract import Extract
    from transnumber import Transnum
    from security_check import security_check
    import dictionary
    ds, target, threshold, label = spec['dataset'], spec['target'], spec['compression_threshold'], 'portable-B3-s2024'
    runtime = folder / 'runtime'
    target_path = runtime / f'IoT_data/{ds}/{target}'
    target_path.mkdir(parents=True, exist_ok=True)
    (runtime / f'filter_data/{ds}/{target}').mkdir(parents=True, exist_ok=True)
    categories = []
    for index, item in enumerate(spec['templates']):
        call = folder / f'calls/call-{index:02d}'
        verify_response_receipt(call)
        if digest(call / 'prompt.txt') != read(call / 'request.json')['prompt_sha256']:
            raise ValueError('Prompt changed')
        response = (call / 'response.txt').read_text(encoding='utf-8')
        CodexClient.parse_sequence_block(response)
        category = item['category']
        categories.append(category)
        dump(target_path / f'{ds}_{target}_generation_day_{category}_SPPC_th={threshold}_{label}.pkl', response)
    maps = [dictionary.dayofweek_dict, dictionary.hour_dict, getattr(dictionary, ds+'_devices_dict'), getattr(dictionary, ds+'_actions')]
    with (folder / 'tof.log').open('w', encoding='utf-8') as log, redirect_stdout(log), cwd(runtime):
        Extract(ds, target, threshold, 'SPPC', label, categories)
        Transnum(ds, target, threshold, 'SPPC', label, categories, maps)
        if not args.convert_only:
            tof = security_check(ds, target, threshold, 'SPPC', label, seed=spec['seed'], keep_intermediates=True)
    raw = runtime / f'filter_data/{ds}/{target}/{ds}_{target}_generation_SPPC_th={threshold}_{label}_seq.pkl'
    from rasr_research.pipeline.formal_experiment import numeric_sequence
    rows, lineage = load(raw), []
    final_rows = [] if args.convert_only else load(runtime / tof['output_path'])
    final_counts = Counter(tuple(r) for r in final_rows)
    converted = []
    for index, item in enumerate(spec['templates']):
        call = folder / f'calls/call-{index:02d}'
        audit = read(call / 'input_audit.json')
        response = (call / 'response.txt').read_text(encoding='utf-8')
        values = [numeric_sequence(r, maps) for r in CodexClient.parse_sequence_block(response)]
        converted.extend(r for r in values if r)
        lineage.append(dict(call=call.name, category=item['category'], prompt_sha256=digest(call/'prompt.txt'),
            actual_examples=audit['actual_examples'], J_ids=[r['id'] for r in audit['records'] if r['origin']=='J'],
            response_sha256=digest(call/'response.txt'), numeric_rows=values,
            matching_TOF_copies=[final_counts[tuple(r)] for r in values]))
    if converted != rows:
        raise ValueError('Response conversion evidence differs from original Transnum output')
    write(folder/'lineage.json', dict(calls=lineage, raw_count=len(rows), tof_count=len(final_rows), convert_only=args.convert_only))
    if args.convert_only:
        matches = rows == load(asset(spec, 'raw_generated', True)) if 'raw_generated' in spec['assets'] else None
        write(folder/'conversion.json', dict(raw_count=len(rows), archived_raw_rows_equal=matches,
              generation_calls=0, training_runs=0))
        print('Conversion completed without TOF/training: ' + str(raw))
        return
    final = runtime / tof['output_path']
    write(folder / 'tof.json', dict(tof, data=final.relative_to(folder).as_posix(), sha256=digest(final)))
    print('TOF completed: ' + str(final))


def calibration_rows(spec, training, validation):
    """Resolve normal-only calibration, including the archived source split."""
    det = spec['detector']
    if det.get('calibration_source') == 'generated_pool':
        # A small random holdout can omit an otherwise observed normal time slot.
        # This explicit option reuses only this run's generated normal rows;
        # training remains unchanged and no real target-test rows are included.
        return list(training) + list(validation)
    if det['split'] != 'all':
        if det['calibration_views']:
            from rasr_research.evaluation.tune_detector import normal_views
            return normal_views(validation)
        return validation
    if det.get('calibration_source') == 'training':
        return training
    records = load(asset(spec, 'originals', True))
    if det.get('calibration_source') == 'source_validation':
        split = read(asset(spec, 'parent_split', True))
        ids = set(split['validation_ids'])
        train_ids = set(split['train_ids'])
        if not ids or ids & train_ids or len(ids) != len(split['validation_ids']):
            raise ValueError('Invalid source calibration split')
        selected = [r for r in records if r['id'] in ids]
        if len(selected) != len(ids) or len({r['id'] for r in selected}) != len(ids):
            raise ValueError('Source calibration IDs do not match original records')
        return [r['row'] for r in selected]
    return [r['row'] for r in records]


def train(args):
    folder, saved, spec = run_spec(args.run)
    if saved.get('method') == 'Gen_RaSR' and args.archived_data:
        raise ValueError('Gen_RaSR must train on its own generated/TOF data, not full-model archived data')
    out = folder / 'detector'
    if out.exists():
        raise ValueError('Detector directory already exists; partial/completed training is never silently overwritten')
    import numpy as np
    import torch
    import baseline1
    from rasr_research.evaluation.tune_detector import coverage_split, normal_views, model_for, vocabulary_size, train_epochs
    if args.archived_data:
        path = asset(spec, 'tof_generated', True)
    else:
        tof = read(folder / 'tof.json')
        path = inside(folder, tof['data'])
        if digest(path) != tof['sha256']:
            raise ValueError('TOF data changed')
    rows = load(path)
    det, seed = spec['detector'], spec['seed']
    out.mkdir()
    if 'saved_training' in spec['assets'] and args.archived_data:
        training=load(asset(spec,'saved_training',True))
        validation=load(asset(spec,'saved_validation',True))
    elif det['split'] == 'random80':
        training, validation = baseline1.split_random(path, out/'train.pkl', out/'validation.pkl', seed=seed)
    elif det['split'] == 'coverage':
        field = {'action':3, 'hour':1, 'device':2, 'full_quadruple':3}[det['input_feature']]
        training, validation = coverage_split(rows, seed, feature_index=field)
    else:
        training, validation = rows, []
    dump(out/'train.pkl', training)
    dump(out/'validation.pkl', validation)
    baseline1.setup_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vocab = vocabulary_size(spec['dataset'])
    field = {'action':3, 'hour':1, 'device':2, 'full_quadruple':3}[det['input_feature']]
    with (out/'train.log').open('w', encoding='utf-8') as log:
        if det['input_feature'] == 'full_quadruple':
            model = model_for(vocab, device)
            optimizer = torch.optim.Adam(model.parameters(), lr=det['learning_rate'], weight_decay=det['weight_decay'])
            loader = baseline1.make_data(spec['target'], vocab, out/'train.pkl',
                                        batch_size=det['batch_size'], input_view='full_quadruple')
            scheme = det.get('batch_scheme', 'ordered')
            if scheme == 'balanced_shuffled':
                import math
                from torch.utils.data import DataLoader
                from rasr_research.evaluation.tune_mt_stability import BalancedBatches
                loader = DataLoader(loader.dataset, batch_sampler=BalancedBatches(
                    len(training), math.ceil(len(training)/det['batch_size']), seed, True))
            elif scheme != 'ordered':
                raise ValueError('Unknown full-quadruple batch scheme')
            criterion = torch.nn.CrossEntropyLoss(reduction='none')
            for epoch in range(det['epochs']):
                model.train()
                losses = []
                for src, padding, valid in loader:
                    src, padding, valid = src.to(device), padding.to(device), valid.to(device)
                    logits = model(src, src_key_padding_mask=padding)
                    element = criterion(logits.reshape(-1, vocab), src.long().reshape(-1))
                    loss = (element.reshape(-1, 40)*valid).sum()/valid.sum()
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                    losses.append(float(loss))
                log.write(json.dumps(dict(epoch=epoch+1, loss=float(np.mean(losses))))+'\n')
                log.flush()
            torch.save(model.state_dict(), out/'detector.pth')
        elif det['split'] != 'coverage':
            # Preserve original DataLoader RNG behavior, including its per-epoch base seed.
            with redirect_stdout(log):
                baseline1.train(spec['target'], vocab, det['epochs'], out/'train.pkl', out/'detector.pth', 10)
            model = model_for(vocab, device)
            model.load_state_dict(torch.load(out/'detector.pth', map_location=device))
        else:
            model = model_for(vocab, device)
            optimizer = torch.optim.Adam(model.parameters(), lr=det['learning_rate'], weight_decay=det['weight_decay'])
            for epoch, loss in train_epochs(model, training, vocab, device, optimizer, 0, det['epochs'], seed, field):
                log.write(json.dumps(dict(epoch=epoch, loss=loss))+'\n')
                log.flush()
            torch.save(model.state_dict(), out/'detector.pth')
    calibration = calibration_rows(spec, training, validation)
    values = scores(model, calibration, spec, device)
    threshold = float(np.percentile(values, det['percentile']))
    np.savez_compressed(out/'validation_scores.npz', scores=values, threshold=np.asarray([threshold]))
    write(out/'calibration.json', dict(threshold=threshold, parameters=det, train_count=len(training),
        validation_count=len(validation), calibration_count=len(calibration), input_sha256=digest(path),
        checkpoint_sha256=digest(out/'detector.pth'), target_test_read=False))
    method_flag=' --method '+saved['method'] if saved.get('method','Gen_GCAD_RaSR')!='Gen_GCAD_RaSR' else ''
    print('Training/calibration completed; evaluate separately: python smartgen.py evaluate'+method_flag+' --scenario '+saved['scenario']+' --run '+args.run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    sub.add_parser('status', help='List existing results and required assets; no ML import')
    sub.add_parser('doctor', help='Inspect the installed runtime; never install/download/login')
    p = sub.add_parser('verify', help='Check source, model and prompt hashes')
    p.add_argument('--full', action='store_true')
    p = sub.add_parser('restore', help='Safely extract a trusted release alongside matching code')
    p.add_argument('--archive', required=True)
    p.add_argument('--sha256', required=True)
    p = sub.add_parser('restore-set', help='Restore both complementary ZIP files from release.json')
    p.add_argument('--metadata', required=True)
    p.add_argument('--directory', required=True, help='Directory containing both downloaded ZIP files')
    scenarios = sorted(read(ROOT/'configs/portable.json')['scenarios']) if (ROOT/'configs/portable.json').exists() else None
    p = sub.add_parser('evaluate', help='Forward existing weights; no training or generation')
    p.add_argument('--scenario', choices=sorted(set(scenarios or [])|{'FR-MT'}), required=True)
    p.add_argument('--method', choices=['Gen_GCAD','Gen_GCAD_RaSR','Gen_RaSR'], default='Gen_GCAD_RaSR')
    p.add_argument('--device', choices=['cpu','cuda'])
    p.add_argument('--limit', type=int, default=0, help='0=all; >0=evenly sampled restoration smoke check')
    p.add_argument('--output')
    p.add_argument('--run', help='Evaluate this new run instead of frozen formal checkpoint')
    p = sub.add_parser('prepare', help='Create a paused B3 run; default reuses selected SSC prompts')
    p.add_argument('--scenario', choices=sorted(set(scenarios or [])|{'FR-MT'}), required=True)
    p.add_argument('--method', choices=['Gen_GCAD','Gen_GCAD_RaSR','Gen_RaSR'], default='Gen_GCAD_RaSR')
    p.add_argument('--run', required=True)
    p.add_argument('--rerun-ssc', action='store_true', help='Recompute original joint I+J SSC; no generation calls')
    p.add_argument('--augmentation-run', help='Use the source-only output from augment instead of frozen I/J')
    p.add_argument('--reuse-responses', action='store_true', help='Also restore completed real archived responses; no calls')
    p = sub.add_parser('augment', help='Rebuild C/T/S and insert/replace variants using the existing source-only algorithm')
    p.add_argument('--scenario', choices=scenarios, required=True)
    p.add_argument('--run', required=True)
    for name, help_text in [('generate','Explicitly spend a bounded generation budget'),('postprocess','Convert real responses and run unchanged TOF'),('train','Fit the existing detector with the saved scenario parameters')]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument('--run', required=True)
        if name == 'generate':
            p.add_argument('--allow-generation', action='store_true')
            p.add_argument('--max-calls', type=int, required=True)
        if name == 'train':
            p.add_argument('--archived-data', action='store_true', help='Reuse archived final generated data; no Codex/TOF calls')
        if name == 'postprocess':
            p.add_argument('--convert-only', action='store_true', help='Only parse/convert existing responses; no TOF training')
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return
    if getattr(args, 'limit', 0) < 0:
        parser.error('--limit must be nonnegative')
    try:
        globals()[args.command.replace('-','_')](args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        parser.exit(2, str(exc)+'\n')


if __name__ == '__main__':
    main()
