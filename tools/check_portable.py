"""Offline acceptance in a freshly extracted release. No training/generation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rerun-ssc', action='store_true')
    parser.add_argument('--archive', type=Path, nargs='+', required=True, help='Both exact archives extracted into --project')
    parser.add_argument('--metadata',type=Path,required=True)
    args = parser.parse_args()
    if not args.project.is_absolute():
        parser.error('--project must be an explicit absolute isolated directory')
    root = args.project.resolve()
    import hashlib
    metadata=json.loads(args.metadata.read_text())
    paths={p.name:p for p in args.archive}
    assert set(paths)=={r['archive'] for r in metadata['archives']}
    for item in metadata['archives']:
        h=hashlib.sha256()
        with paths[item['archive']].open('rb') as handle:
            for chunk in iter(lambda:handle.read(1024*1024),b''):
                h.update(chunk)
        assert h.hexdigest()==item['sha256'] and paths[item['archive']].stat().st_size==item['bytes']
    bundle_set_sha256=hashlib.sha256(json.dumps(metadata['archives'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert bundle_set_sha256==metadata['bundle_set_sha256']
    recipes = json.loads((root/'configs/portable.json').read_text())['scenarios']
    records = []
    evidence = {}
    commands = [['status'], ['doctor'], ['verify', '--full']]
    for scenario in sorted(recipes):
        commands += [['evaluate', '--scenario', scenario, '--limit', '32', '--output',
                      str(root/'runs/acceptance'/f'{scenario}.json')],
                     ['prepare', '--scenario', scenario, '--run', 'acceptance-'+scenario, '--reuse-responses']]
    baseline=json.loads((root/'configs/gen_gcad.json').read_text())['scenarios']
    for scenario in sorted(baseline):
        commands += [['evaluate','--method','Gen_GCAD','--scenario',scenario,'--limit','32','--output',
                      str(root/'runs/acceptance'/f'Gen_GCAD-{scenario}.json')],
                     ['prepare','--method','Gen_GCAD','--scenario',scenario,'--run','acceptance-base-'+scenario]]
    commands.append(['postprocess', '--run', 'acceptance-FR-DT', '--convert-only'])
    if args.rerun_ssc:
        commands.append(['augment','--scenario','FR-DT','--run','acceptance-augmentation'])
        commands.append(['prepare','--scenario','FR-DT','--run','acceptance-fresh-ssc','--rerun-ssc'])
    commands.append(['verify','--full'])
    for command in commands:
        started = time.time()
        completed = subprocess.run([sys.executable, str(root/'smartgen.py')] + command,
            cwd=root, capture_output=True, text=True, encoding='utf-8', timeout=1800)
        records.append(dict(command=command, returncode=completed.returncode, seconds=round(time.time()-started,2),
                            stdout=completed.stdout, stderr=completed.stderr))
        if completed.returncode == 0 and command[0] == 'postprocess':
            conversion = json.loads((root/'runs/acceptance-FR-DT/conversion.json').read_text())
            evidence['conversion'] = conversion
            if conversion['archived_raw_rows_equal'] is not True:
                raise ValueError('Converted real responses differ from the frozen numeric archive')
        if completed.returncode == 0 and command[0] == 'augment':
            rebuilt = json.loads((root/'runs/acceptance-augmentation/augmentation/manifest.json').read_text())
            pairs = [('originals','I.pkl'),('variants','B3_J.pkl'),('parent_split','split.json')]
            equal = {k:rebuilt['output_sha256'][v]==recipes['FR-DT']['assets'][k]['sha256'] for k,v in pairs}
            evidence['rebuilt_augmentation'] = equal
            if not all(equal.values()):
                raise ValueError('Source-only rebuild differs from current frozen I/J/split')
        if completed.returncode == 0 and command[0] == 'prepare' and '--rerun-ssc' in command:
            selection = json.loads((root/'runs/acceptance-fresh-ssc/selection.json').read_text())
            evidence['fresh_ssc'] = selection
        result = dict(verified=len(records)==len(commands) and all(r['returncode']==0 for r in records), project=str(root),
            interpreter=sys.executable, generation_calls=0, training_runs=0,
            bundle_set_sha256=bundle_set_sha256, formal_groups=17,
            evidence=evidence,
            tests=records, completed_commands=len(records), planned_commands=len(commands))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
        print(json.dumps(dict(command=command[:6], returncode=completed.returncode,
                              seconds=records[-1]['seconds'])), flush=True)
        if completed.returncode:
            print(completed.stdout + completed.stderr, flush=True)
            raise SystemExit(completed.returncode)
    print('OFFLINE RESTORATION VERIFIED: ' + str(args.output), flush=True)


if __name__ == '__main__':
    main()
