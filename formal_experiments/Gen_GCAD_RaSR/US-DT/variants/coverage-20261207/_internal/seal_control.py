"""Verify and seal this repair without replacing any original formal result."""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import portable_project as p
import numpy as np

OUT = Path(__file__).resolve().parent
if (OUT/'seal.json').exists() or (OUT/'files.json').exists():
    raise ValueError('Preserve the existing seal')

for record in p.read(OUT/'confirmation-lock.json')['files']:
    assert p.digest(p.inside(ROOT, record['path'])) == record['sha256']
old_files = p.read(OUT/'formal-before.json')['files']
for record in old_files:
    assert p.digest(p.inside(ROOT, record['path'])) == record['sha256']
result = p.read(OUT/'result.json')
with np.load(OUT/'continuous_scores.npz') as scores:
    assert np.array_equal(scores['predictions'], (scores['scores'] >= result['threshold']).astype(np.int64))
    assert p.metrics(scores['labels'], scores['scores'], scores['predictions']) == result['metrics']
    test_count = len(scores['labels'])
with np.load(OUT/'validation_scores.npz') as scores:
    assert float(np.percentile(scores['scores'], 93)) == result['threshold']
replay = p.read(OUT/'replay.json')
assert replay['independent_forward_metrics_match'] and replay['cached_predictions_equal']
suites = ET.parse(OUT/'tests.xml').getroot().findall('testsuite')
assert sum(int(s.attrib.get(k, 0)) for s in suites for k in ['errors', 'failures', 'skipped']) == 0
verification = p.read(OUT/'verification.json')
assert verification['verified'] and verification['full']
files = [dict(path=x.relative_to(OUT).as_posix(), bytes=x.stat().st_size, sha256=p.digest(x))
         for x in sorted(OUT.rglob('*')) if x.is_file() and '__pycache__' not in x.parts]
p.write(OUT/'files.json', dict(files=files))
receipt = dict(scenario='US-DT', method='Gen+GCAD+RaSR', variant='normal-coverage-split',
    metrics=result['metrics'], threshold=result['threshold'], own_existing_TOF_rows=68,
    generation_calls=0, training_runs=1, target_confirmations=1, independent_forward_replays=1,
    original_formal_files_verified=len(old_files), original_formal_files_changed=False,
    tests_passed=sum(int(s.attrib['tests']) for s in suites), full_asset_checks=verification['checks'],
    parameter_selection_on_target_test=False, registered_as_formal=False, github_uploaded=False,
    sealed_files=len(files), sealed_bytes=sum(x['bytes'] for x in files), test_count=test_count)
p.write(OUT/'seal.json', receipt)
print(receipt, flush=True)
