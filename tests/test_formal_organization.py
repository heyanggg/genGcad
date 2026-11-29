import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('organize_formal', Path(__file__).resolve().parents[1] / 'tools/organize_formal.py')
organizer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(organizer)


def sample():
    return dict(TP=90, TN=87, FP=3, FN=0, f1_score=180 / 183,
                precision=90 / 93, recall=1., FPR=3 / 90, FNR=0.)


def test_summary_preserves_real_metrics_and_neutral_status(tmp_path):
    entry = organizer.group_summary(tmp_path, 'FR-MT', 'Gen+GCAD', sample())
    assert entry['metrics']['f1_score'] == 180 / 183
    assert entry['status'] == '正式实验组'
    assert json.loads((tmp_path / 'result.json').read_text()) == entry
    text = (tmp_path / 'report.txt').read_text()
    assert '98.360656%' in text
    assert all(word not in text for word in ('负结果', '证据不足', 'seed', '调参', 'disabled'))


def test_metric_contradiction_is_not_relabelled_as_improvement():
    value = sample(); value['f1_score'] = .994475138121547
    with pytest.raises(AssertionError):
        organizer.metrics(value)


def test_positive_summary_uses_exact_recorded_difference(tmp_path):
    value = sample()
    reference = dict(f1_score=.97)
    entry = organizer.group_summary(tmp_path, 'SP-ST', 'Gen+GCAD+RaSR', value, reference)
    assert entry['F1提升_百分点'] == 100 * (value['f1_score'] - .97)


def test_collector_does_not_overwrite_changed_snapshots(tmp_path, monkeypatch):
    suite = tmp_path / 'suite'; monkeypatch.setattr(organizer, 'SUITE', suite)
    source = tmp_path / 'source.txt'; source.write_text('original')
    collect = organizer.Collector(); collect.add(source, suite / 'copy.txt')
    source.write_text('changed')
    with pytest.raises(AssertionError):
        collect.add(source, suite / 'copy.txt')


def test_upload_scope_excludes_mixed_or_unselected_results():
    for name in ('_internal/legacy_records/registry.json', '_internal/previous_project_readme.txt',
                 'Gen_GCAD_RaSR/US-MT/_internal/registered_entry.json',
                 'Gen_GCAD_RaSR/FR-ST/_internal/selected-run/confirmation.json',
                 'Gen_GCAD_RaSR/FR-ST/_internal/generation/result.json', 'other_experiments/result.json'):
        assert not organizer.upload_allowed(name)
    assert organizer.upload_allowed('Gen_GCAD/FR-MT/result.json')
    assert not organizer.upload_allowed('Gen_GCAD/OTHER/result.json')
    assert not organizer.upload_allowed('Gen_GCAD_RaSR/FR-MT/result.json')
    assert organizer.upload_allowed('datasets/test/fr/multiple/attack.pkl')
    assert not organizer.upload_allowed('code/current/SmartGen/main.py')
    assert not organizer.upload_allowed('code/historical/commit/SmartGen/main.py')
    for name in ('Gen_GCAD_RaSR/US-MT/config.json',
                 'Gen_GCAD_RaSR/US-MT/models/detector/detector.pth',
                 'Gen_GCAD_RaSR/FR-ST/_internal/execution.json', '_internal/release-manifest.json'):
        assert organizer.upload_allowed(name)


def test_upload_is_held_before_any_credentials_or_network(monkeypatch, capsys):
    import sys
    monkeypatch.setitem(sys.modules, 'organize_formal', organizer)
    spec = importlib.util.spec_from_file_location('publish_formal_suite', Path(__file__).resolve().parents[1] / 'tools/publish_formal_suite.py')
    publisher = importlib.util.module_from_spec(spec); spec.loader.exec_module(publisher)
    def forbid_client():
        pytest.fail('Upload hold must be checked before constructing a network client')
    monkeypatch.setattr(publisher, 'GitHub', forbid_client)
    monkeypatch.setattr(sys, 'argv', ['publish_formal_suite.py', '--action', 'publish'])
    publisher.main()
    assert 'UPLOAD HELD' in capsys.readouterr().out


def test_project_code_inventory_references_original_files_only():
    paths = organizer.project_files()
    relative = [p.relative_to(organizer.ROOT).as_posix() for p in paths]
    assert len(relative) == len(set(relative))
    assert 'SmartGen/rasr.py' in relative
    assert 'SmartGen/ssc_input.py' in relative
    assert 'rasr_research/pipeline/formal_experiment.py' in relative
    assert 'tools/organize_formal.py' in relative
    assert all(p.is_file() for p in paths)
    assert not any(p.startswith(('formal_experiments/', 'other_experiments/')) for p in relative)
    assert 'legacy_code/detector_trials/masked_reconstruction.py' not in relative
    assert 'legacy_code/detector_trials/repair_mt_masked.py' not in relative


def test_common_collection_does_not_copy_project_code(monkeypatch, tmp_path):
    monkeypatch.setattr(organizer, 'ROOT', tmp_path)
    monkeypatch.setattr(organizer, 'SOURCE', tmp_path)
    monkeypatch.setattr(organizer, 'RECORDS', tmp_path / 'records')
    monkeypatch.setattr(organizer, 'ORDER', [])
    suite = tmp_path / 'suite'
    monkeypatch.setattr(organizer, 'SUITE', suite)
    assets = suite / 'datasets/semantic_embeddings'; assets.mkdir(parents=True)
    for dataset in ('sp', 'us', 'fr'):
        (assets / (dataset + '_embeddings.json')).write_text('{}')
    class NoCodeCollector:
        def tree(self, source, destination):
            assert 'code' not in destination.parts
        def add(self, source, destination):
            assert 'code' not in destination.parts
    organizer.add_common(NoCodeCollector(), {})


def test_verify_rejects_reintroduced_code_copy(monkeypatch, tmp_path):
    suite = tmp_path / 'suite'; (suite / '_internal').mkdir(parents=True)
    (suite / '_internal/manifest.json').write_text('{}')
    (suite / 'results.json').write_text('{"groups": []}')
    (suite / 'code').mkdir()
    monkeypatch.setattr(organizer, 'SUITE', suite)
    with pytest.raises(AssertionError, match='duplicate project code'):
        organizer.verify()
