"""Selection and naming changes must not mutate historical experiment assets."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def selected(method, scenario):
    rows = read('formal_experiments/current_results.json')['groups']
    return next(row for row in rows if (row['method_id'], row['scenario']) == (method, scenario))


def test_27_unique_choices_match_their_own_records():
    index = read('formal_experiments/current_results.json')
    rows = index['groups']
    assert index['formal_group_count'] == len(rows) == 27
    assert len({(row['method_id'], row['scenario']) for row in rows}) == 27
    assert not index['original_SmartGen_included_in_count']
    for method in ('Gen_GCAD', 'Gen_RaSR', 'Gen_GCAD_RaSR'):
        assert sum(row['method_id'] == method for row in rows) == 9
    for row in rows:
        for field in ('result', 'config', 'report', 'source_result'):
            assert (ROOT / row[field]).is_file(), row[field]
        assert row['metrics'] == read(row['source_result'])['metrics']
        assert row['metrics'] == read(row['result'])['metrics']
        assert digest(row['source_result']) == row['source_result_sha256']
        assert row['paper_scenario'] == row['scenario'].replace('-DT', '-TT').replace('-MT', '-NT')


def test_fr_mt_only_current_gcad_choice_is_p85_and_keeps_own_assets():
    row = selected('Gen_GCAD', 'FR-MT')
    assert row['metrics']['f1_score'] == .9782608695652174
    assert row['source_result'].endswith('variants/p85/result.json')
    actual, source = read(row['config']), read('formal_experiments/Gen_GCAD/FR-MT/variants/p85/config.json')
    assert actual['detector'] == source['detector']
    assert actual['assets'] == source['assets']
    assert actual['detector']['threshold'] == 3.505328932078554e-05
    assert read(row['result'])['status'] == '正式实验组'
    for field in ('result', 'config', 'report'):
        assert '备用' not in (ROOT / row[field]).read_text(encoding='utf-8')
    assert read('formal_experiments/Gen_GCAD/FR-MT/result.json')['metrics']['f1_score'] == .994475138121547


def test_other_explicit_human_selections_remain_distinct():
    assert selected('Gen_GCAD_RaSR', 'US-DT')['metrics']['f1_score'] == .9965665236051502
    assert selected('Gen_RaSR', 'FR-ST')['metrics']['f1_score'] == .9617486338797814
    assert selected('Gen_GCAD_RaSR', 'FR-ST')['metrics']['f1_score'] == .9887640449438202
    assert read('formal_experiments/Gen_GCAD_RaSR/US-DT/result.json')['metrics']['f1_score'] == .9230055658627088


def test_tables_and_current_prompt_use_current_values_and_paper_aliases():
    rows = read('formal_experiments/current_results.json')['groups']
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    guide = (ROOT / 'docs/CURRENT_RESULTS.md').read_text(encoding='utf-8')
    for scenario in sorted({row['scenario'] for row in rows}):
        choices = [row for row in rows if row['scenario'] == scenario]
        cells = ' | '.join('{:.6f}%'.format(row['metrics']['f1_score'] * 100) for row in choices)
        assert '| ' + scenario + ' | ' + cells + ' |' in readme
        assert '| ' + scenario + ' | ' + choices[0]['paper_scenario'] + ' | ' + cells + ' |' in guide
    prompt = (ROOT / 'docs/PROJECT_CONVENTIONS.md').read_text(encoding='utf-8')
    assert '27个所选正式实验组合' in prompt and '97.8260869565%' in prompt
    assert 'DT→TT' in prompt and 'MT→NT' in prompt


def test_current_selection_metadata_does_not_repack_base_archives():
    root = read('release.json')
    assert root['groups'] == 18 and len(root['archives']) == 3
    assert root['current_formal_group_count'] == 27
    receipt = read('formal_experiments/_internal/FR-MT-parameter-publication.json')
    current = read('formal_experiments/current/Gen_GCAD/FR-MT/release.json')['archives'][0]
    assert current['sha256'] == receipt['archive']['sha256']
    assert current['bytes'] == 12785
    source = read('formal_experiments/current/Gen_GCAD/FR-MT/_internal/source.json')
    for row in source['source_files']:
        assert digest(row['path']) == row['sha256']
    rules = {row['path']: row for row in root['repository_file_updates']}
    for path in ('README.md', 'docs/PAPER_WRITING_GUIDE.md', 'docs/MIGRATION.md', 'project_directory.txt'):
        assert rules[path]['sha256'] == digest(path)
