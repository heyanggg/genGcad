"""Portable safety and orchestration. Never contact a generator."""
import importlib.util
from pathlib import Path
import sys
import zipfile
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import portable_project as portable


@pytest.mark.parametrize('path', ['../escape', '/tmp/out', 'C:/out', '..\\out', 'a/../../out'])
def test_relative_paths_reject_traversal(tmp_path, path):
    with pytest.raises(ValueError):
        portable.inside(tmp_path, path)


@pytest.mark.parametrize('name', ['../bad', 'a/b', '', 'a b', 'C:bad'])
def test_run_names_are_bounded(name):
    with pytest.raises(ValueError):
        portable.run_folder(name)


def test_recipe_uses_relative_paths_and_nine_selected_groups():
    saved = portable.read(ROOT/'configs/portable.json')['scenarios']
    assert set(saved) == {dataset+'-'+task for dataset in ('SP','US','FR') for task in ('ST','DT','MT')}
    shared_fr_source = portable.recipe('FR-MT','Gen_GCAD')['assets']
    for scenario, spec in saved.items():
        assert len(spec['templates']) == spec['calls']
        assert sum(spec['day_example_budget'].values()) == sum(t['examples'] for t in spec['templates'])
        for key, value in spec['assets'].items():
            path = portable.inside(ROOT, value['path'])
            assert 'legacy_code' not in path.parts
            if 'Gen_GCAD' in path.parts:
                # FR-MT deliberately reuses identical real source snapshots,
                # never a different method's detector or generated examples.
                assert scenario == 'FR-MT' and key in ('source_raw','source_tss')
                assert value == shared_fr_source[key]
            assert len(value['sha256']) == 64
    assert saved['FR-MT']['calls'] == 9
    assert 'Gen_GCAD_RaSR/FR-MT/models/detector/' in saved['FR-MT']['assets']['detector']['path']
    assert saved['US-MT']['detector']['threshold'] == .00041845624218694866
    assert 'selected-scores' in saved['US-MT']['assets']['cached_scores']['path']


def test_generation_requires_opt_in_before_reading_run():
    with pytest.raises(ValueError, match='no request made'):
        portable.generate(SimpleNamespace(allow_generation=False, max_calls=1, run='absent'))


def test_generation_without_git_stops_before_any_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(portable, 'run_spec', lambda name: (tmp_path, {}, {}))
    monkeypatch.setattr(portable.shutil, 'which', lambda name: None)
    with pytest.raises(ValueError, match='Install Git'):
        portable.generate(SimpleNamespace(allow_generation=True, max_calls=1, run='unused'))
    assert not list(tmp_path.iterdir())


def test_empty_command_only_prints_help(capsys):
    portable.main([])
    assert 'usage:' in capsys.readouterr().out


def test_restore_preflights_all_conflicts(tmp_path, monkeypatch):
    root = tmp_path/'destination'; root.mkdir()
    (root/'existing.txt').write_text('keep')
    archive = tmp_path/'test.zip'
    with zipfile.ZipFile(archive,'w') as bundle:
        bundle.writestr('new.txt','new')
        bundle.writestr('existing.txt','changed')
    monkeypatch.setattr(portable, 'ROOT', root)
    with pytest.raises(ValueError, match='Existing file differs'):
        portable.restore(SimpleNamespace(archive=archive, sha256=portable.digest(archive)))
    assert not (root/'new.txt').exists()
    assert (root/'existing.txt').read_text() == 'keep'


def test_restore_blocks_zip_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(portable, 'ROOT', tmp_path/'project')
    archive = tmp_path/'bad.zip'
    with zipfile.ZipFile(archive,'w') as bundle:
        bundle.writestr('../escape.txt','bad')
    with pytest.raises(ValueError):
        portable.restore(SimpleNamespace(archive=archive,sha256=portable.digest(archive)))
    assert not (tmp_path/'escape.txt').exists()


def test_release_excludes_unused_augmentation():
    spec = importlib.util.spec_from_file_location('portable_organizer', ROOT/'tools/organize_formal.py')
    organizer = importlib.util.module_from_spec(spec); spec.loader.exec_module(organizer)
    for name in ['B1_J.pkl','B2_J.pkl','B2_J_unmatched.pkl','B3_J_unmatched.pkl','ssc/model.pth']:
        assert not organizer.upload_allowed('datasets/augmentation/SP-ST/'+name)
    for name in ['I.pkl','B3_J.pkl','relations.npz','split.json','manifest.json']:
        assert organizer.upload_allowed('datasets/augmentation/SP-ST/'+name)


def test_nine_gen_gcad_recipes_include_their_models_and_final_data():
    saved=portable.read(ROOT/'configs/gen_gcad.json')['scenarios']
    assert set(saved)=={d+'-'+t for d in ('SP','US','FR') for t in ('ST','DT','MT')}
    for spec in saved.values():
        for key in ('detector','ssc','tof_model','tof_generated','normal','attack'):
            item=spec['assets'][key]
            assert len(item['sha256'])==64
            assert portable.inside(ROOT,item['path']).is_file()
    assert portable.recipe('FR-MT','Gen_GCAD')['method']=='Gen_GCAD'


def test_restore_set_checks_second_archive_before_writing_first(tmp_path,monkeypatch):
    root=tmp_path/'project';root.mkdir()
    (root/'keep.txt').write_text('keep')
    for filename,member,body in [('core.zip','new.txt','new'),('supp.zip','keep.txt','changed')]:
        with zipfile.ZipFile(tmp_path/filename,'w') as archive:
            archive.writestr(member,body)
    metadata=tmp_path/'release.json'
    portable.write(metadata,dict(archives=[dict(archive=n,sha256=portable.digest(tmp_path/n)) for n in ('core.zip','supp.zip')]))
    monkeypatch.setattr(portable,'ROOT',root)
    with pytest.raises(ValueError,match='Existing file differs'):
        portable.restore_set(SimpleNamespace(metadata=metadata,directory=tmp_path))
    assert not (root/'new.txt').exists()
