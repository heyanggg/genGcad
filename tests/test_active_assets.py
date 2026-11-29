"""Check asset-path migration without generating, fitting or changing results."""
import importlib
import json
from pathlib import Path

import pytest

from SmartGen.experiment import resolve_archived_input_path, semantic_embedding_path


def test_only_existing_formal_assets_are_runtime_dependencies():
    root = Path(__file__).resolve().parents[1]
    for dataset in ('sp', 'us', 'fr'):
        path = semantic_embedding_path(dataset)
        assert path == root / 'formal_experiments/datasets/semantic_embeddings' / (dataset + '_embeddings.json')
        assert path.is_file()
        value = json.loads(path.read_text(encoding='utf-8'))
        assert value['model']['text_profile'] == 'raw-action'
    for name in ('context_research', 'relation_research', 'tof_research'):
        assert not (root / name).exists()


@pytest.mark.parametrize('prefix', ['', 'C:/project/', '/mnt/c/project/'])
def test_old_vector_paths_resolve_without_reading_archive(tmp_path, prefix):
    old = prefix + 'relation_research/embeddings/rasr-raw-v1/sp_embeddings.json'
    expected = tmp_path / 'formal_experiments/datasets/semantic_embeddings/sp_embeddings.json'
    assert resolve_archived_input_path(old, tmp_path) == expected
    assert resolve_archived_input_path(old.replace('/', '\\'), tmp_path) == expected
    unrelated = tmp_path / 'original/trn.pkl'
    assert resolve_archived_input_path(unrelated, tmp_path) == unrelated


def test_invalid_dataset_cannot_escape_asset_directory():
    with pytest.raises(ValueError):
        semantic_embedding_path('../outside')


def test_prepared_manifest_resumes_from_old_path_without_rewriting_it(tmp_path, monkeypatch):
    module = importlib.import_module('rasr_research.pipeline.prepare_b3_source')
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    active = semantic_embedding_path('sp', tmp_path)
    active.parent.mkdir(parents=True)
    active.write_text('unchanged-vector-bytes')
    output = tmp_path / 'prepared'; output.mkdir()
    (output / 'I.pkl').write_bytes(b'frozen-output')
    old = tmp_path / 'relation_research/embeddings/rasr-raw-v1/sp_embeddings.json'
    manifest = dict(input_sha256={str(old): module.sha(active)},
                    output_sha256={'I.pkl': module.sha(output / 'I.pkl')})
    path = output / 'manifest.json'
    path.write_text(json.dumps(manifest))
    before = path.read_bytes()
    assert module.prepare(tmp_path / 'unused-source', 'sp', output) == manifest
    assert path.read_bytes() == before
    assert not old.exists()
