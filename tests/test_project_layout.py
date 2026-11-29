"""Source-layout checks only: no fitting, generation, downloads or result edits."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def organizer():
    spec = importlib.util.spec_from_file_location('layout_organizer', ROOT / 'tools/organize_formal.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_canonical_files_not_copied_and_legacy_not_shipped():
    module = organizer()
    names = {p.relative_to(ROOT).as_posix() for p in module.project_files()}
    assert not any(n.startswith(('legacy_code/', 'other_experiments/', 'formal_experiments/')) for n in names)
    for path in ('rasr_research/pipeline/formal_experiment.py',
                 'rasr_research/evaluation/tune_detector.py',
                 'rasr_research/support/recover_mt_protocol.py',
                 'rasr_research/archiving/save_formal.py', 'rasr_research/generation-policy.json'):
        assert path in names
    assert all((ROOT / n).is_file() for n in names)
    assert not (ROOT / 'formal_experiments/code').exists()


def test_formal_sources_are_sorted_into_real_directories():
    actual = {p.name for p in (ROOT / 'rasr_research').glob('*.py')}
    assert actual == {'__init__.py'}
    for folder in ('pipeline', 'evaluation', 'support', 'archiving'):
        assert list((ROOT / 'rasr_research' / folder).glob('*.py'))
    for name in ('fixed_position', 'masked_reconstruction', 'relation_transfer', 'relation_adapter'):
        assert not (ROOT / 'SmartGen' / (name + '.py')).exists()


def test_default_formal_imports_do_not_activate_legacy():
    code = """
import sys
from rasr_research.pipeline import formal_experiment, prepare_b3_source
from rasr_research.evaluation import tune_mt_stability, calibrate_mt_source, evaluate_mt_boundary
assert not any(n == 'legacy_code' or n.startswith('legacy_code.') for n in sys.modules)
"""
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True,
                   capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize('entry', [
    'rasr_research.pipeline.prepare_b3_source',
    'rasr_research.pipeline.formal_experiment',
    'rasr_research.pipeline.codex_worker',
    'rasr_research.evaluation.tune_detector',
])
def test_entrypoint_help_works_without_starting_experiment(entry):
    result = subprocess.run([sys.executable, '-m', entry, '--help'], cwd=ROOT,
                            check=True, capture_output=True, text=True, timeout=60)
    assert 'usage:' in result.stdout.lower()


def test_no_missing_internal_imports_in_published_project():
    module = organizer()
    shipped = {p.relative_to(ROOT).as_posix() for p in module.project_files()}
    for name in shipped:
        if not name.endswith('.py'):
            continue
        for node in ast.walk(ast.parse((ROOT / name).read_text(encoding='utf-8'))):
            modules = ([node.module] if isinstance(node, ast.ImportFrom) and node.module else
                       [a.name for a in node.names] if isinstance(node, ast.Import) else [])
            for imported in modules:
                if imported.startswith('rasr_research.'):
                    path = imported.replace('.', '/')
                    assert path + '.py' in shipped or path + '/__init__.py' in shipped, (name, imported)
