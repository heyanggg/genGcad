"""Removed-GCAD ablation: preserve inputs and never borrow full-model outputs."""
import json
from types import SimpleNamespace

import pytest

from tools import portable_project as portable


def sample():
    guidance = {'lag_unit': 'subsequent_behavior_positions',
                'directional_relationships': [{'source': 'A', 'target': 'B', 'lag': 1}]}
    prefix = 'original examples, original GSS habits. '
    block = 'Directional behavior relationship guidance: Soft guidance. ' + json.dumps(guidance)
    suffix = ' Your task: keep all original requirements.'
    return prefix, block, suffix


def test_removes_only_the_gcad_paragraph_and_json():
    prefix, block, suffix = sample()
    result, evidence = portable.remove_gcad_prompt_guidance(prefix + block + suffix)
    assert result == prefix + suffix
    assert evidence['removed_relationships'] == 1
    assert evidence['removed_characters'] == len(block)
    assert evidence['unchanged_prefix_and_suffix']


@pytest.mark.parametrize('text', ['no block', ''.join(sample()) * 2,
    'Directional behavior relationship guidance: {} Your task:',
    'Directional behavior relationship guidance: Your task: {"lag_unit": 1}'])
def test_unrecognized_prompts_fail_closed(text):
    with pytest.raises(ValueError):
        portable.remove_gcad_prompt_guidance(text)


@pytest.mark.parametrize('index', range(16))
def test_actual_sp_st_prompts_preserve_examples_gss_and_task(index):
    spec = portable.recipe('SP-ST')
    text = portable.inside(portable.ROOT, spec['templates'][index]['prompt']).read_text(encoding='utf-8')
    result, evidence = portable.remove_gcad_prompt_guidance(text)
    assert result == text[:evidence['start']] + text[evidence['end']:]
    assert result.split('Your task:', 1)[1] == text.split('Your task:', 1)[1]
    assert 'Directional behavior relationship guidance:' not in result
    assert evidence['removed_relationships'] > 0


def test_ablation_reuses_inputs_but_not_checkpoints_or_generated_data():
    reference = portable.recipe('SP-ST')
    spec = portable.recipe('SP-ST', 'Gen_RaSR')
    assert spec['method'] == 'Gen_RaSR'
    assert spec['calls'] == 16 and spec['templates'] == reference['templates']
    assert spec['day_example_budget'] == reference['day_example_budget']
    assert 'threshold' not in spec['detector'] and 'metrics' not in spec
    for name in ('originals', 'variants', 'relations', 'ssc', 'source_raw', 'source_tss', 'normal', 'attack'):
        assert spec['assets'][name] == reference['assets'][name]
    for name in ('detector', 'raw_generated', 'tof_generated', 'cached_scores', 'saved_training', 'saved_validation'):
        assert name not in spec['assets']
    assert reference['detector']['threshold']  # The reference was not mutated.


def test_only_the_authorized_scenarios_are_configured():
    assert portable.recipe('US-ST', 'Gen_RaSR')['calls'] == 11
    assert portable.recipe('FR-ST', 'Gen_RaSR')['calls'] == 16
    assert portable.recipe('SP-MT', 'Gen_RaSR')['calls'] == 8
    assert portable.recipe('US-MT', 'Gen_RaSR')['calls'] == 26
    assert portable.recipe('FR-MT', 'Gen_RaSR')['calls'] == 9
    assert portable.recipe('SP-DT', 'Gen_RaSR')['calls'] == 13
    assert portable.recipe('US-DT', 'Gen_RaSR')['calls'] == 18
    assert portable.recipe('FR-DT', 'Gen_RaSR')['calls'] == 7
    with pytest.raises(ValueError, match='Unknown method'):
        portable.recipe_file('typo')


@pytest.mark.parametrize('scenario', ['SP-DT', 'FR-DT'])
def test_documented_already_absent_gcad_keeps_prompt_exact(scenario):
    spec = portable.recipe(scenario, 'Gen_RaSR')
    assert spec['allow_absent_gcad_guidance'] is True
    evidence = portable.read(portable.asset(spec, 'gcad_absence_reference', True))
    assert evidence['gcad_comparison_state']['guidance_enabled'] is False
    for template in spec['templates']:
        original = portable.inside(portable.ROOT, template['prompt']).read_text(encoding='utf-8')
        changed, receipt = portable.remove_gcad_prompt_guidance(original, True)
        assert original == changed and receipt['removed_characters'] == 0
        assert receipt['source_guidance_absent'] is True


def test_absence_permission_does_not_accept_malformed_guidance():
    with pytest.raises(ValueError):
        portable.remove_gcad_prompt_guidance('Directional behavior relationship guidance: malformed', True)
    with pytest.raises(ValueError):
        portable.remove_gcad_prompt_guidance('directional_relationships malformed', True)


def test_generated_pool_calibration_restores_observed_normal_support_without_test_reads():
    training=[[0,1,2,3],[0,7,2,4]]
    validation=[[1,6,3,5]]
    spec={'detector':{'split':'random80','calibration_source':'generated_pool'},'assets':{}}
    assert portable.calibration_rows(spec,training,validation)==training+validation
    assert len(training)==2 and len(validation)==1


@pytest.mark.parametrize('index', range(26))
def test_us_mt_removes_gcad_only_and_keeps_own_outputs(index):
    spec = portable.recipe('US-MT', 'Gen_RaSR')
    original = portable.inside(portable.ROOT, spec['templates'][index]['prompt']).read_text(encoding='utf-8')
    changed, evidence = portable.remove_gcad_prompt_guidance(original)
    assert changed == original[:evidence['start']] + original[evidence['end']:]
    assert changed.split('Your task:', 1)[1] == original.split('Your task:', 1)[1]
    assert not {'detector', 'tof_generated', 'raw_generated', 'cached_scores'} & set(spec['assets'])


@pytest.mark.parametrize('index', range(9))
def test_fr_mt_preserves_its_own_formal_protocol_without_us_calibration(index):
    spec = portable.recipe('FR-MT', 'Gen_RaSR')
    original = portable.inside(portable.ROOT, spec['templates'][index]['prompt']).read_text(encoding='utf-8')
    changed, evidence = portable.remove_gcad_prompt_guidance(original)
    assert changed == original[:evidence['start']] + original[evidence['end']:]
    assert changed.split('Your task:', 1)[1] == original.split('Your task:', 1)[1]
    assert spec['calls'] == 9 and spec['detector']['split'] == 'all'
    assert spec['detector']['calibration_source'] == 'training'
    assert spec['detector']['epochs'] == 15 and spec['detector']['percentile'] == 99
    assert 'rtol' not in spec['detector']
    assert not {'detector', 'tof_generated', 'raw_generated', 'cached_scores'} & set(spec['assets'])


def test_source_validation_calibration_uses_ids_and_original_order(monkeypatch):
    records = [dict(id='a', row=[1]), dict(id='b', row=[2]), dict(id='c', row=[3])]
    split = dict(train_ids=['b'], validation_ids=['c', 'a'])
    checked = []
    monkeypatch.setattr(portable, 'asset', lambda spec, key, check: checked.append((key, check)) or key)
    monkeypatch.setattr(portable, 'load', lambda path: records)
    monkeypatch.setattr(portable, 'read', lambda path: split)
    spec = dict(detector=dict(split='all', calibration_source='source_validation'))
    assert portable.calibration_rows(spec, [[999]], []) == [[1], [3]]
    assert checked == [('originals', True), ('parent_split', True)]
    split['train_ids'] = ['a']
    with pytest.raises(ValueError, match='Invalid source'):
        portable.calibration_rows(spec, [], [])
    split.update(train_ids=['b'], validation_ids=['a', 'missing'])
    with pytest.raises(ValueError, match='do not match'):
        portable.calibration_rows(spec, [], [])
    split['validation_ids'] = ['a', 'a']
    with pytest.raises(ValueError, match='Invalid source'):
        portable.calibration_rows(spec, [], [])


def test_full_model_responses_cannot_be_relabelled_as_ablation():
    with pytest.raises(ValueError, match='cannot reuse'):
        portable.prepare(SimpleNamespace(method='Gen_RaSR', reuse_responses=True))


def test_full_model_training_data_cannot_be_relabelled(monkeypatch):
    monkeypatch.setattr(portable, 'run_spec', lambda name: (None, {'method': 'Gen_RaSR'}, {}))
    with pytest.raises(ValueError, match='its own generated'):
        portable.train(SimpleNamespace(run='unused', archived_data=True))


@pytest.mark.parametrize('index', range(11))
def test_actual_us_st_prompts_preserve_everything_else(index):
    spec = portable.recipe('US-ST', 'Gen_RaSR')
    original = portable.inside(portable.ROOT, spec['templates'][index]['prompt']).read_text(encoding='utf-8')
    changed, evidence = portable.remove_gcad_prompt_guidance(original)
    assert changed == original[:evidence['start']] + original[evidence['end']:]
    assert changed.split('Your task:', 1)[1] == original.split('Your task:', 1)[1]


@pytest.mark.parametrize('index', range(16))
def test_actual_fr_st_prompts_preserve_everything_else(index):
    spec = portable.recipe('FR-ST', 'Gen_RaSR')
    original = portable.inside(portable.ROOT, spec['templates'][index]['prompt']).read_text(encoding='utf-8')
    changed, evidence = portable.remove_gcad_prompt_guidance(original)
    assert changed == original[:evidence['start']] + original[evidence['end']:]
    assert changed.split('Your task:', 1)[1] == original.split('Your task:', 1)[1]
    assert evidence['removed_relationships'] > 0


@pytest.mark.parametrize('legacy', [False, True])
def test_run_uses_its_frozen_recipe_without_reading_changed_global_config(tmp_path, monkeypatch, legacy):
    monkeypatch.setattr(portable, 'ROOT', tmp_path)
    folder = tmp_path / 'runs' / 'frozen'; folder.mkdir(parents=True)
    spec = dict(method='Gen_RaSR', calls=11, seed=2024, assets={})
    filename = 'effective_recipe.json' if legacy else 'recipe.json'
    portable.write(folder / filename, spec)
    snapshot = dict(path=filename, sha256=portable.digest(folder / filename))
    saved = dict(method='Gen_RaSR', scenario='US-ST', calls=11, seed=2024, recipe_sha256='old-global-config')
    if legacy:
        portable.write(folder / 'files.json', dict(files=[snapshot]))
    else:
        saved['recipe_snapshot'] = snapshot
    portable.write(folder / 'run.json', saved)
    assert portable.run_spec('frozen')[2] == spec
    (folder / filename).write_text('{}')
    with pytest.raises(ValueError, match='checksum mismatch'):
        portable.run_spec('frozen')


def test_first_completed_sp_st_run_remains_readable_without_modification():
    if not (portable.ROOT / 'runs/gen-rasr-sp-st-20261204/files.json').is_file():
        pytest.skip('Local completed ablation is not part of the older published archive')
    folder, saved, spec = portable.run_spec('gen-rasr-sp-st-20261204')
    assert saved['scenario'] == 'SP-ST'
    assert spec['calls'] == 16 and spec['method'] == 'Gen_RaSR'
    assert portable.read(folder / 'result.json')['metrics']['f1_score'] == 0.9648382559774965


def test_completed_us_st_run_remains_readable_without_modification():
    if not (portable.ROOT / 'runs/gen-rasr-us-st-20261204/files.json').is_file():
        pytest.skip('Local completed ablation is not part of the older published archive')
    folder, saved, spec = portable.run_spec('gen-rasr-us-st-20261204')
    assert saved['scenario'] == 'US-ST'
    assert spec['calls'] == 11 and spec['method'] == 'Gen_RaSR'
    assert portable.read(folder / 'result.json')['metrics']['f1_score'] == 0.9574603174603175


@pytest.mark.parametrize('index', range(8))
def test_actual_sp_mt_prompts_preserve_everything_else(index):
    spec = portable.recipe('SP-MT', 'Gen_RaSR')
    original = portable.inside(portable.ROOT, spec['templates'][index]['prompt']).read_text(encoding='utf-8')
    changed, evidence = portable.remove_gcad_prompt_guidance(original)
    assert changed == original[:evidence['start']] + original[evidence['end']:]
    assert changed.split('Your task:', 1)[1] == original.split('Your task:', 1)[1]
    assert evidence['removed_relationships'] > 0
    assert spec['detector']['input_feature'] == 'device'
    assert spec['detector']['epochs'] == 15
    assert spec['detector']['percentile'] == 99.0
    for name in ('detector', 'raw_generated', 'tof_generated', 'cached_scores'):
        assert name not in spec['assets']


def test_selected_fr_st_formal_record_remains_p95():
    folder = portable.ROOT / 'formal_experiments/Gen_RaSR/FR-ST'
    if not folder.is_dir():
        pytest.skip('Local formal selection is not in the older release archive')
    seal = portable.read(folder / 'seal.json')
    for record in seal['files']:
        path = portable.inside(portable.ROOT, record['path'])
        assert portable.digest(path) == record['sha256']
    assert portable.read(folder / 'result.json')['metrics']['f1_score'] == 0.9617486338797814
    assert portable.read(folder / 'recipe.json')['detector']['percentile'] == 95.0
    assert portable.read(folder / 'calibration.json')['parameters']['percentile'] == 95.0
    assert portable.read(folder / 'selection.json')['status'] == '正式实验组'


@pytest.mark.parametrize('export', [False, True])
def test_evaluate_uses_frozen_run_recipe_for_test_assets_and_scoring(tmp_path, monkeypatch, export):
    import numpy as np
    import torch
    from rasr_research.evaluation import tune_detector
    folder = tmp_path / 'frozen'
    (folder / 'detector').mkdir(parents=True)
    (folder / 'detector/detector.pth').write_bytes(b'fake test checkpoint')
    portable.write(folder / 'detector/calibration.json', dict(threshold=0.5))
    spec = dict(dataset='sp', seed=2024, detector=dict(input_feature='action'))
    saved = dict(scenario='SP-MT', method='Gen_RaSR')
    monkeypatch.setattr(portable, 'run_spec', lambda name: (folder, saved, spec))

    def reject_global(*args, **kwargs):
        raise AssertionError('Frozen run evaluation must not read the current global recipe')

    monkeypatch.setattr(portable, 'recipe', reject_global)
    output = tmp_path / 'replay.json' if export else None
    if export:
        portable.write(folder / 'files.json', dict(files=[]))
        portable.write(folder / 'result.json', dict(original_sealed_result=True))
        (folder / 'detector/continuous_scores.npz').write_bytes(b'original sealed scores')
    observed = []

    def frozen_rows(actual):
        assert actual is spec
        observed.append('frozen test assets')
        return [[0, 0, 1, 3], [0, 0, 1, 4]], np.asarray([0, 1])

    def frozen_scores(model, rows, actual, device):
        assert actual is spec and actual['detector']['input_feature'] == 'action'
        observed.append('frozen scoring configuration')
        return np.asarray([0.1, 0.9])

    class FakeModel:
        def load_state_dict(self, state):
            assert state == {}

    monkeypatch.setattr(portable, 'test_rows', frozen_rows)
    monkeypatch.setattr(portable, 'scores', frozen_scores)
    monkeypatch.setattr(tune_detector, 'model_for', lambda vocab, device: FakeModel())
    monkeypatch.setattr(torch, 'load', lambda *args, **kwargs: {})
    portable.evaluate(SimpleNamespace(method='Gen_RaSR', scenario='SP-MT', run='frozen',
        device='cpu', limit=None, output=output))
    assert observed == ['frozen test assets', 'frozen scoring configuration']
    if export:
        assert portable.read(output)['metrics']['f1_score'] == 1.0
        assert portable.read(folder / 'result.json') == dict(original_sealed_result=True)
        assert (folder / 'detector/continuous_scores.npz').read_bytes() == b'original sealed scores'
        with pytest.raises(ValueError, match='sealed'):
            portable.evaluate(SimpleNamespace(method='Gen_RaSR', scenario='SP-MT', run='frozen',
                device='cpu', limit=None, output=None))
    else:
        assert portable.read(folder / 'result.json')['metrics']['f1_score'] == 1.0


@pytest.mark.parametrize('batch', [1, 64])
def test_full_quadruple_scoring_keeps_all_fields_and_original_masked_loss(batch):
    import numpy as np
    import torch
    import baseline1
    rows = [[0, 2, 3, 40], [6, 7, 2, 41, 6, 7, 3, 42], [1, 4, 5, 43]*11]
    seen = []

    class Fixed(torch.nn.Module):
        def forward(self, src, src_key_padding_mask):
            assert src.shape[1] == 40
            assert torch.equal(src_key_padding_mask, src.eq(234))
            seen.extend(src.cpu().numpy().tolist())
            return torch.arange(235, dtype=torch.float32).expand(len(src), 40, 235)

    spec = dict(dataset='sp', detector=dict(input_feature='full_quadruple', scoring_batch_size=batch, score='mean'))
    actual = portable.scores(Fixed(), rows, spec, torch.device('cpu'))
    padded = baseline1.pad(235, [list(row) for row in rows])
    dataset = baseline1.TimeSeriesDataset1(235, np.asarray(padded))
    assert seen == [dataset[i][0].numpy().tolist() for i in range(len(dataset))]
    nll = -torch.log_softmax(torch.arange(235, dtype=torch.float32), 0).numpy()
    expected = [float(nll[np.asarray(row[:40])].mean()) for row in rows]
    assert np.allclose(actual, expected)
    assert baseline1._dataset_type('multiple') is baseline1.TimeSeriesDataset4


def test_default_full_quadruple_training_matches_original_loop(tmp_path, monkeypatch):
    import torch
    import baseline1
    from rasr_research.evaluation import tune_detector

    class Tiny(torch.nn.Module):
        def __init__(self, vocab_size, **kwargs):
            super().__init__()
            self.embedding = torch.nn.Embedding(vocab_size, 4)
            self.output = torch.nn.Linear(4, vocab_size)

        def forward(self, src, src_key_padding_mask):
            return self.output(self.embedding(src))

    monkeypatch.setattr(baseline1, 'TransformerAutoencoder', Tiny)
    monkeypatch.setattr(baseline1, 'device', torch.device('cpu'))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(tune_detector, 'model_for', lambda vocab, device: Tiny(vocab).to(device))
    folder = tmp_path / 'run'
    folder.mkdir()
    rows = [[0, 1, 2, 40], [6, 7, 3, 41, 6, 7, 3, 42]]
    portable.dump(folder / 'tof.pkl', rows)
    portable.write(folder / 'tof.json', dict(data='tof.pkl', sha256=portable.digest(folder / 'tof.pkl')))
    baseline1.setup_seed(2024)
    baseline1.train('multiple', 235, 2, folder / 'tof.pkl', tmp_path / 'original.pth',
                    40, input_view='full_quadruple')
    spec = dict(dataset='sp', target='multiple', seed=2024, assets={}, detector=dict(
        epochs=2, learning_rate=.001, weight_decay=0., batch_size=32, input_feature='full_quadruple',
        split='all', calibration_source='training', calibration_views=False, score='mean',
        percentile=99., scoring_batch_size=1))
    monkeypatch.setattr(portable, 'run_spec', lambda name: (folder, {'method':'Gen_RaSR','scenario':'SP-MT'}, spec))
    portable.train(SimpleNamespace(run='run', archived_data=False))
    reference = torch.load(tmp_path / 'original.pth', map_location='cpu')
    actual = torch.load(folder / 'detector/detector.pth', map_location='cpu')
    assert all(torch.equal(reference[name], actual[name]) for name in reference)
    assert portable.read(folder / 'detector/calibration.json')['parameters'] == spec['detector']


def test_recovery_workflow_reviews_formal_and_prior_attempts_before_regeneration():
    workflow = portable.read(portable.recipe_file('Gen_RaSR'))['recovery_workflow']
    assert workflow['reference_formal_method'] == 'Gen_GCAD_RaSR'
    assert workflow['inspect_prior_attempts_before_changes']
    assert workflow['compare_actual_training_and_calibration_protocol']
    assert workflow['reuse_own_generated_data_before_regeneration']
    assert workflow['regenerate_only_after_history_review_and_bounded_repairs']
    assert workflow['declare_finite_generation_budget_before_each_regeneration']
    assert workflow['keep_existing_runtime_and_RaSR']


def test_named_profile_is_authenticated_and_cannot_swap_model_or_test_assets(tmp_path, monkeypatch):
    from tools import gen_rasr_experiment as runner
    folder=tmp_path/'run'; profile=folder/'profiles/source-p99'
    profile.mkdir(parents=True); (folder/'detector').mkdir()
    checkpoint=folder/'detector/detector.pth'; checkpoint.write_bytes(b'own model')
    spec=dict(method='Gen_RaSR', dataset='sp', source='single', target='multiple', seed=2024, calls=8,
              assets={'normal':{'path':'normal.pkl'},'attack':{'path':'attack.pkl'}},
              detector={'input_feature':'device','rtol':1.1920928955078125e-7})
    portable.write(profile/'recipe.json',spec)
    portable.write(profile/'calibration.json',dict(threshold=.1,checkpoint_sha256=portable.digest(checkpoint)))
    portable.write(profile/'result.json',dict(metrics={'f1_score':.9}))
    (profile/'continuous_scores.npz').write_bytes(b'fixture only')

    def manifest():
        records=[dict(path=f.relative_to(folder).as_posix(),bytes=f.stat().st_size,sha256=portable.digest(f))
                 for f in (checkpoint,*sorted(profile.iterdir()))]
        portable.write(folder/'files.json',dict(files=records))

    manifest()
    monkeypatch.setattr(portable,'run_spec',lambda name:(folder,{},spec))
    loaded=runner.sealed_profile(folder,'source-p99')
    assert loaded[0]['detector']['rtol']==spec['detector']['rtol']
    assert loaded[2]==checkpoint
    for name in ('../source-p99','source/p99',''):
        with pytest.raises(ValueError,match='profile name'):runner.sealed_profile(folder,name)
    checkpoint.write_bytes(b'other model')
    with pytest.raises(ValueError,match='checksum mismatch'):runner.sealed_profile(folder,'source-p99')
    manifest()
    with pytest.raises(ValueError,match='another checkpoint'):runner.sealed_profile(folder,'source-p99')


def test_retry_accounting_preserves_original_failures_and_separate_slot_budget(tmp_path, monkeypatch):
    from tools import gen_rasr_experiment as runner
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    folder = tmp_path / 'runs/resumed'
    call = folder / 'calls/call-07'
    archive = tmp_path / 'attempt-archive'
    call.mkdir(parents=True); archive.mkdir()
    (call / 'prompt.txt').write_text('original prompt')
    (archive / 'prompt.txt').write_text('original prompt')
    portable.write(archive / 'request.json', dict(prompt_sha256=portable.digest(call / 'prompt.txt')))
    portable.write(archive / 'exit.json', dict(returncode=0))
    portable.write(archive / 'worker-error.json', dict(error='Malformed quadruplet'))
    (archive / 'stdout.txt').write_text('invalid original response')
    (archive / 'stderr.txt').write_text('original log')
    spec = dict(calls=26)
    assert runner.attempt_accounting(folder, spec, dict(maximum_cli_calls=26)) == dict(
        completed_calls=26, failed_calls=0, actual_cli_calls=26)
    receipt = dict(run='resumed', method='Gen_RaSR', human_authorized=True,
        maximum_total_cli_calls=27, failed_attempts=[dict(call='call-07', files=[
            dict(path=f.relative_to(tmp_path).as_posix(), bytes=f.stat().st_size, sha256=portable.digest(f))
            for f in sorted(archive.iterdir())])])
    portable.write(folder / 'resume-authorization.json', receipt)
    assert runner.attempt_accounting(folder, spec, dict(maximum_cli_calls=27)) == dict(
        completed_calls=26, failed_calls=1, actual_cli_calls=27)
    with pytest.raises(ValueError, match='budget'):
        runner.attempt_accounting(folder, spec, dict(maximum_cli_calls=28))
    (call / 'prompt.txt').write_text('changed prompt')
    with pytest.raises(ValueError, match='changed the original prompt'):
        runner.attempt_accounting(folder, spec, dict(maximum_cli_calls=27))
    (call / 'prompt.txt').write_text('original prompt')
    (archive / 'stdout.txt').write_text('rewritten failure')
    with pytest.raises(ValueError, match='checksum mismatch'):
        runner.attempt_accounting(folder, spec, dict(maximum_cli_calls=27))


def test_explicit_format_repair_allows_only_one_duplicated_device_deletion(tmp_path, monkeypatch):
    import copy
    from tools import gen_rasr_experiment as runner
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    folder = tmp_path / 'runs/local'
    call = folder / 'calls/call-18'
    archive = tmp_path / 'original-call'
    call.mkdir(parents=True); archive.mkdir()
    before = [['Friday', '(18~21)', 'SmartLock', 'SmartLock', 'SmartLock:lock unlock']]
    after = [['Friday', '(18~21)', 'SmartLock', 'SmartLock:lock unlock']]
    (call / 'stdout.txt').write_text('<seq ' + repr(before) + ' seq>')
    (call / 'response.txt').write_text('<seq ' + repr(after) + ' seq>')
    (call / 'stderr.txt').write_text('original log')
    (call / 'prompt.txt').write_text('original prompt')
    portable.write(call / 'request.json', dict(prompt_sha256=portable.digest(call / 'prompt.txt')))
    portable.write(call / 'exit.json', dict(returncode=0))
    portable.write(archive / 'worker-error.json', dict(error='malformed quadruplet'))
    for name in ('stdout.txt', 'stderr.txt', 'prompt.txt', 'request.json', 'exit.json'):
        (archive / name).write_bytes((call / name).read_bytes())
    receipt = dict(human_authorized=True, model_called_again=False,
        operation='delete_one_adjacent_duplicated_device_field', sequence_index=0, field_index=3,
        removed_value='SmartLock', raw_stdout_sha256=portable.digest(call / 'stdout.txt'),
        response_sha256=portable.digest(call / 'response.txt'), original_files=[
            dict(path=f.relative_to(tmp_path).as_posix(), bytes=f.stat().st_size, sha256=portable.digest(f))
            for f in sorted(archive.iterdir())])
    portable.write(call / 'format-repair.json', receipt)
    portable.write(folder / 'format-repair-authorization.json', dict(run='local', method='Gen_RaSR',
        human_authorized=True, repairs=['calls/call-18/format-repair.json']))
    assert runner.verify_format_repairs(folder) == 1
    changed = copy.deepcopy(after); changed[0][3] = 'SmartLock:lock lock'
    (call / 'response.txt').write_text('<seq ' + repr(changed) + ' seq>')
    receipt['response_sha256'] = portable.digest(call / 'response.txt')
    portable.write(call / 'format-repair.json', receipt)
    with pytest.raises(ValueError, match='changed more than'):
        runner.verify_format_repairs(folder)
    receipt['human_authorized'] = False
    portable.write(call / 'format-repair.json', receipt)
    with pytest.raises(ValueError, match='not authorized'):
        runner.verify_format_repairs(folder)
