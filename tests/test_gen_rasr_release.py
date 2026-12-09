from pathlib import Path
import copy
import hashlib
import json
import pytest
from tools import gen_rasr_release as release

def test_publication_scope_only_selected_scenarios():
    assert set(release.SOURCES)=={dataset+'-'+task for dataset in ('SP','US','FR') for task in ('ST','DT','MT')}

@pytest.mark.parametrize('scenario',list(release.SOURCES))
def test_portable_selected_recipe_matches_canonical_parameters(scenario):
    group=release.FAMILY/scenario
    spec=release.p.read(group/'portable.json')
    calibration=release.p.read(group/'calibration.json')
    assert spec['detector']['threshold']==calibration['threshold']
    assert spec['method']=='Gen_RaSR'
    for key in calibration['parameters']:
        assert spec['detector'][key]==calibration['parameters'][key]
    manifest=release.p.read(group/'bundle-manifest.json')
    files={item['path']:item for item in manifest['files']}
    detector=spec['assets']['detector']
    assert detector['sha256']==calibration['checkpoint_sha256']
    assert files[detector['path']]['sha256']==detector['sha256']
    models=[name for name in files if '/models/' in name and '/tof/' not in name]
    assert models==[detector['path']]
    assert all(name.startswith('formal_experiments/Gen_RaSR/'+scenario+'/') for name in files)

def test_fr_st_formal_selection_is_96174863_not_previous_98876404():
    result=release.p.read(release.FAMILY/'FR-ST/result.json')
    assert result['metrics']['f1_score']==pytest.approx(.9617486338797814)
    assert release.p.read(release.FAMILY/'FR-ST/portable.json')['detector']['percentile']==95.


def test_us_dt_selected_reference_keeps_original_execution_comparison():
    group=release.FAMILY/'US-DT'
    current=release.p.read(group/'summary.json')
    original=release.p.read(group/'source-execution-summary.json')
    reference=release.p.read(group/'comparison-reference.json')
    assert original['Gen_GCAD_RaSR_F1']==.9230055658627088
    assert original['within_requested_comparison_range'] is False
    assert current['Gen_GCAD_RaSR_F1']==reference['selected_full_reference_f1']==.9965665236051502
    assert current['metrics']==original['metrics']
    assert reference['original_sealed_summary_unchanged']

def test_large_data_stays_in_release_while_code_and_reports_are_readable():
    metadata=release.p.read(release.FAMILY/'release.json')
    assert len(metadata['archives'])==len(release.SOURCES)
    assert metadata['bytes']==sum(item['bytes'] for item in metadata['archives'])
    assert all(Path(item['archive']).name==item['archive'] for item in metadata['archives'])
    assert release.BRANCH=='codex/smartgen-gcad-rasr'

def test_publication_requires_replay_for_every_selected_group():
    release.validate_publication()

def test_previous_replay_cannot_cover_newly_added_group(monkeypatch):
    monkeypatch.setattr(release,'SOURCES',dict(release.SOURCES,**{'XX-DT':('unconfirmed','unconfirmed')}))
    with pytest.raises(AssertionError):
        release.validate_publication()

def test_publication_rejects_changed_metrics(monkeypatch):
    original=release.p.read
    def altered(path):
        result=original(path)
        if path==release.STATE/'replay-verification.json':
            result['groups'][0]['metrics']['f1_score']=0.
        return result
    monkeypatch.setattr(release.p,'read',altered)
    with pytest.raises(AssertionError):
        release.validate_publication()

def test_remote_readme_and_code_manifest_match_without_mutating_local_records():
    manifest=release.p.read(release.ROOT/'formal_experiments/_internal/release-manifest.json')
    metadata=release.p.read(release.ROOT/'release.json')
    original_manifest,original_metadata=copy.deepcopy(manifest),copy.deepcopy(metadata)
    text,root_text=release.publication_metadata('# Preserved remote README\n',manifest,metadata)
    remote=json.loads(text);root=json.loads(root_text)
    entry=next(row for row in remote['project_files'] if row['path']=='README.md')
    assert entry['sha256']==hashlib.sha256(b'# Preserved remote README\n').hexdigest()
    rule=next(row for row in root['repository_file_updates'] if row['path']=='formal_experiments/_internal/release-manifest.json')
    assert rule['sha256']==hashlib.sha256(text.encode()).hexdigest()
    assert manifest==original_manifest and metadata==original_metadata
    assert remote['files']==manifest['files']
    assert root['archives']==metadata['archives']

def test_publication_preserves_sealed_crlf_bytes(tmp_path):
    source=tmp_path/'record.json'
    source.write_bytes(b'{\r\n  "sealed": true\r\n}\r\n')
    assert release.exact_text(source).encode('utf-8')==source.read_bytes()

def test_incremental_tree_skips_only_byte_identical_existing_files():
    value='sealed\r\n'
    raw=value.encode('utf-8')
    sha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    changed=release.changed_tree_entries({'same.txt':value,'new.txt':'new','different.txt':'changed'},
        {'same.txt':sha,'different.txt':'old'})
    assert [row['path'] for row in changed]==['new.txt','different.txt']

def test_git_tree_chunk_transport_preserves_exact_json(monkeypatch):
    from types import SimpleNamespace
    chunks=[]
    class Connection:
        def __init__(self,host,timeout):assert host=='api.github.com' and timeout==60
        def putrequest(self,method,path):assert method=='POST' and path.endswith('/git/trees')
        def putheader(self,*args):pass
        def endheaders(self):pass
        def send(self,value):chunks.append(value)
        def getresponse(self):return SimpleNamespace(status=201,read=lambda:b'{"sha":"tree"}')
        def close(self):pass
    monkeypatch.setattr(release.http.client,'HTTPSConnection',Connection)
    entries=[dict(path='report.txt',content='正式结果'*30000)]
    result=release.post_git_tree_chunked(SimpleNamespace(token='test-only'),'base',entries)
    assert result=={'sha':'tree'}
    assert len(chunks)>1 and max(map(len,chunks))<=64*1024
    assert json.loads(b''.join(chunks))==dict(base_tree='base',tree=entries)

def test_restore_recovers_original_prediction_record_without_unknown_overwrite(tmp_path):
    (tmp_path/'data').mkdir()
    original=tmp_path/'data/predictions.npz';original.write_bytes(b'sealed-predictions')
    release.p.write(tmp_path/'portable.json',dict(assets={'cached_scores':{'sha256':release.p.digest(original)}}))
    release.restore_prediction_alias(tmp_path)
    assert (tmp_path/'predictions.npz').read_bytes()==original.read_bytes()
    (tmp_path/'predictions.npz').write_bytes(b'user-local-change')
    with pytest.raises(ValueError,match='Refusing changed'):
        release.restore_prediction_alias(tmp_path)
