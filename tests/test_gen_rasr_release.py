from pathlib import Path
import pytest
from tools import gen_rasr_release as release

def test_publication_scope_excludes_unselected_fr_mt_and_other_groups():
    assert set(release.SOURCES)=={'SP-ST','US-ST','FR-ST','SP-MT','US-MT'}
    assert 'FR-MT' not in release.SOURCES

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

def test_large_data_stays_in_release_while_code_and_reports_are_readable():
    metadata=release.p.read(release.FAMILY/'release.json')
    assert len(metadata['archives'])==5
    assert metadata['bytes']==sum(item['bytes'] for item in metadata['archives'])
    assert all(Path(item['archive']).name==item['archive'] for item in metadata['archives'])
    assert release.BRANCH=='codex/smartgen-gcad-rasr'
