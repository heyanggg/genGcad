import zipfile
from tools import us_dt_formal as update


def test_us_dt_selection_preserves_original_result():
    assert update.selected_reference() == .9965665236051502
    assert update.p.read(update.GROUP/'result.json')['metrics']['f1_score'] == .9230055658627088
    assert update.p.read(update.VARIANT/'selection.json')['human_selected']


def test_portable_update_owns_checkpoint_and_retains_same_normal_pool():
    spec=update.p.read(update.VARIANT/'portable.json')
    assert spec['detector']['split']=='coverage' and spec['detector']['percentile']==93.
    assert spec['detector']['epochs']==15 and spec['detector']['input_feature']=='hour'
    assert spec['assets']['detector']['path'].startswith(update.VARIANT.relative_to(update.ROOT).as_posix())
    old=update.p.recipe('US-DT')
    for key in ('normal','attack','tof_generated'):
        assert spec['assets'][key]==old['assets'][key]


def test_increment_only_contains_selected_own_model_and_data():
    with zipfile.ZipFile(update.ARCHIVE) as archive:
        names=archive.namelist()
    assert len(names)==5
    assert sum(name.endswith('detector.pth') for name in names)==1
    assert all(name.startswith(update.VARIANT.relative_to(update.ROOT).as_posix()+'/') for name in names)


def test_original_18_archives_are_not_repacked_for_this_update():
    metadata=update.p.read(update.ROOT/'release.json')
    assert len(metadata['archives'])==3 and metadata['groups']==18
    assert metadata['additional_formal_records']=='formal_experiments/selected_updates.json'
    assert update.p.read(update.VARIANT/'release.json')['branch']=='codex/smartgen-gcad-rasr'
