"""ProcessConfig 폴더명 파싱 검증."""

from pathlib import Path

from unitho_cd_analysis.dataset import discover_configs


def test_discover_configs_parses_folder_names(tmp_path: Path):
    (tmp_path / "Annular_0.09231251_focus0_dose1" / "contour").mkdir(parents=True)
    (tmp_path / "Bulleye_0.09231251_focus0_dose1" / "contour").mkdir(parents=True)
    (tmp_path / "not_a_config_dir").mkdir()

    configs = discover_configs(tmp_path)

    names = {c.name for c in configs}
    assert names == {"Annular_0.09231251_focus0_dose1", "Bulleye_0.09231251_focus0_dose1"}

    annular = next(c for c in configs if c.source_type == "Annular")
    assert annular.threshold == 0.09231251
    assert annular.focus_nm == 0.0
    assert annular.dose_x == 1.0
