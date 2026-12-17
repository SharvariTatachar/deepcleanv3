"""Tests for channel-name handling and channel-set generation in scripts/."""

import sys

import pandas as pd
import pytest
from conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))

import buildchannelsets  # noqa: E402
from channel_names import canonical, to_detector_name, to_npz_name  # noqa: E402

TARGET = "H1:GDS-CALIB_STRAIN"


class TestChannelNames:
    @pytest.mark.parametrize(
        "name",
        [
            "H1:ASC-INP1_Y_OUT_DQ",
            "H1_ASC_INP1_Y_OUT_DQ",
            "H1:ASC_INP1_Y_OUT_DQ",
            "H1_ASC_INP1_Y_OUT_DQ.npz",
        ],
    )
    def test_all_forms_convert_to_detector_form(self, name):
        assert to_detector_name(name) == "H1:ASC-INP1_Y_OUT_DQ"

    def test_detector_form_is_unchanged(self):
        assert to_detector_name(TARGET) == TARGET

    def test_canonical_matches_across_forms(self):
        assert canonical("H1:IMC-WFS_B_Q_YAW_OUT_DQ") == canonical(
            "H1_IMC_WFS_B_Q_YAW_OUT_DQ"
        )

    def test_round_trip_through_npz_name(self):
        name = "H1:PEM-CS_ACC_PSL_TABLE1_Z_DQ"
        assert to_npz_name(name) == "H1_PEM_CS_ACC_PSL_TABLE1_Z_DQ.npz"
        assert to_detector_name(to_npz_name(name)) == name

    @pytest.mark.parametrize("name", ["", "H1", "H1_ASC", "H1:"])
    def test_unparseable_names_raise(self, name):
        with pytest.raises(ValueError):
            to_detector_name(name)


class TestBuildChannelSets:
    @pytest.fixture
    def csv_path(self, tmp_path):
        # Coherence CSVs name channels after their NPZ files, and the
        # baseline channels show up in them too.
        rows = [
            ("H1_GDS_CALIB_STRAIN", 1.0),
            ("H1_ASC_BASE_A_DQ", 0.9),  # baseline channel, NPZ form
            ("H1_ASC_BASE_B_DQ", 0.8),  # baseline channel, NPZ form
            ("H1_SUS_NEW_A_DQ", 0.7),
            ("H1_SUS_NEW_B_DQ", 0.5),
            ("H1:SUS-NEW_B_DQ", 0.5),  # same channel, other form
            ("H1_PEM_NEW_C_DQ", 0.1),
        ]
        path = tmp_path / "coherence.csv"
        pd.DataFrame(rows, columns=["channel", "band_mean_coherence"]).to_csv(
            path, index=False
        )
        return path

    @pytest.fixture
    def baseline(self):
        return [TARGET, "H1:ASC-BASE_A_DQ", "H1:ASC-BASE_B_DQ"]

    def _candidates(self, csv_path, baseline):
        return buildchannelsets.load_ranked_candidates(
            csv_path=csv_path,
            baseline_channels=baseline,
            channel_column="channel",
            coherence_column="band_mean_coherence",
            status_column="status",
            require_status_ok=False,
            npz_dir=None,
        )

    def test_excludes_baseline_and_target_in_any_form(self, csv_path, baseline):
        names = self._candidates(csv_path, baseline)["channel"].tolist()
        assert names == ["H1:PEM-NEW_C_DQ", "H1:SUS-NEW_B_DQ", "H1:SUS-NEW_A_DQ"]

    def test_high_set_adds_only_new_channels(self, csv_path, baseline, tmp_path):
        cands = self._candidates(csv_path, baseline)
        added = buildchannelsets.select_high(cands, 2)["channel"].tolist()
        assert set(added) == {"H1:SUS-NEW_A_DQ", "H1:SUS-NEW_B_DQ"}

        ini = tmp_path / "set.ini"
        buildchannelsets.write_ini(ini, baseline, added)
        lines = ini.read_text().split()
        assert lines[0] == TARGET
        assert len(lines) == len(baseline) + 2

    def test_write_ini_drops_repeats_in_other_format(self, tmp_path, baseline):
        ini = tmp_path / "set.ini"
        buildchannelsets.write_ini(ini, baseline, ["H1_ASC_BASE_A_DQ", "H1:X-NEW"])
        assert ini.read_text().split() == baseline + ["H1:X-NEW"]
