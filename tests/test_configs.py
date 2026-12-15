"""Sanity checks for the training configs and channel lists in the repo."""

import configparser
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_CONFIGS = sorted((REPO_ROOT / "configs").glob("*.ini"))
CHANNEL_LISTS = sorted((REPO_ROOT / "channelconfigs").rglob("*.ini"))
TARGET_CHANNEL = "H1:GDS-CALIB_STRAIN"

# Keys the training scripts read with getint/getfloat/getboolean.
INT_KEYS = ["fs", "filt_order", "batch_size", "max_epochs", "train_duration"]
FLOAT_KEYS = [
    "train_kernel",
    "train_stride",
    "clean_kernel",
    "clean_stride",
    "filt_fl",
    "filt_fh",
    "lr",
    "weight_decay",
    "fftlength",
    "train_frac",
    "psd_weight",
    "mse_weight",
]
BOOL_KEYS = ["save_dataset", "load_dataset"]


def _ids(paths):
    return [str(p.relative_to(REPO_ROOT)) for p in paths]


def _read_channels(path):
    lines = [line.strip() for line in path.read_text().splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def test_found_config_files():
    assert TRAIN_CONFIGS, "no configs/*.ini found"
    assert CHANNEL_LISTS, "no channelconfigs/**/*.ini found"


@pytest.mark.parametrize("path", TRAIN_CONFIGS, ids=_ids(TRAIN_CONFIGS))
class TestTrainConfigs:
    @pytest.fixture
    def cfg(self, path):
        parser = configparser.ConfigParser()
        parser.read(path)
        assert "config" in parser, "missing [config] section"
        return parser["config"]

    def test_required_keys_have_valid_types(self, cfg):
        for key in INT_KEYS:
            cfg.getint(key)
        for key in FLOAT_KEYS:
            cfg.getfloat(key)
        for key in BOOL_KEYS:
            cfg.getboolean(key)

    def test_band_is_below_nyquist(self, cfg):
        fs = cfg.getint("fs")
        fl, fh = cfg.getfloat("filt_fl"), cfg.getfloat("filt_fh")
        assert 0 < fl < fh < fs / 2

    def test_windowing_is_consistent(self, cfg):
        fs = cfg.getint("fs")
        kernel, stride = cfg.getfloat("train_kernel"), cfg.getfloat("train_stride")
        assert 0 < stride <= kernel
        # The CNN models downsample by powers of two, so the window length in
        # samples must be divisible by 128.
        assert (kernel * fs) % 128 == 0
        assert cfg.getfloat("fftlength") <= kernel

    def test_train_fraction_and_weights(self, cfg):
        assert 0 < cfg.getfloat("train_frac") <= 1
        assert cfg.getfloat("psd_weight") >= 0
        assert cfg.getfloat("mse_weight") >= 0
        assert cfg.getfloat("psd_weight") + cfg.getfloat("mse_weight") > 0


# Channel names appear in two formats: the detector form ("H1:ASC-INP1_Y_OUT_DQ")
# and the NPZ-key form produced by scripts/build_npzs.py ("H1_ASC_INP1_Y_OUT_DQ").
DETECTOR_NAME = re.compile(r"^[A-Z]\d:[A-Z0-9]+-[A-Za-z0-9_]+$")
NPZ_KEY_NAME = re.compile(r"^[A-Z]\d_[A-Z0-9_]+$")


def _canonical(chan):
    """Same normalisation as scripts/build_npzs.py::canonical()."""
    return chan.replace(":", "_").replace("-", "_").upper()


# These lists name some channels twice, once in each format, so the "added"
# witnesses partly repeat baseline channels. This was already true when the
# tests were added; they are marked xfail so CI stays green while the lists
# are regenerated. Remove a file from this set once it is fixed.
KNOWN_DUPLICATES = {
    "channelconfigs/110-130/granular/add100high.ini",
    "channelconfigs/110-130/granular/add100mixed.ini",
    "channelconfigs/110-130/granular/add150high.ini",
    "channelconfigs/110-130/granular/add150mixed.ini",
    "channelconfigs/110-130/granular/add20high.ini",
    "channelconfigs/110-130/granular/add40high.ini",
    "channelconfigs/110-130/granular/add40mixed.ini",
    "channelconfigs/110-130/granular/add50high.ini",
    "channelconfigs/110-130/granular/add50mixed.ini",
    "channelconfigs/110-130/granular/add60high.ini",
    "channelconfigs/110-130/granular/add60mixed.ini",
    "channelconfigs/110-130/granular/add80high.ini",
    "channelconfigs/110-130/granular/add80mixed.ini",
    "channelconfigs/118-124/granular/add100high.ini",
    "channelconfigs/118-124/granular/add100mixed.ini",
    "channelconfigs/118-124/granular/add150high.ini",
    "channelconfigs/118-124/granular/add150mixed.ini",
    "channelconfigs/118-124/granular/add20high.ini",
    "channelconfigs/118-124/granular/add40high.ini",
    "channelconfigs/118-124/granular/add40mixed.ini",
    "channelconfigs/118-124/granular/add50high.ini",
    "channelconfigs/118-124/granular/add50mixed.ini",
    "channelconfigs/118-124/granular/add60high.ini",
    "channelconfigs/118-124/granular/add60mixed.ini",
    "channelconfigs/118-124/granular/add80high.ini",
    "channelconfigs/118-124/granular/add80mixed.ini",
    "channelconfigs/add100high.ini",
    "channelconfigs/add100mixed.ini",
    "channelconfigs/add200high.ini",
    "channelconfigs/add200mixed.ini",
    "channelconfigs/add20high.ini",
    "channelconfigs/add20mixed.ini",
    "channelconfigs/add400high.ini",
    "channelconfigs/add400mixed.ini",
}


# These older lists contain a mixed form with a colon but no hyphen
# ("H1:IMC_WFS_B_Q_YAW_OUT_DQ"), which matches neither format above.
KNOWN_BAD_NAMES = {
    "channelconfigs/add100high.ini",
    "channelconfigs/add100low.ini",
    "channelconfigs/add100mixed.ini",
    "channelconfigs/add200high.ini",
    "channelconfigs/add200low.ini",
    "channelconfigs/add200mixed.ini",
    "channelconfigs/add20high.ini",
    "channelconfigs/add20low.ini",
    "channelconfigs/add20mixed.ini",
    "channelconfigs/add400high.ini",
    "channelconfigs/add400low.ini",
    "channelconfigs/add400mixed.ini",
}


def _channel_list_params(known_bad, reason):
    for path in CHANNEL_LISTS:
        rel = str(path.relative_to(REPO_ROOT))
        marks = []
        if rel in known_bad:
            marks.append(pytest.mark.xfail(reason=reason, strict=True))
        yield pytest.param(path, id=rel, marks=marks)


@pytest.mark.parametrize(
    "path",
    list(_channel_list_params(KNOWN_BAD_NAMES, "mixed-format channel names")),
)
def test_channel_names_look_valid(path):
    for chan in _read_channels(path):
        assert DETECTOR_NAME.match(chan) or NPZ_KEY_NAME.match(
            chan
        ), f"bad channel name {chan!r}"


@pytest.mark.parametrize("path", CHANNEL_LISTS, ids=_ids(CHANNEL_LISTS))
class TestChannelLists:
    def test_target_channel_is_first(self, path):
        channels = _read_channels(path)
        assert channels, "channel list is empty"
        # TimeSeriesDataset.read() treats the first channel as the target.
        assert channels[0] == TARGET_CHANNEL

    def test_matches_json_summary(self, path):
        summary = path.with_suffix(".json")
        if not summary.exists():
            pytest.skip("no JSON summary for this channel list")
        meta = json.loads(summary.read_text())
        channels = _read_channels(path)
        assert meta["target_channel"] == channels[0]
        assert meta["total_channels_including_target"] == len(channels)


@pytest.mark.parametrize(
    "path",
    list(_channel_list_params(KNOWN_DUPLICATES, "channel listed in two formats")),
)
def test_no_duplicate_channels(path):
    channels = _read_channels(path)
    seen = {}
    dupes = []
    for chan in channels:
        key = _canonical(chan)
        if key in seen:
            dupes.append((seen[key], chan))
        seen[key] = chan
    assert not dupes, f"{len(dupes)} duplicate channels, e.g. {dupes[:3]}"
