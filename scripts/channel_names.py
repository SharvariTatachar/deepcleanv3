"""Helpers for converting between the two channel-name formats in this repo.

Detector form:  H1:ASC-INP1_Y_OUT_DQ    (used in channel lists and combined NPZs)
NPZ-key form:   H1_ASC_INP1_Y_OUT_DQ    (used for per-channel NPZ file names)

Compare channels with ``canonical()`` so the same channel written in either
form is treated as one channel.
"""

import re

_DETECTOR_NAME = re.compile(r"^[A-Z]\d:[A-Z0-9]+-\S+$")


def canonical(channel: str) -> str:
    """Format-independent key, e.g. ``H1_ASC_INP1_Y_OUT_DQ``."""
    return channel.strip().replace(":", "_").replace("-", "_").upper()


def to_detector_name(channel: str) -> str:
    """Convert any supported form to the detector form ``IFO:SUBSYS-REST``.

    Accepts the detector form (returned unchanged), the NPZ-key form
    (``H1_ASC_INP1_Y_OUT_DQ``) and the colon-only form
    (``H1:ASC_INP1_Y_OUT_DQ``). The subsystem is the first token after the
    interferometer prefix; LIGO subsystem names contain no underscores.
    """
    channel = channel.strip()
    if channel.endswith(".npz"):
        channel = channel[: -len(".npz")]
    if _DETECTOR_NAME.match(channel):
        return channel

    if ":" in channel:
        ifo, rest = channel.split(":", 1)
    else:
        ifo, sep, rest = channel.partition("_")
        if not sep:
            raise ValueError(f"Cannot parse channel name {channel!r}")

    subsystem, sep, tail = rest.replace("-", "_").partition("_")
    if not sep or not subsystem or not tail:
        raise ValueError(f"Cannot parse channel name {channel!r}")

    return f"{ifo}:{subsystem}-{tail}"


def to_npz_name(channel: str) -> str:
    """Per-channel NPZ file name, e.g. ``H1_ASC_INP1_Y_OUT_DQ.npz``."""
    return channel.replace(":", "_").replace("-", "_") + ".npz"
