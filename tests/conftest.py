"""Shared fixtures for the test suite.

Everything here runs on CPU with small synthetic signals, so the suite
needs no detector data and no GPU.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The three packages carry their own copies of signal.py and criterion.py.
# Tests for those modules run against every copy.
PACKAGES = ["deepclean", "deepcleanhybrid", "perchannelcnn"]


@pytest.fixture
def fs():
    """Sampling rate used by the synthetic signals (Hz)."""
    return 2048


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def make_sine(freq, fs, duration, amp=1.0, phase=0.0):
    """Return a pure sine wave as a float64 numpy array."""
    t = np.arange(int(duration * fs)) / fs
    return amp * np.sin(2 * np.pi * freq * t + phase)
