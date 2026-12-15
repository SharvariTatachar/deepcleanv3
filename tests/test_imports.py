"""Check that every package module imports and that duplicated files match."""

import filecmp
import importlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["deepclean", "deepcleanhybrid", "perchannelcnn"]

# Modules that need optional pieces which are not in the repo.
OPTIONAL = {
    # Imports cls_sandbox.nanotabicl, an unregistered git submodule.
    "deepcleanhybrid.model.hybrid_agg": "cls_sandbox.nanotabicl.model",
}


def _modules():
    for pkg in PACKAGES:
        for path in sorted((REPO_ROOT / pkg).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).with_suffix("")
            yield ".".join(rel.parts)


@pytest.mark.parametrize("module", list(_modules()))
def test_module_imports(module):
    if module in OPTIONAL:
        pytest.importorskip(OPTIONAL[module])
    importlib.import_module(module)


# signal.py and criterion.py are copied into each package. If one copy is
# edited, the others should be updated too (or the copies merged into one
# shared module). This test flags the drift.
@pytest.mark.parametrize("filename", ["signal.py", "criterion.py"])
@pytest.mark.parametrize("other", PACKAGES[1:])
def test_shared_files_have_not_drifted(filename, other):
    a = REPO_ROOT / PACKAGES[0] / filename
    b = REPO_ROOT / other / filename
    assert filecmp.cmp(
        a, b, shallow=False
    ), f"{a.relative_to(REPO_ROOT)} and {b.relative_to(REPO_ROOT)} differ"
