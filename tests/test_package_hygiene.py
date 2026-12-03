"""Repository hygiene: the package holds code only, no device data.

Checked in the package sources, tests, tools and top-level project files:

* no local user paths (``C:\\Users\\...``, ``/home/...``, cloud-drive folders);
* no calendar dates in comments or docstrings (dated lab notes belong with the device, not here);
* no word from ``QQEA_FORBIDDEN_WORDS`` (``;``-separated, set on the device side: device names, user names, ...), so this
  public test does not have to name them.

Vendored third-party code (``src/qqea/schedules/clifford``) is skipped. ``CHANGELOG.md`` may carry release dates.
Also: the version has one source, ``qqea.__version__``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCAN = [ROOT / "src", ROOT / "tests", ROOT / "tools", ROOT / "README.md", ROOT / "pyproject.toml", ROOT / "environment.yml"]
SKIP = [ROOT / "src" / "qqea" / "schedules" / "clifford", Path(__file__).resolve()]
SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".json", ".txt", ".cfg", ".ini", ".sh"}

MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*"
PATTERNS = {
    "local user path": re.compile(r"[A-Za-z]:[\\/]+Users[\\/]|/home/[A-Za-z0-9_.-]+/|Google Drive|OneDrive|Dropbox", re.I),
    "calendar date": re.compile(rf"\b20\d\d-[01]\d-[0-3]\d\b|\b[0-3]?\d {MONTH} 20\d\d\b|\b{MONTH} [0-3]?\d,? 20\d\d\b"),
}


def _files():
    for base in SCAN:
        paths = [base] if base.is_file() else sorted(base.rglob("*")) if base.exists() else []
        for p in paths:
            if p.is_file() and p.suffix in SUFFIXES and "__pycache__" not in p.parts and not any(
                    p == s or s in p.parents for s in SKIP):
                yield p


def _hits(pattern):
    out = []
    for p in _files():
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if pattern.search(line):
                out.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()[:120]}")
    return out


@pytest.mark.parametrize("kind", list(PATTERNS))
def test_no_device_data(kind):
    hits = _hits(PATTERNS[kind])
    assert not hits, f"{kind} found:\n" + "\n".join(hits[:20])


def test_no_forbidden_words():
    words = [w.strip() for w in os.environ.get("QQEA_FORBIDDEN_WORDS", "").split(";") if w.strip()]
    if not words:
        pytest.skip("QQEA_FORBIDDEN_WORDS not set")
    hits = _hits(re.compile("|".join(re.escape(w) for w in words), re.I))
    assert not hits, "forbidden words found:\n" + "\n".join(hits[:20])


def test_version_has_one_source():
    """pyproject.toml takes the version from qqea.__version__ (setuptools dynamic), never a second literal."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^dynamic\s*=\s*\[[^]]*"version"', text, re.M) and 'version = {attr = "qqea.__version__"}' in text
    assert not re.search(r'^version\s*=\s*"', text, re.M)
    import qqea

    assert re.fullmatch(r"\d+\.\d+\.\d+", qqea.__version__)
