"""Project-wide configuration accessor.

Settings live in ``config.ini`` at the repo root. Two sections so far:

    [active]
    pack = default                                                 ; preset pack name

    [blender]
    exe_path = C:\\Program Files\\Blender Foundation\\Blender 4.1\\blender.exe

Files older than this revision used ``active_preset.ini`` (with only the
``[active]`` section). On first read the legacy name is migrated to
``config.ini`` automatically — the user doesn't have to do anything.

Public surface kept stable so existing imports keep working:
    repo_root, active_pack_name, active_pack_dir, npz_path,
    vertices_json_path, body_preset_settings_dir.

Added in this revision:
    get_blender_exe_path, set_blender_exe_path.
"""

from __future__ import annotations

import configparser
import os
import re
import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = _REPO_ROOT / "config.ini"
_LEGACY_INI_PATH = _REPO_ROOT / "active_preset.ini"
_DEFAULT_PACK = "default"
_DEFAULT_BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe"
_DEFAULT_DISPLAY_UNIT = "cm"          # cm | inch
_DEFAULT_ADULT_HEIGHT_M = 1.70        # used when the Pose Editor + receives an empty height field
_VALID_DISPLAY_UNITS = ("cm", "inch")


def repo_root() -> Path:
    """Repository root (the `ComfyUI-SAM3DBody_utills/` folder)."""
    return _REPO_ROOT


# ---------------------------------------------------------------------------
# Internal: read/write config.ini, with one-shot migration from the legacy
# ``active_preset.ini`` filename.
# ---------------------------------------------------------------------------

def _read_config() -> configparser.ConfigParser:
    cp = configparser.ConfigParser()
    if _CONFIG_PATH.is_file():
        try:
            cp.read(_CONFIG_PATH, encoding="utf-8")
        except Exception as exc:
            print(f"[SAM3DBody] config.ini parse failed: {exc}; using defaults")
        return cp
    # Legacy migration: an older install only has ``active_preset.ini``.
    # Read its contents, then write them out as ``config.ini`` so subsequent
    # calls hit the modern path. The legacy file is renamed to .bak rather
    # than deleted so a worried user can roll back manually.
    if _LEGACY_INI_PATH.is_file():
        try:
            cp.read(_LEGACY_INI_PATH, encoding="utf-8")
        except Exception as exc:
            print(f"[SAM3DBody] {_LEGACY_INI_PATH.name} parse failed: {exc}")
        try:
            _write_config(cp)
            backup = _LEGACY_INI_PATH.with_suffix(".ini.bak")
            try:
                if backup.exists():
                    backup.unlink()
                _LEGACY_INI_PATH.rename(backup)
                print(f"[SAM3DBody] migrated {_LEGACY_INI_PATH.name} → "
                      f"{_CONFIG_PATH.name} (old file kept as {backup.name})")
            except Exception as exc:
                print(f"[SAM3DBody] migration write OK but rename failed: {exc}")
        except Exception as exc:
            print(f"[SAM3DBody] migration to config.ini failed: {exc}")
    return cp


def _write_config(cp: configparser.ConfigParser) -> None:
    """Persist ``cp`` to ``config.ini``, ensuring the file gets the
    standard explanatory header on (re)creation."""
    header = (
        "; SAM3DBody runtime configuration.\n"
        ";\n"
        "; [active]  pack                   = directory name under presets/ that supplies\n"
        ";                                    face_blendshapes.npz, mhr_reference_vertices.json,\n"
        ";                                    and body_preset_settings/*.json.\n"
        "; [blender] exe_path               = absolute path to blender(.exe). Used by the\n"
        ";                                    FBX/BVH export nodes. Updated automatically\n"
        ";                                    whenever an export node runs with a new path,\n"
        ";                                    so newly-added export nodes inherit the latest\n"
        ";                                    working location as their UI default.\n"
        "; [units]   display                = cm | inch. Display unit for height inputs in\n"
        ";                                    the Pose Editor +. Internal math is always m.\n"
        ";           default_adult_height_m = float (meters). Fallback height when a person's\n"
        ";                                    height field is left blank.\n"
        "\n"
    )
    # Make sure the canonical sections exist so a fresh write isn't empty.
    if not cp.has_section("active"):
        cp.add_section("active")
    cp["active"].setdefault("pack", _DEFAULT_PACK)
    if not cp.has_section("blender"):
        cp.add_section("blender")
    cp["blender"].setdefault("exe_path", _DEFAULT_BLENDER_EXE)
    if not cp.has_section("units"):
        cp.add_section("units")
    cp["units"].setdefault("display", _DEFAULT_DISPLAY_UNIT)
    cp["units"].setdefault("default_adult_height_m", str(_DEFAULT_ADULT_HEIGHT_M))

    with _CONFIG_PATH.open("w", encoding="utf-8") as f:
        f.write(header)
        cp.write(f)


def _set_kv(section: str, key: str, value: str) -> None:
    """Update a single ``[section] key = value`` pair in config.ini."""
    cp = _read_config()
    if not cp.has_section(section):
        cp.add_section(section)
    cp[section][key] = value
    _write_config(cp)


# ---------------------------------------------------------------------------
# [active] pack
# ---------------------------------------------------------------------------

def active_pack_name() -> str:
    """Read the active pack name. Falls back to ``default`` if the ini is
    missing, malformed, or the named pack folder doesn't exist on disk."""
    name = _DEFAULT_PACK
    cp = _read_config()
    candidate = cp.get("active", "pack", fallback=_DEFAULT_PACK).strip()
    if candidate:
        name = candidate
    # Final safety — fall back to default if the named pack isn't on disk.
    if not (_REPO_ROOT / "presets" / name).is_dir():
        fallback_dir = _REPO_ROOT / "presets" / _DEFAULT_PACK
        if fallback_dir.is_dir() and name != _DEFAULT_PACK:
            print(f"[SAM3DBody] preset pack '{name}' not found under "
                  f"{_REPO_ROOT / 'presets'}; falling back to '{_DEFAULT_PACK}'")
            name = _DEFAULT_PACK
    return name


def active_pack_dir() -> Path:
    """Absolute path to the active preset pack's folder."""
    return _REPO_ROOT / "presets" / active_pack_name()


def npz_path() -> Path:
    return active_pack_dir() / "face_blendshapes.npz"


def vertices_json_path(object_name: str) -> Path:
    return active_pack_dir() / f"{object_name}_vertices.json"


def body_preset_settings_dir() -> Path:
    return active_pack_dir() / "body_preset_settings"


# ---------------------------------------------------------------------------
# [blender] exe_path
# ---------------------------------------------------------------------------

def get_blender_exe_path() -> str:
    """Return the configured Blender executable path, or the project default
    if the ini hasn't been written yet. Always returns a non-empty string —
    callers can use the value directly as a subprocess argv[0]."""
    found = find_blender_exe()
    if found:
        return found
    cp = _read_config()
    raw = cp.get("blender", "exe_path", fallback=_DEFAULT_BLENDER_EXE).strip()
    return raw or _DEFAULT_BLENDER_EXE


def clean_blender_exe_path(raw: str | None) -> str:
    """Strip whitespace + a single layer of surrounding quotes from a
    user-typed Blender path.

    Windows users often paste paths with quotes around them (the format
    Explorer's "Copy as path" emits, e.g. ``"C:\\Program Files\\Blender
    Foundation\\Blender 4.1\\blender.exe"``). Both ``'foo'`` and ``"foo"``
    wrappers are stripped; backslashes inside are kept verbatim since
    ``subprocess`` accepts either separator on Windows."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def set_blender_exe_path(path: str) -> None:
    """Persist ``path`` as the new ``[blender] exe_path``. No-op if ``path``
    is empty / whitespace, or already equal to the stored value (so nodes
    can call this unconditionally on every execute without churning the
    file). Surrounding quotes are stripped (see ``clean_blender_exe_path``);
    tilde and environment variables are NOT expanded — the cleaned value
    travels through the export nodes verbatim."""
    new = clean_blender_exe_path(path)
    if not new:
        return
    if _blender_from_env():
        # The environment variable is the source of truth (e.g. on a server);
        # leave the tracked config.ini untouched.
        return
    cp = _read_config()
    cur = cp.get("blender", "exe_path", fallback="").strip()
    if cur == new:
        return
    _set_kv("blender", "exe_path", new)


# ---------------------------------------------------------------------------
# Finding a Blender that exists on this machine
#
# A workflow stores the Blender path as a plain string, so a workflow made on
# Windows carries "C:/Program Files/..." to a Linux server, and config.ini (a
# tracked file) is reset to the Blender 4.1 default on every update. Before
# Blender is started, the path is therefore checked and, if it does not exist,
# replaced by the first one that does:
#   1. the path given to the node
#   2. the environment variable SAM3DBODY_BLENDER_EXE (or BLENDER_EXE)
#   3. config.ini [blender] exe_path
#   4. `blender` on PATH
#   5. the usual install folders (newest version first)
# ---------------------------------------------------------------------------

_BLENDER_ENV_VARS = ("SAM3DBODY_BLENDER_EXE", "BLENDER_EXE")


def _blender_from_env() -> str:
    for var in _BLENDER_ENV_VARS:
        value = clean_blender_exe_path(os.environ.get(var))
        if value:
            return value
    return ""


def _version_key(path: Path) -> tuple:
    """Sort key for ".../Blender 4.5/blender.exe" or ".../blender-4.1.1-linux-x64/blender"."""
    numbers = re.findall(r"\d+", path.parent.name)
    return tuple(int(n) for n in numbers[:3])


def _installed_blenders() -> list[str]:
    """Blender executables in the usual install folders, newest first."""
    found: list[Path] = []
    if sys.platform == "win32":
        for env in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(env)
            if base:
                found += Path(base).glob("Blender Foundation/Blender */blender.exe")
                found += Path(base).glob("Programs/Blender Foundation/Blender */blender.exe")
    elif sys.platform == "darwin":
        found.append(Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    else:
        for base in ("/opt", "/usr/local", str(Path.home()), str(Path.home() / ".local" / "opt")):
            found += Path(base).glob("blender*/blender")
    existing = [p for p in found if p.is_file()]
    existing.sort(key=_version_key, reverse=True)
    return [str(p) for p in existing]


def _blender_candidates(preferred: str | None = None) -> list[str]:
    cp = _read_config()
    candidates = [
        clean_blender_exe_path(preferred),
        _blender_from_env(),
        clean_blender_exe_path(cp.get("blender", "exe_path", fallback="")),
        shutil.which("blender") or "",
    ]
    return [c for c in candidates if c] + _installed_blenders()


def find_blender_exe(preferred: str | None = None) -> str:
    """The first Blender executable that exists, trying ``preferred`` first
    (see the order above). Returns "" when none is found."""
    for candidate in _blender_candidates(preferred):
        if Path(candidate).is_file():
            return candidate
        resolved = shutil.which(candidate)  # a bare command name such as "blender"
        if resolved:
            return resolved
    return ""


def resolve_blender_exe(preferred: str | None = None) -> str:
    """Like ``find_blender_exe`` but raises a readable error when Blender is
    missing, instead of a bare "file not found" from subprocess."""
    exe = find_blender_exe(preferred)
    if exe:
        given = clean_blender_exe_path(preferred)
        if given and given != exe:
            print(f"[SAM3DBody] Blender not found at {given!r}; using {exe!r}")
        return exe
    tried = ", ".join(repr(c) for c in _blender_candidates(preferred)) or "(nothing)"
    raise FileNotFoundError(
        "[SAM3DBody] Blender was not found. Install Blender 4.1 or newer and either put its path in the "
        "node's blender_exe field, or set the environment variable SAM3DBODY_BLENDER_EXE "
        f"(useful on a server). Tried: {tried}"
    )


# Convenience constant for callers that want the hard-coded fallback
# without having to recompute it (e.g., for tooltips).
DEFAULT_BLENDER_EXE = _DEFAULT_BLENDER_EXE


# ---------------------------------------------------------------------------
# [units] display / default_adult_height_m
# ---------------------------------------------------------------------------

def get_display_unit() -> str:
    """``"cm"`` or ``"inch"`` — the unit used for height inputs in the Multi
    Pose Editor's UI. Internal math always uses meters; this is purely a
    display preference. Falls back to ``"cm"`` for any unrecognised value."""
    cp = _read_config()
    raw = cp.get("units", "display", fallback=_DEFAULT_DISPLAY_UNIT).strip().lower()
    return raw if raw in _VALID_DISPLAY_UNITS else _DEFAULT_DISPLAY_UNIT


def set_display_unit(unit: str) -> None:
    """Persist ``"cm"`` or ``"inch"`` as the new display unit. Anything else
    is rejected silently (caller-side validation should have already caught
    bad input)."""
    new = (unit or "").strip().lower()
    if new not in _VALID_DISPLAY_UNITS:
        return
    cp = _read_config()
    cur = cp.get("units", "display", fallback="").strip().lower()
    if cur == new:
        return
    _set_kv("units", "display", new)


def get_default_adult_height_m() -> float:
    """Default height (meters) used when the user leaves a person's height
    field empty in the Pose Editor +."""
    cp = _read_config()
    raw = cp.get("units", "default_adult_height_m",
                 fallback=str(_DEFAULT_ADULT_HEIGHT_M)).strip()
    try:
        v = float(raw)
    except ValueError:
        return _DEFAULT_ADULT_HEIGHT_M
    # Clamp to a generous-but-sane band so a typo doesn't break inference.
    if not (0.3 <= v <= 3.0):
        return _DEFAULT_ADULT_HEIGHT_M
    return v


DEFAULT_DISPLAY_UNIT = _DEFAULT_DISPLAY_UNIT
DEFAULT_ADULT_HEIGHT_M = _DEFAULT_ADULT_HEIGHT_M
VALID_DISPLAY_UNITS = _VALID_DISPLAY_UNITS
