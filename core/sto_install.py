"""Locate Star Trek Online installs (Steam, Arc / Cryptic launcher, common folders) and their shard piggs folders."""

from __future__ import annotations

import os
import re
import string
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

STO_STEAM_APP_ID = "9900"

# Shards in the order auto-detection prefers them. "Playtest" is the Tribble test server.
SHARD_ORDER = ("Live", "Playtest", "Tribble", "Redshirt")

# Standard STO install paths, kept as the first guesses and as the preferences default.
CANDIDATE_PIGGS_DIRS = (
    r"G:\SteamLibrary\steamapps\common\Star Trek Online\Star Trek Online\Live\piggs",
    r"C:\Program Files (x86)\Steam\steamapps\common\Star Trek Online\Star Trek Online\Live\piggs",
    r"C:\Program Files\Star Trek Online\Star Trek Online\Live\piggs",
    r"C:\Users\Public\Games\Cryptic Studios\Star Trek Online\Live\piggs",
)

# Install roots relative to a drive letter, tried on every drive that exists.
_DRIVE_RELATIVE_ROOTS = (
    r"SteamLibrary\steamapps\common\Star Trek Online",
    r"Steam\steamapps\common\Star Trek Online",
    r"Program Files (x86)\Steam\steamapps\common\Star Trek Online",
    r"Program Files\Steam\steamapps\common\Star Trek Online",
    r"Games\Steam\steamapps\common\Star Trek Online",
    r"Games\SteamLibrary\steamapps\common\Star Trek Online",
    r"Program Files (x86)\Arc Games\Star Trek Online",
    r"Program Files\Arc Games\Star Trek Online",
    r"Arc Games\Star Trek Online",
    r"Program Files (x86)\Perfect World Entertainment\Star Trek Online_en",
    r"Program Files\Perfect World Entertainment\Star Trek Online_en",
    r"Program Files (x86)\Cryptic Studios\Star Trek Online",
    r"Program Files\Cryptic Studios\Star Trek Online",
    r"Cryptic Studios\Star Trek Online",
    r"Games\Star Trek Online",
    r"Star Trek Online",
)

# Registry trees searched for any value that points at an STO folder (Arc, Cryptic launcher, PWE).
_LAUNCHER_REGISTRY_TREES = (
    ("HKLM", r"SOFTWARE\WOW6432Node\Perfect World Entertainment"),
    ("HKLM", r"SOFTWARE\Perfect World Entertainment"),
    ("HKCU", r"Software\Perfect World Entertainment"),
    ("HKLM", r"SOFTWARE\WOW6432Node\Arc Games"),
    ("HKLM", r"SOFTWARE\Arc Games"),
    ("HKCU", r"Software\Arc Games"),
    ("HKLM", r"SOFTWARE\WOW6432Node\Cryptic Studios"),
    ("HKLM", r"SOFTWARE\Cryptic Studios"),
    ("HKCU", r"Software\Cryptic Studios"),
    ("HKLM", r"SOFTWARE\WOW6432Node\Cryptic"),
    ("HKLM", r"SOFTWARE\Cryptic"),
    ("HKCU", r"Software\Cryptic"),
)

_UNINSTALL_TREES = (
    ("HKLM", r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
    ("HKLM", r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    ("HKCU", r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
)

_STO_NAME = "star trek online"


@dataclass(frozen=True, slots=True)
class StoInstall:
    """One shard's ``piggs`` folder: the directory StoVfs opens."""

    piggs_dir: str
    shard: str
    source: str


# --------------------------------------------------------------------------- VDF


_VDF_TOKEN_RE = re.compile(r'"((?:[^"\\]|\\.)*)"|([{}])|//[^\n]*')


def parse_vdf(text: str) -> Dict[str, object]:
    """Parse Valve's KeyValues text format (``libraryfolders.vdf``, ``*.acf``) into nested dicts.

    Keys are kept as written; values are strings or dicts. Malformed input yields whatever parsed cleanly.
    """
    tokens: List[Tuple[str, str]] = []
    for m in _VDF_TOKEN_RE.finditer(text):
        if m.group(1) is not None:
            tokens.append(("s", re.sub(r"\\(.)", r"\1", m.group(1))))
        elif m.group(2) is not None:
            tokens.append((m.group(2), ""))
    pos = 0

    def _block() -> Dict[str, object]:
        nonlocal pos
        out: Dict[str, object] = {}
        while pos < len(tokens):
            kind, val = tokens[pos]
            if kind == "}":
                pos += 1
                return out
            if kind != "s":
                pos += 1
                continue
            pos += 1
            if pos >= len(tokens):
                break
            nkind, nval = tokens[pos]
            if nkind == "{":
                pos += 1
                out[val] = _block()
            elif nkind == "s":
                pos += 1
                out[val] = nval
            # a stray '}' after a key ends the block on the next loop
        return out

    return _block()


def steam_library_paths(steam_root: str) -> List[str]:
    """Steam library folders listed in ``<steam_root>/steamapps/libraryfolders.vdf`` (root included)."""
    libs: List[str] = [steam_root]
    for rel in ("steamapps/libraryfolders.vdf", "config/libraryfolders.vdf"):
        vdf_path = os.path.join(steam_root, rel)
        try:
            with open(vdf_path, "r", encoding="utf-8", errors="replace") as fh:
                data = parse_vdf(fh.read())
        except OSError:
            continue
        root = next((v for k, v in data.items() if k.lower() == "libraryfolders" and isinstance(v, dict)), None)
        if root is None:
            continue
        for key, val in root.items():
            if not key.isdigit():
                continue
            if isinstance(val, dict):  # current format: "0" { "path" "D:\\Steam" ... }
                path = next((v for k, v in val.items() if k.lower() == "path" and isinstance(v, str)), "")
            else:  # old format: "1" "E:\\SteamLibrary"
                path = val
            if path:
                libs.append(path)
    return _dedupe_paths(libs)


def _steam_app_dirs(library: str) -> List[str]:
    """STO install folders inside one Steam library (from the app manifest, then the usual name)."""
    out: List[str] = []
    acf = os.path.join(library, "steamapps", f"appmanifest_{STO_STEAM_APP_ID}.acf")
    try:
        with open(acf, "r", encoding="utf-8", errors="replace") as fh:
            state = parse_vdf(fh.read())
        app = next((v for k, v in state.items() if k.lower() == "appstate" and isinstance(v, dict)), {})
        installdir = next((v for k, v in app.items() if k.lower() == "installdir" and isinstance(v, str)), "")
        if installdir:
            out.append(os.path.join(library, "steamapps", "common", installdir))
    except OSError:
        pass
    out.append(os.path.join(library, "steamapps", "common", "Star Trek Online"))
    return out


def _steam_roots() -> List[str]:
    roots: List[str] = []
    for hive, key, value in (
        ("HKCU", r"Software\Valve\Steam", "SteamPath"),
        ("HKLM", r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
        ("HKLM", r"SOFTWARE\Valve\Steam", "InstallPath"),
    ):
        val = _reg_value(hive, key, value)
        if val:
            roots.append(os.path.normpath(val))
    if sys.platform == "win32":
        roots.append(r"C:\Program Files (x86)\Steam")
        roots.append(r"C:\Program Files\Steam")
    else:
        home = os.path.expanduser("~")
        roots += [
            os.path.join(home, ".steam", "steam"),
            os.path.join(home, ".local", "share", "Steam"),
            os.path.join(home, ".var", "app", "com.valvesoftware.Steam", ".local", "share", "Steam"),
            os.path.join(home, "Library", "Application Support", "Steam"),
        ]
    return _dedupe_paths(roots)


# --------------------------------------------------------------------------- registry


def _reg_hive(name: str):
    import winreg  # noqa: PLC0415  (Windows only)

    return winreg.HKEY_LOCAL_MACHINE if name == "HKLM" else winreg.HKEY_CURRENT_USER


def _reg_value(hive: str, key: str, value: str) -> Optional[str]:
    if sys.platform != "win32":
        return None
    try:
        import winreg  # noqa: PLC0415

        with winreg.OpenKey(_reg_hive(hive), key) as k:
            val, _typ = winreg.QueryValueEx(k, value)
        return str(val) if val else None
    except OSError:
        return None


def _reg_walk(hive: str, key: str, max_depth: int = 4) -> Iterator[Tuple[str, str, object]]:
    """Yield ``(subkey_path, value_name, data)`` for every value under ``key`` (depth-limited)."""
    if sys.platform != "win32":
        return
    import winreg  # noqa: PLC0415

    def _walk(path: str, depth: int) -> Iterator[Tuple[str, str, object]]:
        try:
            k = winreg.OpenKey(_reg_hive(hive), path)
        except OSError:
            return
        with k:
            i = 0
            while True:
                try:
                    name, data, _typ = winreg.EnumValue(k, i)
                except OSError:
                    break
                yield path, name, data
                i += 1
            if depth >= max_depth:
                return
            subs: List[str] = []
            i = 0
            while True:
                try:
                    subs.append(winreg.EnumKey(k, i))
                except OSError:
                    break
                i += 1
        for sub in subs:
            yield from _walk(f"{path}\\{sub}", depth + 1)

    yield from _walk(key, 0)


def _launcher_registry_dirs() -> List[str]:
    """Folders that Arc / Cryptic launcher / uninstall registry values point at for STO."""
    out: List[str] = []
    for hive, tree in _LAUNCHER_REGISTRY_TREES:
        for _path, _name, data in _reg_walk(hive, tree):
            if isinstance(data, str) and _STO_NAME in data.lower():
                out.append(_strip_exe(data))
    for hive, tree in _UNINSTALL_TREES:
        groups: Dict[str, Dict[str, object]] = {}
        for path, name, data in _reg_walk(hive, tree, max_depth=1):
            groups.setdefault(path, {})[name.lower()] = data
        for vals in groups.values():
            disp = str(vals.get("displayname", "")).lower()
            if _STO_NAME not in disp:
                continue
            for field in ("installlocation", "inno setup: app path", "displayicon", "uninstallstring"):
                data = vals.get(field)
                if isinstance(data, str) and data.strip():
                    out.append(_strip_exe(data))
    return _dedupe_paths(out)


def _strip_exe(value: str) -> str:
    """Turn a registry value (folder, quoted exe path, or command line) into a folder path."""
    v = value.strip()
    if v.startswith('"'):
        end = v.find('"', 1)
        v = v[1:end] if end > 0 else v[1:]
    else:
        low = v.lower()
        cut = low.find(".exe")
        if cut >= 0:
            v = v[: cut + 4]
    v = v.split(",")[0].strip()
    if v.lower().endswith(".exe"):
        v = os.path.dirname(v)
    return os.path.normpath(v) if v else v


# --------------------------------------------------------------------------- piggs search


def _is_piggs_dir(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "bins.hogg"))


def piggs_dirs_under(root: str, max_depth: int = 3) -> List[Tuple[str, str]]:
    """Find ``(piggs_dir, shard)`` pairs at most ``max_depth`` folders below ``root``.

    The usual layout is ``<root>/Star Trek Online/<Shard>/piggs``; ``root`` may also be a shard folder or a
    piggs folder itself.
    """
    found: List[Tuple[str, str]] = []
    if not root or not os.path.isdir(root):
        return found
    if os.path.basename(os.path.normpath(root)).lower() == "piggs" and _is_piggs_dir(root):
        return [(os.path.normpath(root), _shard_of(root))]

    def _walk(path: str, depth: int) -> None:
        try:
            with os.scandir(path) as it:
                subdirs = [e for e in it if e.is_dir(follow_symlinks=False)]
        except OSError:
            return
        for e in subdirs:
            if e.name.lower() == "piggs":
                if _is_piggs_dir(e.path):
                    found.append((os.path.normpath(e.path), _shard_of(e.path)))
            elif depth < max_depth:
                _walk(e.path, depth + 1)

    _walk(root, 1)
    return found


def _shard_of(piggs_dir: str) -> str:
    return os.path.basename(os.path.dirname(os.path.normpath(piggs_dir))) or "?"


def _existing_drives() -> List[str]:
    if sys.platform != "win32":
        return []
    return [f"{d}:\\" for d in string.ascii_uppercase if os.path.isdir(f"{d}:\\")]


def _candidate_roots() -> Iterator[Tuple[str, str]]:
    """Yield ``(root, source)`` pairs, most specific evidence first."""
    for cand in CANDIDATE_PIGGS_DIRS:
        yield cand, "known path"
    for steam_root in _steam_roots():
        for lib in steam_library_paths(steam_root):
            for app_dir in _steam_app_dirs(lib):
                yield app_dir, "Steam library"
    for d in _launcher_registry_dirs():
        yield d, "launcher registry"
    for drive in _existing_drives():
        for rel in _DRIVE_RELATIVE_ROOTS:
            yield os.path.join(drive, rel), "common folder"


def find_sto_installs(extra_roots: Iterable[str] = ()) -> List[StoInstall]:
    """Every STO shard ``piggs`` folder that can be found, Live first.

    Sources, in order: the known default paths, Steam libraries (``libraryfolders.vdf`` and the app
    manifest), Arc / Cryptic launcher and uninstall registry values, and common folders on each drive.
    """
    seen: set[str] = set()
    found: List[StoInstall] = []
    roots = [(r, "given") for r in extra_roots]
    for root, source in [*roots, *_candidate_roots()]:
        for piggs, shard in piggs_dirs_under(root):
            key = os.path.normcase(os.path.realpath(piggs))
            if key in seen:
                continue
            seen.add(key)
            found.append(StoInstall(piggs, shard, source))
    order = {s.lower(): i for i, s in enumerate(SHARD_ORDER)}
    found.sort(key=lambda inst: order.get(inst.shard.lower(), len(order)))  # stable: keeps source order
    return found


def autodetect_piggs_dir(shard: Optional[str] = None) -> Optional[str]:
    """The best ``piggs`` folder: the requested shard if found, else Live, else any shard."""
    for cand in CANDIDATE_PIGGS_DIRS:  # fast path, no registry or drive scan
        if (shard is None or _shard_of(cand).lower() == shard.lower()) and _is_piggs_dir(cand):
            return cand
    installs = find_sto_installs()
    if shard:
        for inst in installs:
            if inst.shard.lower() == shard.lower():
                return inst.piggs_dir
    return installs[0].piggs_dir if installs else None


# --------------------------------------------------------------------------- launcher patch state


def patch_trivia(piggs_dir: str) -> Dict[str, str]:
    """``Trivia <key> <value>`` lines of the launcher's ``<shard>/.patch/patch_trivia.txt`` (empty if absent).

    Holds the patch name (``PatchName``, e.g. ``ST.374.20261101a.22``), its time and ``PatchComplete``.
    """
    path = os.path.join(os.path.dirname(os.path.normpath(piggs_dir)), ".patch", "patch_trivia.txt")
    out: Dict[str, str] = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.strip().split(None, 2)
                if len(parts) >= 2 and parts[0] == "Trivia":
                    out[parts[1]] = parts[2].strip().strip('"') if len(parts) > 2 else ""
    except OSError:
        pass
    return out


def is_required_only_install(piggs_dir: str) -> bool:
    """True when the launcher installed only the files the game needs to start (``PatchComplete RequiredOnly``).

    Such an install lacks most maps (and the environment textures and ambient sounds they use): the
    client downloads them when a player first visits them.
    """
    return patch_trivia(piggs_dir).get("PatchComplete", "").lower() == "requiredonly"


def _dedupe_paths(paths: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for p in paths:
        if not p:
            continue
        key = os.path.normcase(os.path.normpath(p))
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out
