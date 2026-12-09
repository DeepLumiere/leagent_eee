"""Local and AI-generated EveryEvalEver adapters owned by ``leagent_eee``.

All generated adapters and their companion ``<adapter_key>_benchmark.json``
metadata cards live in this directory rather than under ``every_eval_ever/``.
"""

from __future__ import annotations

from pathlib import Path

ADAPTERS_DIR: Path = Path(__file__).resolve().parent


def list_local_adapter_keys(adapter_dir: Path | None = None) -> list[str]:
    """Return discovered adapter keys under ``adapter_dir`` (default: this package)."""
    root = adapter_dir or ADAPTERS_DIR
    if not root.is_dir():
        return []
    keys: set[str] = set()
    for p in root.iterdir():
        if p.is_file() and p.name.endswith('_adapter.py'):
            keys.add(p.name[: -len('_adapter.py')])
        elif p.is_dir() and (p / 'adapter.py').is_file():
            keys.add(p.name)
    return sorted(keys)


__all__ = ['ADAPTERS_DIR', 'list_local_adapter_keys']
