"""Non-destructive maintenance helpers for auditing adapters and recovering transient rejections."""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any

from leagent_eee.adapter_verifier import verify_adapter_code
from leagent_eee.onboard import _is_transient_failure


def audit_adapters_dir(adapters_dir: Path) -> dict[str, Any]:
    """Audit both canonical ``<key>/adapter.py`` and legacy flat ``*_adapter.py`` scripts."""
    scripts = sorted(
        list(adapters_dir.glob('*_adapter.py'))
        + list(adapters_dir.glob('*/adapter.py'))
    )
    passed: list[str] = []
    failed: dict[str, list[str]] = {}
    for script in scripts:
        code = script.read_text(encoding='utf-8', errors='replace')
        rep = verify_adapter_code(code, strict_helpers=True)
        rel = script.relative_to(adapters_dir).as_posix()
        if rep.passed:
            passed.append(rel)
        else:
            failed[rel] = rep.errors
    return {
        'total': len(scripts),
        'passed': len(passed),
        'failed': len(failed),
        'passed_files': passed,
        'failed_files': failed,
    }


def find_transient_rejections(reviewed_path: Path) -> list[dict[str, Any]]:
    """Return entries in ``reviewed.json`` wrongly marked ``rejected`` due to transient errors."""
    data = json.loads(reviewed_path.read_text(encoding='utf-8'))
    items = data.get('items') if isinstance(data, dict) else {}
    if not isinstance(items, dict):
        return []
    recoverable: list[dict[str, Any]] = []
    for key, entry in items.items():
        if not isinstance(entry, dict):
            continue
        if entry.get('decision') == 'rejected' and _is_transient_failure(str(entry.get('reason') or '')):
            recoverable.append({'key': key, **entry})
    return recoverable


def find_duplicate_models(models_path: Path) -> dict[str, list[str]]:
    """Return normalized model names mapping to multiple distinct IDs in ``models.json``."""
    data = json.loads(models_path.read_text(encoding='utf-8'))
    models = data.get('models', data) if isinstance(data, dict) else {}
    by_norm: dict[str, list[str]] = collections.defaultdict(list)
    if isinstance(models, dict):
        for mid, card in models.items():
            if not isinstance(card, dict):
                continue
            name = str(card.get('name') or mid).strip().lower()
            norm = re.sub(r'[^a-z0-9]+', '', name)
            if norm:
                by_norm[norm].append(str(card.get('id') or mid))
    return {k: v for k, v in sorted(by_norm.items()) if len(v) > 1}
