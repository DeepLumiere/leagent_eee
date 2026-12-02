"""Daily rotating audit of ``every_eval_ever.adapters.catalog``."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from every_eval_ever.adapters.catalog import ADAPTERS, LEGACY_ADAPTERS, AdapterSpec
from leagent_eee.state.hf_sync import StateStore


@dataclass(frozen=True)
class AdapterAuditEntry:
    key: str
    module: str
    runnable: bool
    cadence: str
    skip_if_unchanged: bool
    unrunnable_reason: str | None = None
    source_version: str | None = None
    probe_status: str = 'skipped'  # skipped | ok | unsupported | error
    probe_detail: str = ''


@dataclass(frozen=True)
class AdapterImprovementTicket:
    adapter_key: str
    module: str
    issue_type: str  # unrunnable | missing_source_version | probe_error
    detail: str
    created_at: str


@dataclass
class AdapterHealthReport:
    generated_at: str
    total_adapters: int
    runnable_count: int
    unrunnable_count: int
    legacy_adapters: list[str]
    entries: list[AdapterAuditEntry] = field(default_factory=list)
    tickets: list[AdapterImprovementTicket] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            'generated_at': self.generated_at,
            'total_adapters': self.total_adapters,
            'runnable_count': self.runnable_count,
            'unrunnable_count': self.unrunnable_count,
            'legacy_adapters': self.legacy_adapters,
            'entries': [asdict(e) for e in self.entries],
        }


def _probe_source_version(
    spec: AdapterSpec,
    *,
    timeout_s: int = 10,
) -> tuple[str, str | None, str]:
    """Run ``python -m <module> --emit-source-version`` safely."""
    cmd = [sys.executable, '-m', spec.module, *spec.extra_args, '--emit-source-version']
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ('error', None, f'Timed out after {timeout_s}s')
    except Exception as exc:
        return ('error', None, str(exc))

    if proc.returncode == 0:
        version = proc.stdout.strip()
        return ('ok', version or None, '')

    stderr_lower = proc.stderr.lower()
    if 'unrecognized arguments' in stderr_lower or '--emit-source-version' in stderr_lower:
        return ('unsupported', None, proc.stderr.strip()[:200])
    return ('error', None, (proc.stderr or proc.stdout).strip()[:200])


def audit_adapter_catalog(
    *,
    probe_source_version: bool = False,
    probe_limit: int = 10,
    state_store: StateStore | None = None,
    adapters: tuple[AdapterSpec, ...] | list[AdapterSpec] | None = None,
) -> AdapterHealthReport:
    """Scan ``ADAPTERS`` and emit health report + improvement tickets."""
    now = datetime.now(timezone.utc).isoformat()
    catalog = list(ADAPTERS if adapters is None else adapters)

    entries: list[AdapterAuditEntry] = []
    tickets: list[AdapterImprovementTicket] = []
    probed = 0

    for spec in catalog:
        probe_status = 'skipped'
        source_version: str | None = None
        probe_detail = ''

        if not spec.runnable:
            tickets.append(
                AdapterImprovementTicket(
                    adapter_key=spec.key,
                    module=spec.module,
                    issue_type='unrunnable',
                    detail=spec.unrunnable_reason or 'Marked runnable=False',
                    created_at=now,
                )
            )
        elif probe_source_version and probed < probe_limit:
            probed += 1
            probe_status, source_version, probe_detail = _probe_source_version(spec)
            if probe_status == 'unsupported' and spec.skip_if_unchanged:
                tickets.append(
                    AdapterImprovementTicket(
                        adapter_key=spec.key,
                        module=spec.module,
                        issue_type='missing_source_version',
                        detail='skip_if_unchanged=True but --emit-source-version unsupported',
                        created_at=now,
                    )
                )
            elif probe_status == 'error':
                tickets.append(
                    AdapterImprovementTicket(
                        adapter_key=spec.key,
                        module=spec.module,
                        issue_type='probe_error',
                        detail=probe_detail,
                        created_at=now,
                    )
                )

        entries.append(
            AdapterAuditEntry(
                key=spec.key,
                module=spec.module,
                runnable=spec.runnable,
                cadence=spec.cadence,
                skip_if_unchanged=spec.skip_if_unchanged,
                unrunnable_reason=spec.unrunnable_reason,
                source_version=source_version,
                probe_status=probe_status,
                probe_detail=probe_detail,
            )
        )

    runnable_count = sum(1 for e in entries if e.runnable)
    report = AdapterHealthReport(
        generated_at=now,
        total_adapters=len(entries),
        runnable_count=runnable_count,
        unrunnable_count=len(entries) - runnable_count,
        legacy_adapters=sorted(LEGACY_ADAPTERS),
        entries=entries,
        tickets=tickets,
    )

    if state_store is not None:
        state_store.write_json(
            'audits/adapter_health.json',
            report.to_dict(),
            commit_message=f'Update adapter health audit ({len(entries)} adapters)',
        )
        if tickets:
            state_store.append_jsonl(
                'audits/improvement_tickets.jsonl',
                [asdict(t) for t in tickets],
                commit_message=f'Append {len(tickets)} adapter improvement ticket(s)',
            )

    return report
