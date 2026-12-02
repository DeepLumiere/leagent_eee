"""Registry overlay: similar_names, org metadata, human approvals, and submitter_uid privacy."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from difflib import get_close_matches
from typing import Any

from leagent_eee.state.hf_sync import StateStore


@dataclass(frozen=True)
class OrganizationEntry:
    canonical_name: str
    logo_url: str = ''
    team_member_hf_ids: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class SemanticValidationResult:
    valid: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    resolved_developer: str | None = None
    pending_approval_ids: list[str] = field(default_factory=list)


BUILTIN_SIMILAR_NAMES: dict[str, dict[str, list[str]]] = {
    'harnesses': {
        'leagent_eee': ['leagent-eee'],
    },
}


class RegistryOverlay:
    """Manages ``registry_overlay/`` in ``deeplumiere/leagent_eee``."""

    def __init__(self, state_store: StateStore) -> None:
        self.store = state_store

    def get_or_create_submitter_uid(self, submitter_hf_id: str) -> str:
        """Map a private HF username to an opaque ``sub_<uuid4>`` identifier.

        The mapping is stored ONLY in ``deeplumiere/leagent_eee/registry_overlay/submitter_map.json``
        and never written to ``EEE_datastore``.
        """
        cleaned = submitter_hf_id.strip()
        if not cleaned:
            raise ValueError('submitter_hf_id must be non-empty')

        mapping: dict[str, str] = self.store.read_json(
            'registry_overlay/submitter_map.json',
            default={},
        ) or {}
        if cleaned in mapping:
            return mapping[cleaned]

        uid = f'sub_{uuid.uuid4().hex[:12]}'
        mapping[cleaned] = uid
        self.store.write_json(
            'registry_overlay/submitter_map.json',
            mapping,
            commit_message='Register opaque submitter_uid mapping',
        )
        return uid

    def resolve_similar_name(self, category: str, raw_name: str) -> str | None:
        """Resolve an alias via ``similar_names.json`` or fuzzy match."""
        if not raw_name:
            return None
        data: dict[str, dict[str, list[str]]] = self.store.read_json(
            'registry_overlay/similar_names.json',
            default={},
        ) or {}
        cat_map = {
            **BUILTIN_SIMILAR_NAMES.get(category, {}),
            **data.get(category, {}),
        }
        raw_lower = raw_name.strip().lower()

        for canonical, aliases in cat_map.items():
            if canonical.lower() == raw_lower:
                return canonical
            if any(a.lower() == raw_lower for a in aliases):
                return canonical

        candidates = list(cat_map.keys())
        close = get_close_matches(raw_name.strip(), candidates, n=1, cutoff=0.85)
        return close[0] if close else None

    def request_registry_update(
        self,
        *,
        entity_type: str,
        proposed_name: str,
        metadata: dict[str, Any] | None = None,
        requested_by: str = 'leagent_eee',
    ) -> str:
        """Queue a human-approval request in ``pending_approvals.jsonl`` (deduped)."""
        existing = self.store.read_jsonl('registry_overlay/pending_approvals.jsonl')
        norm = proposed_name.strip().lower()
        for row in existing:
            if (
                row.get('status') == 'pending'
                and row.get('entity_type') == entity_type
                and str(row.get('proposed_name') or '').strip().lower() == norm
            ):
                return str(row['approval_id'])

        approval_id = f'apr_{uuid.uuid4().hex[:10]}'
        entry = {
            'approval_id': approval_id,
            'status': 'pending',
            'entity_type': entity_type,
            'proposed_name': proposed_name,
            'metadata': metadata or {},
            'requested_by': requested_by,
            'created_at': datetime.now(timezone.utc).isoformat(),
        }
        self.store.append_jsonl(
            'registry_overlay/pending_approvals.jsonl',
            [entry],
            commit_message=f'Queue registry approval {approval_id} for {proposed_name}',
        )
        return approval_id

    def approve_organization(
        self,
        approval_id: str,
        org: OrganizationEntry,
    ) -> None:
        """Apply a human-approved organization entry into ``organizations.json`` & ``similar_names.json``."""
        orgs = self.store.read_json('registry_overlay/organizations.json', default={}) or {}
        orgs[org.canonical_name] = asdict(org)
        self.store.write_json(
            'registry_overlay/organizations.json',
            orgs,
            commit_message=f'Approve organization {org.canonical_name} ({approval_id})',
        )

        similar = self.store.read_json('registry_overlay/similar_names.json', default={}) or {}
        org_aliases = similar.setdefault('organizations', {})
        existing = set(org_aliases.get(org.canonical_name, []))
        existing.update(org.aliases)
        org_aliases[org.canonical_name] = sorted(existing)
        self.store.write_json(
            'registry_overlay/similar_names.json',
            similar,
            commit_message=f'Update similar_names for {org.canonical_name}',
        )


def validate_record_against_registry(
    record: dict[str, Any],
    *,
    overlay: RegistryOverlay,
    known_developers: set[str] | None = None,
    known_benchmarks: set[str] | None = None,
    queue_unknown: bool = True,
) -> SemanticValidationResult:
    """Validate an EEE v0.3.0 (or 0.4.0-compat) record semantically against registry."""
    warnings: list[str] = []
    errors: list[str] = []
    pending_ids: list[str] = []

    model_info = record.get('model_info') or {}
    developer = str(model_info.get('developer') or '').strip()
    resolved_dev: str | None = None

    if not developer:
        errors.append('model_info.developer is missing')
    else:
        resolved_dev = overlay.resolve_similar_name('organizations', developer)
        if resolved_dev is None and known_developers and developer in known_developers:
            resolved_dev = developer
        if resolved_dev is None:
            warnings.append(f'Unknown developer/organization: {developer!r}')
            if queue_unknown:
                pending_ids.append(
                    overlay.request_registry_update(
                        entity_type='organization',
                        proposed_name=developer,
                    )
                )

    for res in record.get('evaluation_results') or []:
        eval_name = str(res.get('evaluation_name') or '').strip()
        if not eval_name:
            errors.append('evaluation_results[].evaluation_name is missing')
            continue
        resolved_bench = overlay.resolve_similar_name('benchmarks', eval_name)
        if resolved_bench is None and known_benchmarks and eval_name in known_benchmarks:
            resolved_bench = eval_name
        if resolved_bench is None:
            warnings.append(f'Unknown benchmark/evaluation_name: {eval_name!r}')
            if queue_unknown:
                pending_ids.append(
                    overlay.request_registry_update(
                        entity_type='benchmark',
                        proposed_name=eval_name,
                    )
                )

    return SemanticValidationResult(
        valid=len(errors) == 0,
        warnings=warnings,
        errors=errors,
        resolved_developer=resolved_dev,
        pending_approval_ids=pending_ids,
    )
