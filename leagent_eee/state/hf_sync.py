"""Hugging Face Dataset sync for operational state and test datastore."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml

from leagent_eee.config import LeagentConfig, assert_repo_allowed

logger = logging.getLogger(__name__)

DEFAULT_WHERE_TO_SEARCH_YAML = """\
version: 1
domains:
  arxiv:
    enabled: true
    categories:
      - cs.CL
      - cs.LG
      - cs.AI
      - cs.CV
      - cs.RO
    max_results_per_run: 25
  huggingface_hub:
    enabled: true
    tags:
      - benchmark
      - evaluation
      - leaderboard
    max_results_per_run: 25
  github:
    enabled: true
    topics:
      - llm-evaluation
      - benchmark
      - multimodal-benchmark
    max_results_per_run: 20
  curated_labs:
    enabled: true
    allowlist:
      - openai.com
      - anthropic.com
      - deepmind.google
      - ai.meta.com
      - huggingface.co
      - arxiv.org
      - github.com
      - crfm.stanford.edu
      - allenai.org
      - eleuther.ai
blocklist_domains:
  - pinterest.com
  - quora.com
  - medium.com
  - reddit.com
blocklist_keywords:
  - crypto
  - gambling
  - coupon
  - horoscope
relevance_threshold: 0.70
"""

DEFAULT_SEED_FILES: dict[str, str] = {
    'queue/priority_intake.jsonl': '',
    'queue/discovered_backlog.jsonl': '',
    'search/where_to_search.yaml': DEFAULT_WHERE_TO_SEARCH_YAML,
    'search/searched_history.jsonl': '',
    'search/potential_sources.jsonl': '',
    'registry_overlay/similar_names.json': json.dumps(
        {
            'organizations': {},
            'harnesses': {'leagent_eee': ['leagent-eee']},
            'benchmarks': {},
            'metrics': {},
            'tasks': {},
        },
        indent=2,
    )
    + '\n',
    'registry_overlay/organizations.json': json.dumps({}, indent=2) + '\n',
    'registry_overlay/pending_approvals.jsonl': '',
    'registry_overlay/submitter_map.json': json.dumps({}, indent=2) + '\n',
    'audits/adapter_health.json': json.dumps(
        {'generated_at': None, 'adapters': []}, indent=2
    )
    + '\n',
    'audits/improvement_tickets.jsonl': '',
    'registry/source_registry.json': json.dumps(
        {
            'version': 1,
            'sources': [
                {
                    'source_id': 'epoch_ai_benchmarks',
                    'organization': 'Epoch AI',
                    'url': 'https://epoch.ai/data/notable-ai-models',
                    'source_kind': 'org_index',
                    'status': 'active',
                    'adapter_key': 'epoch_ai',
                    'last_checked': '',
                    'last_content_hash': '',
                    'known_eval_urls': [],
                    'notes': 'Epoch AI benchmark & model data',
                },
                {
                    'source_id': 'stanford_crfm_helm',
                    'organization': 'Stanford CRFM',
                    'url': 'https://crfm.stanford.edu/helm/',
                    'source_kind': 'org_index',
                    'status': 'paused',
                    'adapter_key': 'helm',
                    'last_checked': '',
                    'last_content_hash': '',
                    'known_eval_urls': [],
                    'notes': 'HELM leaderboards & scenarios (paused upstream)',
                },
                {
                    'source_id': 'allenai_evals',
                    'organization': 'AllenAI',
                    'url': 'https://huggingface.co/allenai',
                    'source_kind': 'org_index',
                    'status': 'discovery_only',
                    'adapter_key': None,
                    'last_checked': '',
                    'last_content_hash': '',
                    'known_eval_urls': [],
                    'notes': 'AllenAI open benchmarks (discovery source)',
                },
                {
                    'source_id': 'eleutherai_lm_eval',
                    'organization': 'EleutherAI',
                    'url': 'https://github.com/EleutherAI/lm-evaluation-harness',
                    'source_kind': 'org_index',
                    'status': 'discovery_only',
                    'adapter_key': None,
                    'last_checked': '',
                    'last_content_hash': '',
                    'known_eval_urls': [],
                    'notes': 'EleutherAI evaluation harness & tasks (discovery source)',
                },
                {
                    'source_id': 'livebench_leaderboard',
                    'organization': 'LiveBench',
                    'url': 'https://livebench.ai/',
                    'source_kind': 'leaderboard',
                    'status': 'active',
                    'adapter_key': 'livebench',
                    'last_checked': '',
                    'last_content_hash': '',
                    'known_eval_urls': [],
                    'notes': 'LiveBench monthly benchmark',
                },
                {
                    'source_id': 'vals_ai_benchmarks',
                    'organization': 'Vals AI',
                    'url': 'https://www.vals.ai/benchmarks',
                    'source_kind': 'org_index',
                    'status': 'active',
                    'adapter_key': 'vals_ai',
                    'last_checked': '',
                    'last_content_hash': '',
                    'known_eval_urls': [],
                    'notes': 'Vals AI industry benchmarks',
                },
            ],
        },
        indent=2,
    )
    + '\n',
    'adapters/manifest.json': json.dumps({'version': 1, 'adapters': {}}, indent=2) + '\n',
    'registry/benchmarks.json': json.dumps(
        {'version': 1, 'updated_at': '', 'benchmarks': {}},
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    + '\n',
    'registry/models.json': json.dumps(
        {'version': 1, 'updated_at': '', 'models': {}},
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    + '\n',
    'registry/harnesses.json': json.dumps(
        {
            'version': 1,
            'updated_at': '',
            'harnesses': {
                'leagent_eee': {
                    'name': 'leagent_eee',
                    'version': '0.1.0',
                    'kind': 'agent',
                    'aliases': ['leagent-eee'],
                    'eval_library': {
                        'name': 'leagent_eee',
                        'version': '0.1.0',
                    },
                }
            },
        },
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    + '\n',
    'scores/quarantine.jsonl': '',
    'discover/sources.json': json.dumps(
        {
            'version': 1,
            'updated_at': '',
            'settings': {
                'allowed_tasks': ['llm'],
                'on_disallowed_task': 'tag_and_ingest',
                'daily_limits': {
                    'paper': 10,
                    'leaderboard': 5,
                },
                'trusted_eval_hosts': [],
                'blocked_domains': [],
            },
            'sources': [
                {
                    'source_id': 'hf_daily_papers',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 50,
                    'config': {},
                },
                {
                    'source_id': 'hf_benchmarks',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 50,
                    'config': {'tags': ['benchmark', 'evaluation', 'leaderboard']},
                },
                {
                    'source_id': 'inspect_evals',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 50,
                    'config': {'repo': 'UKGovernmentBEIS/inspect_evals'},
                },
                {
                    'source_id': 'lm_evaluation_harness',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 50,
                    'config': {'repo': 'EleutherAI/lm-evaluation-harness'},
                },
                {
                    'source_id': 'epoch_ai',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 50,
                    'config': {'url': 'https://epoch.ai/data/benchmark_data.zip'},
                },
                {
                    'source_id': 'arxiv',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 50,
                    'config': {'categories': ['cs.CL', 'cs.LG', 'cs.AI']},
                },
                {
                    'source_id': 'rss_newsletters',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 50,
                    'config': {'feeds': []},
                },
                {
                    'source_id': 'curated_web_hubs',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 50,
                    'config': {'hubs': []},
                },
                {
                    'source_id': 'github_benchmarks',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 30,
                    'config': {'min_stars': 50},
                },
                {
                    'source_id': 'openreview_benchmarks',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 50,
                    'config': {'limit': 30},
                },
                {
                    'source_id': 'eval_frameworks',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 50,
                    'config': {'max_per_repo': 40, 'repos': []},
                },
                {
                    'source_id': 'awesome_eval_lists',
                    'enabled': True,
                    'tier': 1,
                    'timeout_seconds': 30,
                    'max_items': 40,
                    'config': {'max_per_list': 25, 'lists': []},
                },
            ],
        },
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    + '\n',
    'discover/discovered.json': json.dumps(
        {
            'version': 1,
            'updated_at': '',
            'seen': {},
            'catalog': [],
            'watch': [],
            'papers': [],
        },
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    + '\n',
    'discover/reviewed.json': json.dumps(
        {'version': 1, 'updated_at': '', 'items': {}},
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    + '\n',
    'runs/space_daily_lock.json': json.dumps({'last_run_date': '', 'runs_today': 0}, indent=2) + '\n',
    'runs/README.md': '# Daily Run Logs\n\nEach `YYYY-MM-DD/` directory stores run summaries and metrics.\n',
    'artifacts/README.md': '# Artifacts & Saved Scripts\n\nStores extracted artifacts and reusable acquisition scripts.\n',
}


def _safe_rel_path(rel_path: str) -> Path:
    """Validate and normalize a relative POSIX path inside a dataset repo."""
    cleaned = rel_path.strip().lstrip('/')
    if not cleaned or '..' in Path(cleaned).parts:
        raise ValueError(f'Unsafe relative path: {rel_path!r}')
    return Path(cleaned)


@dataclass
class StateStore:
    """Manages operational state in ``deeplumiere/leagent_eee`` (and local cache)."""

    config: LeagentConfig
    api: Any | None = None
    require_auth: bool = False

    def __post_init__(self) -> None:
        self.repo_id = assert_repo_allowed(self.config.state_repo_id)
        self.local_root = (
            self.config.local_cache_dir / self.repo_id.replace('/', '__')
        )
        self.local_root.mkdir(parents=True, exist_ok=True)
        self._batch_depth: int = 0
        self._batch_dirty: dict[str, Path] = {}
        self._batch_messages: list[str] = []

    @contextmanager
    def batch(self, commit_message: str | None = None) -> Iterator[None]:
        """Defer HF Hub commits until the outermost batch exits, then commit atomically."""
        self._batch_depth += 1
        if commit_message:
            self._batch_messages.append(commit_message)
        try:
            yield
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0:
                dirty = dict(self._batch_dirty)
                msgs = list(self._batch_messages)
                self._batch_dirty.clear()
                self._batch_messages.clear()
                if dirty:
                    api = self._get_api()
                    if api is not None:
                        from huggingface_hub import CommitOperationAdd

                        ops = [
                            CommitOperationAdd(
                                path_in_repo=rel_p,
                                path_or_fileobj=str(local_file),
                            )
                            for rel_p, local_file in sorted(dirty.items())
                            if local_file.is_file()
                        ]
                        if ops:
                            final_msg = msgs[0] if msgs else f'Batch update {len(ops)} state file(s)'
                            api.create_commit(
                                operations=ops,
                                repo_id=self.repo_id,
                                repo_type='dataset',
                                commit_message=final_msg,
                            )

    def _get_api(self) -> Any | None:
        if self.api is not None:
            return self.api
        if self.config.dry_run:
            return None
        from huggingface_hub import HfApi, get_token

        token = self.config.hf_token or get_token()
        if not token:
            if not self.require_auth:
                return None
            raise RuntimeError(
                'HF_TOKEN is not set and no cached Hugging Face token was found. '
                'Run `hf auth login` or set $env:HF_TOKEN.'
            )
        self.api = HfApi(token=token)
        return self.api

    def _local_path(self, rel_path: str) -> Path:
        safe = _safe_rel_path(rel_path)
        target = self.local_root / safe
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def init_repo_layout(self, *, dry_run: bool | None = None) -> list[str]:
        """Ensure all canonical directories/seed files exist locally and on HF."""
        assert_repo_allowed(self.repo_id)
        is_dry_run = self.config.dry_run if dry_run is None else dry_run
        created: list[str] = []

        api = None if is_dry_run else self._get_api()
        if api is not None:
            api.create_repo(
                repo_id=self.repo_id,
                repo_type='dataset',
                exist_ok=True,
            )
            existing = set(api.list_repo_files(repo_id=self.repo_id, repo_type='dataset'))
            to_upload: list[str] = []
            for rel_path, default_content in DEFAULT_SEED_FILES.items():
                local_file = self._local_path(rel_path)
                if rel_path in existing:
                    try:
                        api.hf_hub_download(
                            repo_id=self.repo_id,
                            repo_type='dataset',
                            filename=rel_path,
                            local_dir=str(self.local_root),
                            force_download=True,
                        )
                    except Exception as exc:
                        logger.warning('Failed to refresh %s from %s: %s', rel_path, self.repo_id, exc)
                        if not local_file.exists():
                            local_file.write_text(default_content, encoding='utf-8')
                            created.append(rel_path)
                else:
                    if not local_file.exists():
                        local_file.write_text(default_content, encoding='utf-8')
                        created.append(rel_path)
                    to_upload.append(rel_path)

            if to_upload:
                from huggingface_hub import CommitOperationAdd

                ops = [
                    CommitOperationAdd(
                        path_in_repo=p,
                        path_or_fileobj=str(self._local_path(p)),
                    )
                    for p in to_upload
                ]
                api.create_commit(
                    repo_id=self.repo_id,
                    repo_type='dataset',
                    operations=ops,
                    commit_message='Initialize leagent_eee operational state layout',
                )
            return created

        for rel_path, default_content in DEFAULT_SEED_FILES.items():
            local_file = self._local_path(rel_path)
            if not local_file.exists():
                local_file.write_text(default_content, encoding='utf-8')
                created.append(rel_path)

        return created

    def read_text(self, rel_path: str, *, default: str | None = None) -> str:
        """Read a text file from local cache, falling back to HF Hub if available."""
        local_file = self._local_path(rel_path)
        if local_file.exists():
            return local_file.read_text(encoding='utf-8')

        if self._batch_depth > 0:
            self._batch_dirty[rel_path] = local_file
            return local_file

        api = self._get_api()
        if api is not None:
            try:
                downloaded = api.hf_hub_download(
                    repo_id=self.repo_id,
                    repo_type='dataset',
                    filename=rel_path,
                    local_dir=str(self.local_root),
                )
                return Path(downloaded).read_text(encoding='utf-8')
            except Exception:
                pass

        if default is not None:
            return default
        if rel_path in DEFAULT_SEED_FILES:
            return DEFAULT_SEED_FILES[rel_path]
        raise FileNotFoundError(f'{rel_path} not found in {self.repo_id}')

    def write_text(
        self,
        rel_path: str,
        content: str,
        *,
        commit_message: str | None = None,
    ) -> Path:
        """Write text to local cache atomically and push to HF Hub if enabled."""
        assert_repo_allowed(self.repo_id)
        local_file = self._local_path(rel_path)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(local_file.parent),
            prefix=f'.{local_file.name}.',
            suffix='.tmp',
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(content)
            os.replace(tmp_path, local_file)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        if self._batch_depth > 0:
            self._batch_dirty[rel_path] = local_file
            return local_file

        api = self._get_api()
        if api is not None:
            api.upload_file(
                path_or_fileobj=str(local_file),
                path_in_repo=rel_path,
                repo_id=self.repo_id,
                repo_type='dataset',
                commit_message=commit_message or f'Update {rel_path}',
            )
        return local_file

    def read_json(self, rel_path: str, *, default: Any = None) -> Any:
        raw = self.read_text(
            rel_path,
            default=json.dumps(default) if default is not None else None,
        )
        if not raw.strip():
            return default
        return json.loads(raw)

    def write_json(
        self,
        rel_path: str,
        data: Any,
        *,
        commit_message: str | None = None,
    ) -> Path:
        content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        return self.write_text(
            rel_path,
            content,
            commit_message=commit_message or f'Update {rel_path}',
        )

    def read_jsonl(
        self,
        rel_path: str,
        *,
        skip_invalid: bool = False,
    ) -> list[dict[str, Any]]:
        raw = self.read_text(rel_path, default='')
        records: list[dict[str, Any]] = []
        for line_num, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                if skip_invalid:
                    logger.warning(
                        'Skipping invalid JSONL line %d in %s: %s',
                        line_num,
                        rel_path,
                        exc,
                    )
                    continue
                raise
            if not isinstance(parsed, dict):
                if skip_invalid:
                    logger.warning(
                        'Skipping non-object JSONL line %d in %s',
                        line_num,
                        rel_path,
                    )
                    continue
                raise ValueError(
                    f'JSONL line {line_num} in {rel_path} must be a JSON object'
                )
            records.append(parsed)
        return records

    def write_jsonl(
        self,
        rel_path: str,
        records: list[dict[str, Any]],
        *,
        commit_message: str | None = None,
    ) -> Path:
        lines = [
            json.dumps(rec, ensure_ascii=False, allow_nan=False)
            for rec in records
        ]
        content = ('\n'.join(lines) + '\n') if lines else ''
        return self.write_text(
            rel_path,
            content,
            commit_message=commit_message or f'Update {rel_path}',
        )

    def append_jsonl(
        self,
        rel_path: str,
        records: list[dict[str, Any]],
        *,
        commit_message: str | None = None,
    ) -> Path:
        if not records:
            return self._local_path(rel_path)
        existing = self.read_text(rel_path, default='')
        lines = [line for line in existing.splitlines() if line.strip()]
        for rec in records:
            lines.append(json.dumps(rec, ensure_ascii=False, allow_nan=False))
        content = '\n'.join(lines) + '\n'
        return self.write_text(
            rel_path,
            content,
            commit_message=commit_message
            or f'Append {len(records)} record(s) to {rel_path}',
        )

    def read_yaml(self, rel_path: str, *, default: Any = None) -> Any:
        raw = self.read_text(
            rel_path,
            default=yaml.safe_dump(default) if default is not None else None,
        )
        if not raw.strip():
            return default
        return yaml.safe_load(raw)

    def write_yaml(
        self,
        rel_path: str,
        data: Any,
        *,
        commit_message: str | None = None,
    ) -> Path:
        content = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        return self.write_text(
            rel_path,
            content,
            commit_message=commit_message or f'Update {rel_path}',
        )


@dataclass
class DatastoreSync:
    """Guarded writer for validated EEE records in ``deeplumiere/EEE_datastore``."""

    config: LeagentConfig
    api: Any | None = None

    def __post_init__(self) -> None:
        self.repo_id = assert_repo_allowed(self.config.datastore_repo_id)
        self.local_root = (
            self.config.local_cache_dir / self.repo_id.replace('/', '__')
        )
        self.local_root.mkdir(parents=True, exist_ok=True)

    def _get_api(self) -> Any | None:
        if self.api is not None:
            return self.api
        if self.config.dry_run:
            return None
        from huggingface_hub import HfApi, get_token

        token = self.config.hf_token or get_token()
        if not token:
            raise RuntimeError(
                'HF_TOKEN is not set and no cached Hugging Face token was found. '
                'Run `hf auth login` or set $env:HF_TOKEN.'
            )
        self.api = HfApi(token=token)
        return self.api

    def stage_record(self, rel_path: str, record: dict[str, Any]) -> Path:
        """Stage a validated EEE record locally under ``data/...``.

        Enforces per-component UTF-8 byte length <= 255 (POSIX ``NAME_MAX``) so
        corrupted benchmark/model names fail loudly with ``ValueError`` instead of
        crashing later with ``OSError: [Errno 36] File name too long``.
        """
        assert_repo_allowed(self.repo_id)
        safe = _safe_rel_path(rel_path)
        for part in safe.parts:
            byte_len = len(part.encode('utf-8'))
            if byte_len > 255:
                raise ValueError(
                    f'Path component exceeds 255 bytes ({byte_len}): {part[:64]!r}...'
                )
        target = self.local_root / safe
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
            encoding='utf-8',
        )
        return target

    def publish_records(
        self,
        files: list[tuple[str, Path]],
        *,
        commit_message: str,
    ) -> int:
        """Commit staged records to ``deeplumiere/EEE_datastore`` (never prod)."""
        assert_repo_allowed(self.repo_id)
        if not files:
            return 0
        api = self._get_api()
        if api is None:
            return len(files)

        from huggingface_hub import CommitOperationAdd

        api.create_repo(
            repo_id=self.repo_id,
            repo_type='dataset',
            exist_ok=True,
        )
        ops = [
            CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=str(local_path))
            for rel_path, local_path in files
        ]
        api.create_commit(
            repo_id=self.repo_id,
            repo_type='dataset',
            operations=ops,
            commit_message=commit_message,
        )
        return len(files)
