"""Hugging Face Dataset sync for operational state and test datastore."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from leagent_eee.config import LeagentConfig, assert_repo_allowed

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
                    'status': 'active',
                    'adapter_key': 'helm',
                    'last_checked': '',
                    'last_content_hash': '',
                    'known_eval_urls': [],
                    'notes': 'HELM leaderboards & scenarios',
                },
                {
                    'source_id': 'allenai_evals',
                    'organization': 'AllenAI',
                    'url': 'https://allenai.org/benchmarks',
                    'source_kind': 'org_index',
                    'status': 'active',
                    'adapter_key': None,
                    'last_checked': '',
                    'last_content_hash': '',
                    'known_eval_urls': [],
                    'notes': 'AllenAI open benchmarks',
                },
                {
                    'source_id': 'eleutherai_lm_eval',
                    'organization': 'EleutherAI',
                    'url': 'https://github.com/EleutherAI/lm-evaluation-harness',
                    'source_kind': 'org_index',
                    'status': 'active',
                    'adapter_key': None,
                    'last_checked': '',
                    'last_content_hash': '',
                    'known_eval_urls': [],
                    'notes': 'EleutherAI evaluation harness & tasks',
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

    def __post_init__(self) -> None:
        self.repo_id = assert_repo_allowed(self.config.state_repo_id)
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

        for rel_path, default_content in DEFAULT_SEED_FILES.items():
            local_file = self._local_path(rel_path)
            if not local_file.exists():
                local_file.write_text(default_content, encoding='utf-8')
                created.append(rel_path)

        api = None if is_dry_run else self._get_api()
        if api is not None:
            api.create_repo(
                repo_id=self.repo_id,
                repo_type='dataset',
                exist_ok=True,
            )
            existing = set(api.list_repo_files(repo_id=self.repo_id, repo_type='dataset'))
            to_upload = [p for p in DEFAULT_SEED_FILES if p not in existing]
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

    def read_text(self, rel_path: str, *, default: str | None = None) -> str:
        """Read a text file from local cache, falling back to HF Hub if available."""
        local_file = self._local_path(rel_path)
        if local_file.exists():
            return local_file.read_text(encoding='utf-8')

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
        """Write text to local cache and push to HF Hub if enabled."""
        assert_repo_allowed(self.repo_id)
        local_file = self._local_path(rel_path)
        local_file.write_text(content, encoding='utf-8')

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
        content = json.dumps(data, indent=2, ensure_ascii=False) + '\n'
        return self.write_text(
            rel_path,
            content,
            commit_message=commit_message or f'Update {rel_path}',
        )

    def read_jsonl(self, rel_path: str) -> list[dict[str, Any]]:
        raw = self.read_text(rel_path, default='')
        records: list[dict[str, Any]] = []
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
        return records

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
            lines.append(json.dumps(rec, ensure_ascii=False))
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
        """Stage a validated EEE record locally under ``data/...``."""
        assert_repo_allowed(self.repo_id)
        safe = _safe_rel_path(rel_path)
        target = self.local_root / safe
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + '\n',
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
