"""Environment-driven configuration and hard production-repo guardrails."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_STATE_REPO = 'deeplumiere/leagent_eee'
DEFAULT_DATASTORE_REPO = 'deeplumiere/EEE_datastore'
DEFAULT_INKLING_SPACE = 'thinkingmachines/Inkling-2-Mini'
DEFAULT_GEMINI_MODEL = 'gemini-2.5-flash'
DEFAULT_HF_INFERENCE_MODEL = 'thinkingmachines/Inkling-2-Small'
DEFAULT_HF_BILL_TO = 'evaleval'
DEFAULT_MODEL_BACKEND = 'gemini'
DEFAULT_ZEROGPU_BUDGET_SECONDS = 1200  # 20 minutes / day

# Upstream production repositories that leagent_eee must NEVER write to.
FORBIDDEN_REPOS: frozenset[str] = frozenset(
    {
        'evaleval/eee_datastore',
        'evaleval/eee_raw',
    }
)

_HF_URL_PREFIX_RE = re.compile(
    r'^https?://(?:www\.)?huggingface\.co/(?:datasets/|spaces/)?',
    re.IGNORECASE,
)


class ProductionRepoBlockedError(RuntimeError):
    """Raised when an operation attempts to target a forbidden upstream repo."""


def _strip_repo_id(repo_id: str) -> str:
    cleaned = repo_id.strip()
    cleaned = _HF_URL_PREFIX_RE.sub('', cleaned)
    cleaned = cleaned.split('?', 1)[0].split('#', 1)[0]
    return cleaned.strip('/')


def normalize_repo_id(repo_id: str) -> str:
    """Normalize a Hugging Face repo ID or URL to lowercase ``owner/name``."""
    return _strip_repo_id(repo_id).lower()


def assert_repo_allowed(repo_id: str) -> str:
    """Assert that ``repo_id`` is not a forbidden upstream repository.

    Returns the stripped ``owner/name`` (preserving original case) if allowed,
    or raises :class:`ProductionRepoBlockedError`.
    """
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError('repo_id must be a non-empty string')

    stripped = _strip_repo_id(repo_id)
    normalized = stripped.lower()
    if normalized in FORBIDDEN_REPOS:
        raise ProductionRepoBlockedError(
            f'Refusing to target forbidden upstream repository {repo_id!r}. '
            f'Use {DEFAULT_STATE_REPO!r} for operational state or '
            f'{DEFAULT_DATASTORE_REPO!r} for test datastore records.'
        )
    if '/' not in stripped or len(stripped.split('/')) != 2:
        raise ValueError(
            f'Invalid Hugging Face repo_id {repo_id!r}; expected "owner/name".'
        )
    return stripped


@dataclass(frozen=True)
class LeagentConfig:
    """Runtime configuration for leagent_eee."""

    hf_token: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    model_backend: str = DEFAULT_MODEL_BACKEND
    hf_inference_model: str = DEFAULT_HF_INFERENCE_MODEL
    hf_bill_to: str = DEFAULT_HF_BILL_TO
    state_repo_id: str = DEFAULT_STATE_REPO
    datastore_repo_id: str = DEFAULT_DATASTORE_REPO
    inkling_space_id: str = DEFAULT_INKLING_SPACE
    local_cache_dir: Path = field(default_factory=lambda: Path('.leagent_cache'))
    zerogpu_daily_budget_seconds: int = DEFAULT_ZEROGPU_BUDGET_SECONDS
    dry_run: bool = False

    def __post_init__(self) -> None:
        normalized_state = assert_repo_allowed(self.state_repo_id)
        normalized_datastore = assert_repo_allowed(self.datastore_repo_id)
        object.__setattr__(self, 'state_repo_id', normalized_state)
        object.__setattr__(self, 'datastore_repo_id', normalized_datastore)
        object.__setattr__(self, 'local_cache_dir', Path(self.local_cache_dir))
        if self.zerogpu_daily_budget_seconds < 0:
            raise ValueError('zerogpu_daily_budget_seconds must be >= 0')

    @classmethod
    def from_env(cls, *, dry_run: bool = False) -> LeagentConfig:
        """Build configuration from environment variables with safe defaults."""
        budget_raw = os.environ.get(
            'LEAGENT_ZEROGPU_BUDGET_SECONDS',
            str(DEFAULT_ZEROGPU_BUDGET_SECONDS),
        )
        return cls(
            hf_token=os.environ.get('HF_TOKEN') or None,
            gemini_api_key=os.environ.get('GEMINI_API_KEY') or None,
            gemini_model=(
                os.environ.get('LEAGENT_GEMINI_MODEL') or DEFAULT_GEMINI_MODEL
            ),
            model_backend=(
                os.environ.get('LEAGENT_MODEL_BACKEND') or DEFAULT_MODEL_BACKEND
            ),
            hf_inference_model=(
                os.environ.get('LEAGENT_HF_MODEL')
                or os.environ.get('LEAGENT_HF_INFERENCE_MODEL')
                or DEFAULT_HF_INFERENCE_MODEL
            ),
            hf_bill_to=(
                os.environ.get('LEAGENT_HF_BILL_TO')
                or os.environ.get('HF_BILL_TO')
                or DEFAULT_HF_BILL_TO
            ),
            state_repo_id=(
                os.environ.get('LEAGENT_STATE_REPO') or DEFAULT_STATE_REPO
            ),
            datastore_repo_id=(
                os.environ.get('EEE_DATASTORE_REPO_ID') or DEFAULT_DATASTORE_REPO
            ),
            inkling_space_id=(
                os.environ.get('INKLING_SPACE_ID') or DEFAULT_INKLING_SPACE
            ),
            local_cache_dir=Path(
                os.environ.get('LEAGENT_CACHE_DIR') or '.leagent_cache'
            ),
            zerogpu_daily_budget_seconds=int(budget_raw),
            dry_run=dry_run,
        )
