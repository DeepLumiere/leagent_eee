"""Tests for the 4-workflow GitHub Actions architecture and security guardrails."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = ROOT / '.github' / 'workflows'

FOUR_WORKFLOWS = (
    'discover.yml',
    'check_updates.yml',
    'onboard_source.yml',
    'sync_sources.yml',
)
NO_AI_WORKFLOWS = (
    'discover.yml',
    'check_updates.yml',
    'sync_sources.yml',
)
ALL_LEAGENT_WORKFLOWS = (*FOUR_WORKFLOWS, 'leagent_daily.yml')

PACKAGE_MANAGER_RE = re.compile(
    r'(^|[;&|()\s])(uv|pip|pipx|npm|npx|pnpm|yarn)([;&|()\s]|$)'
)
FORBIDDEN_AI_KEYS = ('GEMINI_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY')
FORBIDDEN_REPOS = ('evaleval/eee_datastore', 'evaleval/eee_raw')


def _load_workflow(filename: str) -> tuple[str, dict]:
    path = WORKFLOW_DIR / filename
    assert path.is_file(), f'Missing workflow file: {path}'
    raw = path.read_text(encoding='utf-8')
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return raw, parsed


def _workflow_triggers(parsed: dict) -> dict:
    # PyYAML (YAML 1.1) parses an unquoted `on:` key as boolean True.
    triggers = parsed.get('on')
    if triggers is None:
        triggers = parsed.get(True)
    assert isinstance(triggers, dict), 'Workflow must define an `on:` mapping'
    return triggers


def _python_run_steps(parsed: dict) -> list[tuple[str, dict]]:
    matches: list[tuple[str, dict]] = []
    for job_name, job in parsed.get('jobs', {}).items():
        for step in job.get('steps', []):
            run_cmd = step.get('run', '') or ''
            if 'python -m leagent_eee' in run_cmd:
                matches.append((job_name, step))
    return matches


@pytest.mark.parametrize('filename', ALL_LEAGENT_WORKFLOWS)
def test_workflow_guardrails_and_secret_scoping(filename: str) -> None:
    """All leagent workflows target non-prod repos and scope secrets to Python steps only."""
    raw, parsed = _load_workflow(filename)
    lowered = raw.lower()

    for forbidden in FORBIDDEN_REPOS:
        assert forbidden not in lowered, f'{filename} references forbidden repo {forbidden}'

    assert 'every_eval_ever/adapters/generated' not in raw, (
        f'{filename} must not target every_eval_ever/adapters/generated'
    )

    jobs = parsed.get('jobs', {})
    assert jobs, f'{filename} must define at least one job'

    for job_name, job in jobs.items():
        job_env = json.dumps(job.get('env', {}), sort_keys=True)
        assert 'secrets.' not in job_env, (
            f'{filename}:{job_name} must not place secrets in job-level env'
        )
        for step in job.get('steps', []):
            step_env = json.dumps(step.get('env', {}), sort_keys=True)
            run_cmd = step.get('run', '') or ''
            if 'secrets.' in step_env and run_cmd:
                non_comment = '\n'.join(
                    line for line in run_cmd.splitlines() if not line.lstrip().startswith('#')
                )
                assert not PACKAGE_MANAGER_RE.search(non_comment), (
                    f'{filename}:{job_name}:{step.get("name")} mixes secrets with package manager'
                )

    py_steps = _python_run_steps(parsed)
    assert len(py_steps) == 1, f'{filename} must have exactly one `python -m leagent_eee` step'
    _, py_step = py_steps[0]
    py_env = py_step.get('env', {})
    assert py_env.get('HF_TOKEN') == '${{ secrets.HF_TOKEN }}'
    assert py_env.get('LEAGENT_STATE_REPO') == 'deeplumiere/leagent_eee'
    assert py_env.get('EEE_DATASTORE_REPO_ID') == 'deeplumiere/EEE_datastore'

    # Ensure no other step receives HF_TOKEN or any secrets.
    for _, job in jobs.items():
        for step in job.get('steps', []):
            if step is py_step:
                continue
            step_env_json = json.dumps(step.get('env', {}), sort_keys=True)
            assert 'secrets.' not in step_env_json, (
                f'{filename} non-Python step {step.get("name")} must not receive secrets'
            )


@pytest.mark.parametrize('filename', NO_AI_WORKFLOWS)
def test_no_ai_workflows_have_zero_ai_api_keys(filename: str) -> None:
    """Workflows 1, 2, and 4 must not reference any LLM API keys."""
    raw, _ = _load_workflow(filename)
    for key in FORBIDDEN_AI_KEYS:
        assert key not in raw, f'{filename} (No AI) must not reference {key}'


def test_discover_workflow_contract() -> None:
    """Workflow 1: schedule + workflow_dispatch(sources, dry_run) -> discover."""
    _, parsed = _load_workflow('discover.yml')
    triggers = _workflow_triggers(parsed)

    assert 'schedule' in triggers
    assert any('cron' in entry for entry in triggers['schedule'])
    inputs = triggers['workflow_dispatch']['inputs']
    assert set(inputs) >= {'sources', 'dry_run'}
    assert inputs['dry_run']['type'] == 'boolean'
    assert inputs['dry_run']['default'] is False

    _, py_step = _python_run_steps(parsed)[0]
    assert 'discover' in py_step['run']
    assert '--sources' in py_step['run']
    assert '--dry-run' in py_step['run']


def test_check_updates_workflow_contract() -> None:
    """Workflow 2: schedule + workflow_dispatch(rematch, emit_source_version, dry_run) -> check-updates."""
    _, parsed = _load_workflow('check_updates.yml')
    triggers = _workflow_triggers(parsed)

    assert 'schedule' in triggers
    assert any('cron' in entry for entry in triggers['schedule'])
    inputs = triggers['workflow_dispatch']['inputs']
    assert set(inputs) >= {'rematch', 'emit_source_version', 'dry_run'}
    assert inputs['rematch']['type'] == 'boolean'
    assert inputs['emit_source_version']['type'] == 'boolean'
    assert inputs['dry_run']['type'] == 'boolean'
    assert inputs['dry_run']['default'] is False

    _, py_step = _python_run_steps(parsed)[0]
    assert 'check-updates' in py_step['run']
    assert '--rematch' in py_step['run']
    assert '--emit-source-version' in py_step['run']
    assert '--dry-run' in py_step['run']


def test_onboard_source_workflow_contract_and_pr_gate() -> None:
    """Workflow 3: manual AI onboarding with boolean dry_run and PR gate for leaderboards."""
    raw, parsed = _load_workflow('onboard_source.yml')
    triggers = _workflow_triggers(parsed)

    assert 'schedule' not in triggers
    assert 'workflow_dispatch' in triggers
    inputs = triggers['workflow_dispatch']['inputs']

    assert inputs['kind']['type'] == 'choice'
    assert inputs['kind']['options'] == ['paper', 'leaderboard', 'organization']
    assert inputs['source']['required'] is True
    assert inputs['source']['type'] == 'string'
    assert 'source_name' in inputs
    assert inputs['organization']['default'] == 'unspecified'
    assert inputs['dry_run']['type'] == 'boolean'
    assert inputs['dry_run']['default'] is False

    perms = parsed.get('permissions', {})
    assert perms.get('contents') == 'write'
    assert perms.get('pull-requests') == 'write'

    _, py_step = _python_run_steps(parsed)[0]
    py_env = py_step['env']
    assert py_env.get('HF_TOKEN') == '${{ secrets.HF_TOKEN }}'
    assert py_env.get('GEMINI_API_KEY') == '${{ secrets.GEMINI_API_KEY }}'
    assert py_env.get('LEAGENT_GEMINI_MODEL') == '${{ vars.LEAGENT_GEMINI_MODEL }}'
    assert 'onboard' in py_step['run']
    assert '--adapter-dir leagent_eee/adapters' in py_step['run']

    # Verify PR creation step gated on leaderboard & !dry_run targeting leagent_eee/adapters/.
    steps = parsed['jobs']['onboard']['steps']
    pr_steps = [
        step
        for step in steps
        if 'create-pull-request' in (step.get('uses') or '')
        or 'gh pr create' in (step.get('run') or '')
    ]
    assert len(pr_steps) == 1, 'onboard_source.yml must define a PR creation step'
    pr_step = pr_steps[0]
    cond = pr_step.get('if', '')
    assert 'leaderboard' in cond
    assert 'dry_run != true' in cond
    assert 'onboard/' in raw
    assert '*_adapter.py' in raw
    assert '*_benchmark.json' in raw
    assert 'leagent_eee/adapters/' in raw


def test_sync_sources_workflow_contract() -> None:
    """Workflow 4: schedule + workflow_dispatch(source, adapter, force, dry_run) -> sync."""
    _, parsed = _load_workflow('sync_sources.yml')
    triggers = _workflow_triggers(parsed)

    assert 'schedule' in triggers
    assert any('cron' in entry for entry in triggers['schedule'])
    inputs = triggers['workflow_dispatch']['inputs']
    assert set(inputs) >= {'source', 'adapter', 'force', 'dry_run'}
    assert inputs['force']['type'] == 'boolean'
    assert inputs['dry_run']['type'] == 'boolean'
    assert inputs['dry_run']['default'] is False

    _, py_step = _python_run_steps(parsed)[0]
    assert 'sync' in py_step['run']
    assert '--source' in py_step['run']
    assert '--adapter' in py_step['run']
    assert '--force' in py_step['run']
    assert '--dry-run' in py_step['run']


def test_leagent_daily_retired_from_schedule_and_every_eval_ever() -> None:
    """Legacy leagent_daily.yml must have no cron schedule and no every_eval_ever writes."""
    raw, parsed = _load_workflow('leagent_daily.yml')
    triggers = _workflow_triggers(parsed)

    assert 'schedule' not in triggers
    assert 'workflow_dispatch' in triggers
    assert 'every_eval_ever/adapters/generated' not in raw
    assert '--adapter-dir leagent_eee/adapters' in raw
