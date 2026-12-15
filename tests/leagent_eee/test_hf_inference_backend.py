"""Tests for Hugging Face InferenceClient backend and env-driven backend switching."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import yaml

from leagent_eee.config import (
    DEFAULT_HF_INFERENCE_MODEL,
    DEFAULT_MODEL_BACKEND,
    LeagentConfig,
)
from leagent_eee.models import HFInferenceBackend, get_backend


def test_config_defaults_and_env_switching(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv('LEAGENT_MODEL_BACKEND', raising=False)
    monkeypatch.delenv('LEAGENT_HF_MODEL', raising=False)
    monkeypatch.delenv('LEAGENT_HF_INFERENCE_MODEL', raising=False)
    monkeypatch.setenv('LEAGENT_CACHE_DIR', str(tmp_path))

    cfg_default = LeagentConfig.from_env(dry_run=True)
    assert cfg_default.model_backend == DEFAULT_MODEL_BACKEND == 'gemini'
    assert (
        cfg_default.hf_inference_model
        == DEFAULT_HF_INFERENCE_MODEL
        == 'thinkingmachines/Inkling-2-Small'
    )

    monkeypatch.setenv('LEAGENT_MODEL_BACKEND', 'hf_inference')
    monkeypatch.setenv('LEAGENT_HF_MODEL', 'thinkingmachines/Inkling-2-Small')
    cfg_hf = LeagentConfig.from_env(dry_run=True)
    assert cfg_hf.model_backend == 'hf_inference'
    assert cfg_hf.hf_inference_model == 'thinkingmachines/Inkling-2-Small'


def test_hf_inference_backend_with_mock_client(tmp_path: Path) -> None:
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"evaluation_id": "mmmu/gpt4/2026"}'
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    cfg = LeagentConfig(
        local_cache_dir=tmp_path,
        model_backend='hf_inference',
        dry_run=True,
    )
    backend = get_backend(None, cfg, client=mock_client)
    assert isinstance(backend, HFInferenceBackend)
    assert backend.model_id == 'thinkingmachines/Inkling-2-Small'

    resp = backend.extract_to_schema(
        'Model GPT-4 scored 75.0 on MMMU.',
        source_url='https://arxiv.org/abs/1',
    )
    assert resp.backend == 'hf_inference'
    assert resp.model_id == 'thinkingmachines/Inkling-2-Small'
    assert resp.parsed == {'evaluation_id': 'mmmu/gpt4/2026'}
    assert resp.usage == {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs['model'] == 'thinkingmachines/Inkling-2-Small'
    assert call_kwargs['messages'][0]['role'] == 'system'
    assert call_kwargs['messages'][1]['role'] == 'user'


def test_hf_inference_backend_aliases(tmp_path: Path) -> None:
    mock_client = MagicMock()
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    for alias in ('hf_inference', 'hf', 'huggingface', 'inference_client', 'inkling-2-small'):
        backend = get_backend(alias, cfg, client=mock_client)
        assert isinstance(backend, HFInferenceBackend)


def test_hf_inference_backend_extract_from_image_media(tmp_path: Path) -> None:
    img = tmp_path / 'table.png'
    img.write_bytes(b'\x89PNG\r\n\x1a\nfake')
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message={'content': json.dumps({'ok': True})})]
    )
    cfg = LeagentConfig(local_cache_dir=tmp_path, dry_run=True)
    backend = HFInferenceBackend(cfg, client=mock_client)
    resp = backend.extract_from_media(img, prompt='Extract table')
    assert resp.parsed == {'ok': True}
    sent_messages = mock_client.chat.completions.create.call_args.kwargs['messages']
    assert sent_messages[0]['content'][1]['type'] == 'image_url'
    assert sent_messages[0]['content'][1]['image_url']['url'].startswith('data:image/png;base64,')


def test_workflows_expose_hf_backend_env_vars() -> None:
    root = Path(__file__).resolve().parents[2]
    for wf_name in ('onboard_source.yml', 'onboard_discovered.yml', 'leagent_daily.yml'):
        parsed = yaml.safe_load((root / '.github' / 'workflows' / wf_name).read_text(encoding='utf-8'))
        py_envs = [
            step.get('env', {})
            for job in parsed.get('jobs', {}).values()
            for step in job.get('steps', [])
            if 'python -m leagent_eee' in (step.get('run') or '')
        ]
        assert len(py_envs) == 1
        assert py_envs[0].get('LEAGENT_MODEL_BACKEND') == '${{ vars.LEAGENT_MODEL_BACKEND }}'
        assert py_envs[0].get('LEAGENT_HF_MODEL') == '${{ vars.LEAGENT_HF_MODEL }}'
