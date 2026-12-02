# `leagent_eee` — Staged Implementation Roadmap & Change Log

> **Last updated:** 2026-12-02  
> **Current Status:** Stages 1, 2 (with weekly distributed `search/potential_sources.jsonl` watchlist), 3.1 (opt-in `v0.4.0-alpha`), 3.2, 3.3, 3.4 (incl. `hal`), 4.1, and 5.1 implemented & unit-tested against **`v0.3.0`** schema first, with **`v0.4.0-alpha`** opt-in support.  
> **Next Up:** Live HF deployment (`HF_TOKEN` / `GEMINI_API_KEY` / Inkling-2-Mini Space, `4.2`), multimodal benchmarks (`5.2`), and `v0.4.0` multimodal schema extension (`3.1`).

---

## Target Repositories & Guardrails

| Repository | Role | Write Policy |
|---|---|---|
| `DeepLumiere/leagent_eee` (GitHub) | Source code, adapters, scrapers, tests, daily workflow | Direct commits |
| `deeplumiere/leagent_eee` (HF Dataset) | Operational memory: queues, search history, registry overlay, pending approvals, adapter audits, daily run logs, saved scripts | Direct commits by agent |
| `deeplumiere/EEE_datastore` (HF Dataset) | **Test datastore** for validated EEE records (`EEE_DATASTORE_REPO_ID=deeplumiere/EEE_datastore`) | Direct commits (validated records only) |
| `evaleval/EEE_datastore` (HF Dataset) | Upstream production datastore | **NEVER write** (no credentials, hard-blocked in code) |

---

## Complete List of Changes

### A. New `leagent_eee/` Package (Agentic Acquisition Core)
- `leagent_eee/__init__.py` & `leagent_eee/config.py`: Env-driven config (`HF_TOKEN`, `GEMINI_API_KEY`, `LEAGENT_STATE_REPO=deeplumiere/leagent_eee`, `EEE_DATASTORE_REPO_ID=deeplumiere/EEE_datastore`, `INKLING_SPACE_ID`), with explicit assertion rejecting `evaleval/EEE_datastore` and `evaleval/EEE_raw`.
- `leagent_eee/models/`: Modular `ModelBackend` interface (`generate`, `extract_to_schema`, `extract_from_media`) + `gemini.py` (`GEMINI_API_KEY` / Batch API) + `hf_zerogpu.py` (`gradio_client` to `Inkling-2-Mini` Space, invoked **only** on new unstructured sources).
- `leagent_eee/state/hf_sync.py`: Read/write `queue/priority_intake.jsonl`, `queue/discovered_backlog.jsonl`, `search/where_to_search.yaml`, `search/searched_history.jsonl`, `registry_overlay/`, `audits/`, `runs/YYYY-MM-DD/`, and `artifacts/`.
- `leagent_eee/search/web_search.py`: Autonomous search (arXiv API, HF Hub API, GitHub, curated lab domains) with Gate 1 (domain/query allowlist + blocklist + history dedup) and Gate 2 (relevance score `>= 0.70`, logging rejections to `searched_history.jsonl`).
- `leagent_eee/extract/sheet_walker.py`: Recursive sheet/table walker (tab enumeration → blank-row/col block segmentation → multi-row/merged header flattening → recursive sub-table splitting → registry-first column mapping, calling `ModelBackend` only on `(header + 3 sample rows)` when ambiguous).
- `leagent_eee/audit/adapter_auditor.py`: Daily rotating audit of `every_eval_ever/adapters/catalog.py` (`--emit-source-version`, `--dry-run`, `runnable=False` re-checks) → writes `audits/adapter_health.json` & `audits/improvement_tickets.jsonl`.
- `leagent_eee/registry/overlay.py`: Manages `similar_names` fuzzy/alias matching, organization metadata (`canonical_name`, `logo_url`, `team_member_hf_ids`), `pending_approvals.jsonl` human-approval queue, and approved sync to `eval-card-registry`.
- `leagent_eee/runner.py` & `leagent_eee/__main__.py`: 5-stage daily orchestrator (Sync → Audit → Discover → Source-First Acquire → Validate & Commit).

### B. `every_eval_ever/` Upgrades (Schema, Validator, Adapters)
- `every_eval_ever/schemas/eval.schema.json` (`v0.4.0-alpha`, backward-compatible):
  - Add optional `modality_spec` (`input_modalities`, `output_modalities` including `table` & `action`, `modality_parameters`).
  - Add optional `task_spec` (`task_id`, `task_domain`, `learning_regime`, `adaptation_shots`).
  - Extend `$defs.model_info` with optional `parameter_count`, `model_family`, `training_setup`.
  - Add optional `infrastructure` / `embodiment` (`hardware_platform`, `environment_sim`).
- `every_eval_ever/schemas/instance_level_eval.schema.json`:
  - Support `media_ref` alongside text in `input`/`output`; make `evaluation.is_correct` nullable and add `pairwise_outcome` (`win | loss | tie`).
- `every_eval_ever/validator/validation_core.py` & `every_eval_ever/validator/cli.py`:
  - Add `--registry-check` semantic validation against `eval_card_registry.json` + `registry_overlay/` (`similar_names` resolution; flag unknown orgs/metrics/benchmarks/tasks instead of silent pass).
- `every_eval_ever/adapters/*`:
  - Audit and update existing adapters to pass `--registry-check` cleanly and emit canonical `developer`, `metric_id`, `evaluation_name`, and `--emit-source-version`.
  - Onboard initial multimodal adapters (e.g., `open_asr`, `open_tts`, `mmmu`, `robolab_120`).

### C. Minimal `Inkling-2-Mini` ZeroGPU Space (`space/`)
- `space/app.py` & `space/requirements.txt`:
  - Bare-bones Gradio Space on EvalEval ZeroGPU (`@spaces.GPU(duration=120)`).
  - **Pre-loaded Harness, Templates & Daemon Hooks (`leagent_eee/models/harness.py`)**: Gives `Inkling-2-Mini` pre-loaded `eval.schema.json` context, canonical EEE record/adapter templates, and daemon/background runner callback hooks so it extracts and formats records efficiently rather than prompting from scratch.
  - **Tab 1 (`Run Inkling-2-Mini`)**: Button-triggered (and `gradio_client`-callable) extraction from URL / arXiv ID / PDF / image / text → uses pre-loaded harness + templates → validates via `every_eval_ever/schema.py` → commits to `deeplumiere/EEE_datastore` + logs/triggers daemon hooks to `deeplumiere/leagent_eee`.
  - **Tab 2 (`Priority Mini-Form`)**: Appends manual benchmark requests to `queue/priority_intake.jsonl` in `deeplumiere/leagent_eee`.
  - **Privacy (`submitter_hf_id` → `submitter_uid`)**: Maps HF OAuth user to an opaque random `sub_<uuid4>` stored only in the private registry/state store; `EEE_datastore` receives only `submitter_id: "sub_..."`.

### D. GitHub Actions & Automation (`.github/`)
- `.github/ISSUE_TEMPLATE/benchmark-intake.yml`: Optional GitHub mini-form synced to `queue/priority_intake.jsonl`.
- `.github/workflows/leagent_daily.yml`: Daily cron (`02:00 UTC`) running `python -m leagent_eee.runner`.

---

## Staged Execution Plan

### Stage 1 — Core Foundation & Guardrails
- [x] **1.1** Create `leagent_eee/config.py` with hard block on `evaleval/EEE_datastore` & `evaleval/EEE_raw`.
- [x] **1.2** Implement `leagent_eee/state/hf_sync.py` and initialize `deeplumiere/leagent_eee` folder structure (`queue/`, `search/`, `registry_overlay/`, `audits/`, `runs/`, `artifacts/`).
- [x] **1.3** Implement `leagent_eee/models/` (`ModelBackend` base + `harness.py` templates/daemon hooks + `gemini.py` + `hf_zerogpu.py`) with unit tests.
- [x] **1.4** Implement `leagent_eee/audit/adapter_auditor.py` to scan `every_eval_ever/adapters/catalog.py`.

### Stage 2 — Autonomous Discovery & Recursive Sheet Walker
- [x] **2.1** Implement `leagent_eee/search/web_search.py` (arXiv, HF Hub, curated domains + Gate 1 blocklist + Gate 2 relevance filter).
- [x] **2.2** Implement `leagent_eee/extract/sheet_walker.py` (tab/block/multi-header recursive parser + deterministic mapping + LLM fallback on headers+3 rows).
- [x] **2.3** Wire `leagent_eee/runner.py` (5-stage daily loop) and test end-to-end with `--dry-run`.

### Stage 3 — `v0.3.0` Working Semantic Registry & `v0.4.0` Forward-Compatibility
- [x] **3.1** (Opt-in `v0.4.0-alpha` preserving `v0.3.0` default) Added `every_eval_ever/schema_v0_4_alpha.py` (`modality_spec`, `task_spec`, `model_info`, `embodiment`, `media_ref`, nullable `is_correct`, `pairwise_outcome`).
- [x] **3.2** Implement `leagent_eee/registry/overlay.py` (`similar_names`, org `logo_url` + `team_member_hf_ids`, `pending_approvals.jsonl`, `submitter_uid` pseudonymization, `v0.3.0` semantic validation).
- [x] **3.3** Upgrade `every_eval_ever/validator/` with `--registry-check` CLI flag + `pytest` suite.
- [x] **3.4** Update existing adapters for semantic registry compliance & log fixes.

### Stage 4 — Minimal `Inkling-2-Mini` ZeroGPU Space
- [x] **4.1** Build `space/app.py` & `space/requirements.txt` (button-triggered `Inkling-2-Mini` extractor with pre-loaded `HarnessContext` + `v0.3.0` `schema.py` + `deeplumiere/EEE_datastore` commit + Priority Mini-Form + `submitter_uid` mapping).
- [ ] **4.2** Connect `leagent_eee/models/hf_zerogpu.py` to the live Space and verify 20-min ZeroGPU budget guard (only called on new unstructured data).

### Stage 5 — Daily Cron & First Multimodal Benchmarks
- [x] **5.1** Add `.github/workflows/leagent_daily.yml` and `.github/ISSUE_TEMPLATE/benchmark-intake.yml`.
- [ ] **5.2** Onboard first multimodal benchmarks (e.g., `open_asr`, `mmmu`, `robolab_120`) into `deeplumiere/EEE_datastore`.

---

## Progress Log

| Date | Stage | Action | Outcome / Notes |
|---|---|---|---|
| 2026-12-01 | Planning | Designed full architecture, multimodal schema plan, semantic registry + privacy flow, and staged roadmap | Saved to `ROADMAP.md` |
| 2026-12-01 | Stage 1 | Implemented `config.py`, `state/hf_sync.py`, `models/` (`harness.py`, `base.py`, `gemini.py`, `hf_zerogpu.py`), `audit/adapter_auditor.py` | 16/16 unit tests passing |
| 2026-12-01 | Stage 2 | Implemented `search/web_search.py`, `extract/sheet_walker.py`, `runner.py` & `__main__.py` | 5/5 unit tests passing; `python -m leagent_eee --dry-run` verified |
| 2026-12-01 | Stage 3.2, 4.1, 5.1 | Implemented `registry/overlay.py` (`v0.3.0`-first + `submitter_uid` privacy), `space/app.py`, `.github/workflows/leagent_daily.yml`, `.github/ISSUE_TEMPLATE/benchmark-intake.yml` | 24/24 total `tests/leagent_eee/` tests passing |
| 2026-12-01 | Stage 3.3, 3.4 | Added `--registry-check` to `every_eval_ever/validator/` (`validation_core.py`, `validate.py`, `cli.py`) with `similar_names` resolution & deduped `pending_approvals.jsonl` staging; audited 44 adapters in `catalog.py` (26 runnable, 19 missing `--emit-source-version`) and added canonical `metric_id` to `exgentic`, `global_mmlu_lite`, `multi_swe_bench`, `swe_bench_verified`, `swe_polybench` | All `tests/leagent_eee/`, `test_validate.py`, `test_validation_scope.py`, `test_adapter_catalog.py`, and updated adapter tests passing |
| 2026-12-02 | Stage 2, 3.1, 3.4 | Added persistent `search/potential_sources.jsonl` watchlist with deterministic `shard_day` (0..6) weekly distributed re-checking in `hf_sync.py`, `web_search.py`, and `runner.py` (only triggers extraction on content hash change); added `metric_id`/`metric_name` & `--emit-source-version` to `hal/adapter.py`; added opt-in `v0.4.0-alpha` models in `every_eval_ever/schema_v0_4_alpha.py` | 7/7 new tests in `test_potential_sources_and_v04.py` + `tests/leagent_eee/`, `test_hal_adapter.py`, `test_adapter_catalog.py`, `test_validate.py` passing |
