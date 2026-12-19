# `leagent_eee` & CI/CD Workflows — Technical Report

**Scope:** Architecture, runtime semantics, state/registry contracts, extraction pipelines, and GitHub Actions automation for [`leagent_eee`](../leagent_eee/) and [`.github/workflows`](../.github/workflows/).  
**Target Schema:** EveryEvalEver (EEE) `v0.3.0` (`eval.schema.json`), with opt-in `v0.4.0-alpha` schema support in `every_eval_ever/schema_v0_4_alpha.py`.

---

## 1. System Architecture & Repository Boundaries

`leagent_eee` is the autonomous benchmark discovery, onboarding, normalization, and synchronization subsystem layered on top of the read-only `every_eval_ever` core package. It separates **zero-AI deterministic pipelines** (discovery, update checking, adapter execution, schema validation, deduplication) from **LLM/VLM-assisted onboarding** (PDF table extraction, multi-page leaderboard crawling, adapter code generation).

```mermaid
flowchart LR
    subgraph Discovery["1. Discovery (Zero AI)"]
        S1["12 Tier-1 Readers<br/>(stageA)"] --> S2["Heuristic Scorer & Gate<br/>(stageB)"]
    end

    subgraph State["Operational State (HF: deeplumiere/leagent_eee)"]
        Disc["discover/discovered.json<br/>discover/reviewed.json"]
        Reg["registry/{sources,benchmarks,models,harnesses}.json"]
        Ov["registry_overlay/{similar_names,organizations,pending_approvals,submitter_map}"]
        Quar["scores/quarantine.jsonl"]
        Dedup["runs/dedup_ledger.json"]
        Aud["audits/improvement_tickets.jsonl"]
    end

    subgraph Onboarding["2. AI-Assisted Onboarding"]
        OnbP["onboard_paper<br/>(scrape_pdf_to_eee)"]
        OnbL["onboard_leaderboard<br/>(build_adapter_from_structured_source)"]
        OnbQ["onboard_discovered_queue"]
    end

    subgraph Sync["3. Update Check & Deterministic Sync"]
        Chk["check_updates<br/>(--emit-source-version / SHA-256)"]
        Run["sync_sources<br/>(Isolated Subprocess + Drop-Guard)"]
        Val["validate_aggregate<br/>(registry_check=True)"]
    end

    DS["Test Datastore<br/>(HF: deeplumiere/EEE_datastore)"]

    S2 --> Disc
    Disc --> OnbQ
    OnbQ --> OnbP
    OnbQ --> OnbL
    OnbL -->|"PR Gate (pending_review)"| Git["leagent_eee/adapters/<br/>*_adapter.py + *_benchmark.json"]
    OnbP -->|"static='paper'"| Val
    Chk -->|"needs_sync=True"| Reg
    Reg --> Run
    Git --> Run
    Run -->|"Thin/Unresolved"| Quar
    Chk -->|"--rematch"| Quar
    Quar -->|"rematch_quarantine"| Val
    Run --> Val
    Val --> Dedup
    Val --> DS
```

### 1.1 Write Policy & Hard Guardrails

All Hugging Face Hub targets are validated at configuration instantiation in [`leagent_eee/config.py`](../leagent_eee/config.py) via `assert_repo_allowed()`.

| Repository / Path | Role | Write Policy | Enforcement Mechanism |
|---|---|---|---|
| `DeepLumiere/leagent_eee` (GitHub) | Source code, generated adapters (`leagent_eee/adapters/`), tests, workflows | PR-gated for generated adapters; direct commits for code | `_ensure_not_every_eval_ever()` blocks writes into `every_eval_ever/` |
| `deeplumiere/leagent_eee` (HF Dataset) | Operational state: discovery queues, registries, overlay, quarantine, dedup ledger, tickets | Read/write by `StateStore` (`LEAGENT_STATE_REPO`) | `assert_repo_allowed()` |
| `deeplumiere/EEE_datastore` (HF Dataset) | Validated EEE `v0.3.0` evaluation records (`data/<bench>/<org>/<model>/<uuid>.json`) | Read/write by `DatastoreSync` (`EEE_DATASTORE_REPO_ID`) | `assert_repo_allowed()` |
| `evaleval/EEE_datastore` & `evaleval/EEE_raw` (HF) | Upstream production datastores | **Hard-blocked (never write)** | `FORBIDDEN_REPOS` in `config.py` raises `ProductionRepoBlockedError` |

### 1.2 Subprocess Credential Isolation

When `sync_sources` in [`leagent_eee/runner.py`](../leagent_eee/runner.py) executes an adapter script, `sanitized_subprocess_env()` strips all Hugging Face publication tokens (`HF_TOKEN`, `HF_HUB_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HUGGINGFACEHUB_API_TOKEN`) from the child environment, injects the repository root onto `PYTHONPATH`, sets `PYTHONIOENCODING=utf-8`, and runs the adapter inside an isolated `tempfile.TemporaryDirectory()`.

---

## 2. Configuration & Model Backends

### 2.1 Environment Variables (`LeagentConfig.from_env`)

Defined in [`leagent_eee/config.py`](../leagent_eee/config.py):

| Variable | Default | Purpose |
|---|---|---|
| `HF_TOKEN` | `None` | Auth token for `StateStore`, `DatastoreSync`, and `HFInferenceBackend` |
| `GEMINI_API_KEY` | `None` | Auth key for `GeminiBackend` |
| `LEAGENT_MODEL_BACKEND` | `gemini` | Active backend selector (`gemini`, `hf_inference`, `hf_zerogpu`) |
| `LEAGENT_GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model ID |
| `LEAGENT_HF_MODEL` / `LEAGENT_HF_INFERENCE_MODEL` | `thinkingmachines/Inkling-2-Small` | HF router model ID (overridden to `deepseek-ai/DeepSeek-V4.1-Flash-1214` in onboarding workflows if unset) |
| `LEAGENT_HF_BILL_TO` / `HF_BILL_TO` | `evaleval` | Sent as `X-HF-Bill-To` header on HF router requests |
| `LEAGENT_STATE_REPO` | `deeplumiere/leagent_eee` | Operational state HF dataset repo |
| `EEE_DATASTORE_REPO_ID` | `deeplumiere/EEE_datastore` | Target datastore HF dataset repo |
| `INKLING_SPACE_ID` | `thinkingmachines/Inkling-2-Mini` | Gradio Space ID for `InklingZeroGPUBackend` |
| `LEAGENT_CACHE_DIR` | `.leagent_cache` | Local cache root for state and staged records |
| `LEAGENT_ZEROGPU_BUDGET_SECONDS` | `1200` | Daily ZeroGPU execution cap (20 minutes) |

### 2.2 Modular `ModelBackend` Implementations

All backends implement the `ModelBackend` ABC in [`leagent_eee/models/base.py`](../leagent_eee/models/base.py) (`generate`, `extract_to_schema`, `extract_from_media`) and return a `ModelResponse` dataclass:

- **`GeminiBackend`** ([`leagent_eee/models/gemini.py`](../leagent_eee/models/gemini.py)): Uses `google-genai` (`genai.Client`). Supports `response_mime_type='application/json'` when `json_schema` is passed, and multimodal file/PDF bytes extraction.
- **`HFInferenceBackend`** ([`leagent_eee/models/hf_inference.py`](../leagent_eee/models/hf_inference.py)): Posts OpenAI-compatible chat completions to `https://router.huggingface.co/v1/chat/completions` with `X-HF-Bill-To`.
- **`InklingZeroGPUBackend`** ([`leagent_eee/models/hf_zerogpu.py`](../leagent_eee/models/hf_zerogpu.py)): Calls the Gradio `/run_inkling` endpoint via `gradio_client.Client`. Enforces two hard guards:
  1. `UnstructuredOnlyGuardError`: Refuses invocation if `is_new_unstructured=False`.
  2. `ZeroGPUBudgetExceededError`: Tracks `seconds_used_today` against `daily_budget_seconds` (default `1200s`).
- **`HarnessContext`** ([`leagent_eee/models/harness.py`](../leagent_eee/models/harness.py)): Pre-loads `eval.schema.json`, `RECORD_TEMPLATE`, `ADAPTER_TEMPLATE`, and `DaemonHooks` into extraction prompts so models emit schema-aligned structures without cold-start prompting.

---

## 3. State, Catalog & Registry Overlay

### 3.1 `StateStore` & `DatastoreSync`

Implemented in [`leagent_eee/state/hf_sync.py`](../leagent_eee/state/hf_sync.py):

- **`StateStore`**: Reads and writes JSON/JSONL/YAML/text files against `LEAGENT_STATE_REPO` (backed by `.leagent_cache/<owner>__<repo>/`). `init_repo_layout()` seeds missing files from `DEFAULT_SEED_FILES` (`queue/priority_intake.jsonl`, `queue/discovered_backlog.jsonl`, `search/where_to_search.yaml`, `registry/source_registry.json`, `registry_overlay/*`, `audits/*`). When `dry_run=True`, all writes remain local and no Hub commits occur.
- **`DatastoreSync`**: Stages validated EEE JSON files locally under `data/<collection>/<org>/<model>/<uuid>.json` and commits batches to `EEE_DATASTORE_REPO_ID` via `huggingface_hub.HfApi.create_commit`.

### 3.2 `CatalogStore` & `RegistryOverlay`

- **`CatalogStore`** ([`leagent_eee/registry/catalog_store.py`](../leagent_eee/registry/catalog_store.py)): Layered read/write catalog managing `registry/benchmarks.json`, `registry/models.json`, `registry/harnesses.json`, and `registry/source_registry.json`, with read-only fallback to `every_eval_ever.helpers.eval_card_registry.Registry`.
- **`RegistryOverlay`** ([`leagent_eee/registry/overlay.py`](../leagent_eee/registry/overlay.py)):
  - **Alias resolution**: `resolve_similar_name()` checks `BUILTIN_SIMILAR_NAMES` + `registry_overlay/similar_names.json`, falling back to `difflib.get_close_matches(..., cutoff=0.85)`.
  - **Human approval queue**: `request_registry_update()` deduplicates and appends unknown entities to `registry_overlay/pending_approvals.jsonl`.
  - **Submitter privacy**: `get_or_create_submitter_uid()` maps HF usernames to opaque `sub_<12-hex>` IDs stored exclusively in `registry_overlay/submitter_map.json`; only `sub_...` is ever emitted into `EEE_datastore`.

---

## 4. Core Operational Pipelines (`python -m leagent_eee`)

The unified CLI in [`leagent_eee/__main__.py`](../leagent_eee/__main__.py) exposes seven subcommands: `discover`, `check-updates`, `onboard`, `onboard-queue`, `sync`, `rematch`, `pdf`, and `build-adapter`.

### 4.1 Discovery Engine (`discover`)

Implemented in [`leagent_eee/discover/core.py`](../leagent_eee/discover/core.py) with **zero AI calls**:

1. **Stage A (`stageA`)**: Loads `discover/sources.json` (defaulting to `DEFAULT_DISCOVER_SOURCES`, 12 Tier-1 readers in `leagent_eee/discover/sources/`):
   - `hf_daily_papers`, `hf_benchmarks`, `inspect_evals`, `lm_evaluation_harness`, `epoch_ai`, `arxiv` (`cs.CL`, `cs.LG`, `cs.AI`, `cs.CV`, `cs.RO`), `rss_newsletters`, `curated_web_hubs`, `github_benchmarks` (`min_stars: 50`), `openreview_benchmarks`, `eval_frameworks`, `awesome_eval_lists`.
   - Executes each enabled reader in a single-worker `ThreadPoolExecutor` with `timeout_seconds` (default `30.0s`) and `pool.shutdown(wait=False, cancel_futures=True)` so hung HTTP readers never block the run.
   - Deduplicates against a rolling `SEEN_WINDOW_LIMIT = 2000` `external_id` window per source in `discover/discovered.json['seen']`.
2. **Stage B (`stageB`)**:
   - Canonicalizes URLs (normalizes `http`->`https`, strips `utm_*`/tracking params, canonicalizes `arxiv.org/pdf/<id>` -> `/abs/<id>`, strips `.git` on GitHub).
   - Filters out entries already in `discover/reviewed.json`, matched against `CatalogStore` benchmarks, or covered by `every_eval_ever` built-in adapters (`is_covered_by_builtin_adapter()`).
   - Scores remaining candidates deterministically via `score_candidate()` in `[0.0, 1.0]` using kind base weights (`leaderboard: 0.45`, `benchmark/harness_task: 0.40`, `paper: 0.20`), host bonuses, strong/secondary evaluation terms, negative-term penalties, and an AI/ML concept gate (caps score at `0.40` if no AI concept or trusted host is present).
   - Optionally verifies HTTP liveness (`--check-liveness`) before routing candidates into `catalog`, `watch` (expires after `WATCH_TTL_DAYS = 14`), or `papers`, and links sibling paper/code/dataset URLs.

### 4.2 Update Checking & Quarantine Rematch (`check-updates`, `rematch`)

Implemented in [`leagent_eee/check_updates.py`](../leagent_eee/check_updates.py):

- Iterates `registry/source_registry.json` and standalone `registry/benchmarks.json` cards.
- Strictly skips `static == 'paper'`, `source_kind == 'paper'`, and statuses in `{'static', 'paused', 'archived', 'pending_review'}`.
- Resolves runnable adapter targets; if `--emit-source-version` is set, probes `adapter --emit-source-version`. Otherwise falls back to HTTP `GET` SHA-256 content hashing (`_fetch_content_hash`).
- When a version or hash differs from `last_source_version` / `last_content_hash`, sets `pending_source_version` / `pending_content_hash` and `needs_sync = True` **without overwriting `last_*` baselines** (baselines advance only after a clean `sync`).
- With `--rematch` (or standalone `rematch`), invokes `rematch_quarantine()` in [`leagent_eee/extract/eee_normalizer.py`](../leagent_eee/extract/eee_normalizer.py) to re-attempt hydration of `scores/quarantine.jsonl` entries against updated benchmark/model cards and publish newly resolved records.

### 4.3 AI-Assisted Onboarding (`onboard`, `onboard-queue`, `pdf`, `build-adapter`)

Implemented in [`leagent_eee/onboard.py`](../leagent_eee/onboard.py), [`leagent_eee/pdf_scraper.py`](../leagent_eee/pdf_scraper.py), [`leagent_eee/leaderboard_crawler.py`](../leagent_eee/leaderboard_crawler.py), and [`leagent_eee/adapter_builder.py`](../leagent_eee/adapter_builder.py):

- **Paper (`onboard paper <url>`)**: Calls `scrape_pdf_to_eee()` (reads up to `_MAX_PDF_PAGES = 80` / `_MAX_PDF_CHARS = 80_000`, expands compact `{"benchmark", "rows"}` extractions with group-level scale reconciliation, splits multi-benchmark records). Registers a `static="paper"` card in `registry/benchmarks.json`. Resolves models via `ModelResolver` (checking `registry/models.json`, `similar_names`, HF Hub API, `models.dev`, and EEE GitHub seed models); unresolved models are quarantined to `scores/quarantine.jsonl` unless `--auto-register-models` is passed.
- **Leaderboard (`onboard leaderboard <url>`)**: Runs `discover_leaderboard_structure()` (multi-page HTML table, `__NEXT_DATA__`/`application/json` script tag, and API endpoint discovery) followed by an agentic exploration loop (`inspect_table`, `inspect_json`, `search_html`, `get_html_snippet`, `fetch_url`) in `build_adapter_from_structured_source()`. Generates `leagent_eee/adapters/<adapter_key>_adapter.py` and `<adapter_key>_benchmark.json`. By default (`pr_gate=True`), registers the source with `status='pending_review'` so `sync` will not execute it until a human reviews and merges the PR (use `--no-pr-gate` to activate immediately).
- **Organization (`onboard organization <url>`)**: Crawls an organization's index page/HF/GitHub links, registers org metadata in `registry_overlay/organizations.json`, and queues discovered evaluation URLs into `queue/discovered_backlog.jsonl`.
- **Queue Batching (`onboard-queue`)**: Processes unreviewed candidates from `discover/discovered.json` using `_select_diverse_batch(..., max_per_host=2)` to prevent single-domain starvation.

### 4.4 Deterministic Sync (`sync`)

Implemented in `sync_sources()` in [`leagent_eee/runner.py`](../leagent_eee/runner.py):

1. **Target Resolution (`resolve_adapter_target`)**: Resolves `adapter_key` in strict precedence:
   1. Read-only `every_eval_ever.adapters.catalog.BY_KEY` (auto-registered when `--register-builtins` is passed).
   2. Git-tracked `leagent_eee/adapters/<key>_adapter.py` (or `<key>/adapter.py`).
   3. `StateStore`-cached `adapters/<key>/adapter.py` (**strictly gated** on `source_status == 'active'`).
2. **Pre-execution Skip**: Skips `static == 'paper'`, `status != 'active'`, and unchanged sources (matching `last_source_version` or `last_content_hash`) unless `--force` or `needs_sync=True`.
3. **Isolated Execution & Guards**: Runs the adapter subprocess in an isolated temp directory with sanitized env. Enforces:
   - **Empty-output guard**: Fails if 0 JSON records are emitted.
   - **`< 50%` row-count drop-guard**: If `prev_count > 0` and `new_count < 0.5 * prev_count` (without `--force`), blocks publication, sets `status='blocked_drop_guard'`, and appends a `row_count_drop_guard` ticket to `audits/improvement_tickets.jsonl`.
4. **Normalization, Hydration & Validation**:
   - Thin score objects are passed to `hydrate_thin_score()` (quarantined on unresolved model/developer).
   - Full EEE records are normalized via `normalize_extracted_record()` and `canonicalize_with_entity_registry()` (with `--strict-model-registry` quarantining unknown models).
   - Each record is fingerprinted via `_record_fingerprint()` (using `normalized_hash` excluding `detailed_evaluation_results.file_path`) and checked against `runs/dedup_ledger.json`.
   - Each record is staged and validated with `validate_aggregate(..., run_semantic_checks=True, registry_check=True, stage_unknown_registry=False)`.
5. **Commit & Advance**: Only when all records validate cleanly and `DatastoreSync.publish_records()` succeeds does `sync_sources` update `runs/dedup_ledger.json`, `last_row_count`, `last_content_hash`, `last_source_version`, and clear `needs_sync`.

### 4.5 Spreadsheet Extraction (`sheet_walker.py`)

[`leagent_eee/extract/sheet_walker.py`](../leagent_eee/extract/sheet_walker.py) parses arbitrary 2D grids (CSV/TSV/Excel-like sheets) deterministically before falling back to an LLM:
1. `segment_blocks()`: Splits grids horizontally by empty rows and vertically by empty columns.
2. `_split_recursive()`: Splits sub-tables separated by single-cell section banners (up to `depth=4`).
3. `flatten_headers()`: Forward-fills merged/blank header cells and joins multi-row headers with `' / '`.
4. Maps columns via `_COLUMN_SYNONYMS` and only invokes `ModelBackend` on `(headers + 3 sample rows)` when column mapping is ambiguous.

---

## 5. GitHub Actions Workflows (`.github/workflows/`)

The repository contains **11 workflows** split across two operational domains: the `leagent_eee` agentic acquisition pipeline (6 workflows) and the upstream `every_eval_ever` ingestion, CI, typegen, and release pipeline (5 workflows).

### 5.1 Schedule & Execution Timeline (UTC)

| UTC Time | Workflow File | Name | Trigger |
|---|---|---|---|
| `01:14` daily | `flat-rebuild.yml` | Flat rebuild | `schedule` + `workflow_run` (`Adapter ingestion`) + `workflow_dispatch` |
| `01:15` daily | `discover.yml` | Discover Benchmark Sources | `schedule` + `workflow_dispatch` |
| `02:30` daily | `check_updates.yml` | Check Benchmark Updates | `schedule` + `workflow_dispatch` |
| `02:44` Sunday | `flat-rebuild.yml` | Flat rebuild (`--verify`) | `schedule` (deep hash pass) |
| `03:17` daily | `adapter_cron.yml` | Adapter ingestion | `schedule` + `workflow_dispatch` |
| `03:45` daily | `sync_sources.yml` | Sync Active Benchmark Sources | `schedule` + `workflow_dispatch` |
| `04:00` daily | `onboard_discovered.yml` | Onboard Discovered Queue | `schedule` + `workflow_dispatch` |
| Manual | `onboard_source.yml` | Onboard Benchmark Source | `workflow_dispatch` |
| Manual | `leagent_daily.yml` | leagent_eee Manual Acquisition (Legacy) | `workflow_dispatch` |
| On PR / `main` | `test.yml` | Tests | `pull_request` + `push` (`main`) |
| On schema push | `regenerate_types.yml` | Regenerate Pydantic types | `push` (`main`, schema paths) + `workflow_dispatch` |
| On release branch | `release.yml` | Release | `push` (`test-release`, `release`) |

---

### 5.2 `leagent_eee` Acquisition Workflows

#### 1. `discover.yml` — Discover Benchmark Sources
- **Schedule / Dispatch**: `15 1 * * *` (daily 01:15 UTC); inputs `sources` (comma-separated `source_id`s), `dry_run`.
- **Concurrency & Permissions**: `group: leagent-discover`, `cancel-in-progress: false`; `contents: read`.
- **Execution**: Installs runtime dependencies via `pip` on Python 3.12 (`pydantic`, `jsonschema`, `pyyaml`, `httpx`, `requests`, `huggingface_hub`, `pypdf`, `rich`, `beautifulsoup4`) and runs:
  `python -m leagent_eee discover --check-liveness --json` (+ `--sources`, `--dry-run`).
- **Secrets / Env**: `HF_TOKEN`, `LEAGENT_STATE_REPO=deeplumiere/leagent_eee`, `EEE_DATASTORE_REPO_ID=deeplumiere/EEE_datastore`.

#### 2. `check_updates.yml` — Check Benchmark Updates
- **Schedule / Dispatch**: `30 2 * * *` (daily 02:30 UTC); inputs `rematch` (default `true`), `emit_source_version` (default `true`), `dry_run`.
- **Concurrency & Permissions**: `group: leagent-check-updates`, `cancel-in-progress: false`; `contents: read`.
- **Execution**: Installs runtime dependencies + `inspect-ai` and runs:
  `python -m leagent_eee check-updates --json [--rematch] [--emit-source-version] [--dry-run]`.
- **Effect**: Flags changed live sources with `needs_sync=True` and rematches `scores/quarantine.jsonl` against updated registry cards.

#### 3. `sync_sources.yml` — Sync Active Benchmark Sources
- **Schedule / Dispatch**: `45 3 * * *` (daily 03:45 UTC); inputs `source`, `adapter`, `force`, `dry_run`.
- **Concurrency & Permissions**: `group: leagent-sync-sources`, `cancel-in-progress: false`; `contents: read`, `timeout-minutes: 60`.
- **Execution**: Runs `python -m leagent_eee sync --register-builtins --json [--source ...] [--adapter ...] [--force] [--dry-run]`.
- **Effect**: Executes active built-in and `leagent_eee/adapters/` adapters, enforces drop-guard and `validate_aggregate(registry_check=True)`, deduplicates via `runs/dedup_ledger.json`, and publishes new records to `deeplumiere/EEE_datastore`.

#### 4. `onboard_discovered.yml` — Onboard Discovered Queue
- **Schedule / Dispatch**: `0 4 * * *` (daily 04:00 UTC); inputs `limit` (default `'10'`), `kind` (`paper | leaderboard | all`, default `all`), `dry_run`.
- **Concurrency & Permissions**: `group: leagent-onboard-discovered`, `cancel-in-progress: false`; `contents: write`, `pull-requests: write`, `timeout-minutes: 45`.
- **Execution**: Installs runtime deps + `google-genai` and runs:
  `python -m leagent_eee onboard-queue --limit "${LIMIT}" --kind "${KIND}" --adapter-dir leagent_eee/adapters --auto-register-models --json`.
- **PR Gating**: Checks `git status --porcelain -- 'leagent_eee/adapters/*_adapter.py' 'leagent_eee/adapters/*_benchmark.json'`. If new/modified adapters exist (and `dry_run != true`), opens/updates a PR via `peter-evans/create-pull-request@v7` on branch `onboard/discovered-queue`.

#### 5. `onboard_source.yml` — Onboard Benchmark Source (Manual)
- **Trigger**: `workflow_dispatch` only; inputs `kind` (`paper | leaderboard | organization`), `source` (required), `source_name`, `organization` (default `unspecified`), `dry_run`.
- **Concurrency & Permissions**: `group: leagent-onboard-source`, `cancel-in-progress: false`; `contents: write`, `pull-requests: write`, `timeout-minutes: 45`.
- **Execution**: Runs `python -m leagent_eee onboard "${KIND}" "${SOURCE}" --org "${ORGANIZATION}" --adapter-dir leagent_eee/adapters --json`.
- **PR Gating**: For `kind == 'leaderboard'` (when `dry_run != true`), derives a 48-char slug branch `onboard/<slug>` and opens a PR containing `leagent_eee/adapters/*_adapter.py` and `*_benchmark.json` so a maintainer reviews before `sync_sources.yml` activates the adapter.

#### 6. `leagent_daily.yml` — leagent_eee Manual Acquisition (Legacy)
- **Trigger**: `workflow_dispatch` only; inputs `pipeline` (`pdf | build-adapter`), `source`, `source_name`, `organization`, `dry_run`.
- **Permissions**: `contents: write`.
- **Execution**: Dispatches to legacy Step-1 commands `python -m leagent_eee pdf ...` or `python -m leagent_eee build-adapter ... --adapter-dir leagent_eee/adapters`. For `build-adapter` (non-dry-run), commits and pushes directly to the current branch as `github-actions[bot]`.

---

### 5.3 `every_eval_ever` Core, Ingestion & Release Workflows

#### 7. `adapter_cron.yml` — Adapter ingestion
- **Schedule / Dispatch**: `17 3 * * *` (daily 03:17 UTC); inputs `adapter`, `all_adapters`, `force_full`, `dry_run`.
- **Fork Guard**: Scheduled runs execute only when `github.repository == 'evaleval/every_eval_ever'`.
- **Job Graph**:
  1. `plan`: Runs `uv sync --locked` (Python 3.12, `UV_PROJECT_ENVIRONMENT=${{ runner.temp }}/eee-venv` to satisfy NLTK's CWD import guard) and `python -m every_eval_ever.cron plan` to emit a dynamic JSON job matrix and timeout budgets.
  2. `retire-benchpress`: Runs on schedule in `evaleval/every_eval_ever` (`environment: cron`) to execute `every_eval_ever.cron.retire_benchpress`.
  3. `run`: Matrix job (`max-parallel: 4`, `fail-fast: false`, `concurrency: adapter-cron-${{ matrix.adapter }}`) using `environment: cron`. Installs `uv sync --locked --group cron` in a secret-free step, then invokes `"${UV_PROJECT_ENVIRONMENT}/bin/python" -m every_eval_ever.cron run --adapter "${ADAPTER}"` with `HF_TOKEN` and per-adapter secrets (`ARTIFICIAL_ANALYSIS_API_KEY`, `LLM_STATS_API_KEY`, `MERCOR_EVAL_API_EVALEVAL_KEY`, `PVToken` -> `PAPERSWITHCODE_HF_TOKEN`, `Gated_HF_Token` -> `OPENEVAL_HF_TOKEN`).
  4. `summary`: Aggregates matrix outcomes.

#### 8. `flat-rebuild.yml` — Flat rebuild
- **Triggers**: `workflow_run` (after `Adapter ingestion` completes with `conclusion == 'success'`), `workflow_dispatch` (`dry_run`), `schedule` (`14 1 * * *` daily catch-up; `44 2 * * 0` Sunday deep `--verify` hash pass).
- **Guard & Concurrency**: Runs only on `evaleval/every_eval_ever`; `group: flat-rebuild`, `timeout-minutes: 240`, `environment: cron`.
- **Execution**: Installs `uv sync --locked` into `UV_PROJECT_ENVIRONMENT`, then runs `python -m every_eval_ever.cron.flat_rebuild [--dry-run] [--verify]` against the HF Hub API (avoiding full `data/` checkout).

#### 9. `test.yml` — Tests
- **Triggers**: `pull_request`, `push` to `main`; `permissions: contents: read`.
- **Jobs**:
  - `lint` (`5m`): `uv run --only-group dev ruff check every_eval_ever tests scripts`.
  - `tests` (`10m`): 4-cell matrix (`core`/`full` × `locked`/`loose`) installing into `UV_PROJECT_ENVIRONMENT=${{ runner.temp }}/eee-venv` and running `uv run pytest tests -v`.

#### 10. `regenerate_types.yml` — Regenerate Pydantic types
- **Triggers**: `workflow_dispatch`, `push` to `main` modifying `every_eval_ever/schemas/eval.schema.json` or `instance_level_eval.schema.json`.
- **Execution**: Uses `.github/ci-types` (`uv sync --locked --project .github/ci-types`) to run `datamodel-codegen` for `EvaluationLog` (`every_eval_ever/eval_types.py`) and `InstanceLevelEvaluationLog` (`every_eval_ever/instance_level_types.py`), followed by `python -m every_eval_ever.post_codegen`, `ruff check --fix`, `ruff format`, and targeted `pytest` (`test_validate.py`, `test_validation_scope.py`, `test_inf_serialization.py`, `test_check_duplicate_entries.py`). Opens/updates PR on `auto/regenerate-types`.

#### 11. `release.yml` — Release
- **Triggers**: `push` to `test-release` (TestPyPI rehearsal) or `release` (PyPI + git tag + GitHub Release). `permissions: {}` at workflow level (least-privilege per job).
- **Job Graph**:
  1. `build`: Reads exact `project.version` from `pyproject.toml`, detects PEP 440 prereleases (`a|b|rc`), runs `uv run --locked pytest tests -v`, builds wheel/sdist with `uv build`, and uploads `python-distributions` artifact.
  2. `prepare-release-tag`: Verifies or creates annotated tag `v<version>` (pushes on `release`, `git push --dry-run` on `test-release`).
  3. `publish-testpypi` / `publish-pypi`: Uses OIDC Trusted Publishing (`id-token: write`) in `testpypi` / `pypi` environments without static PyPI tokens; `release` also creates the GitHub Release.
