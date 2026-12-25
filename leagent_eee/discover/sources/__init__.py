"""Built-in Tier 1 discovery source readers (Zero AI)."""

from leagent_eee.discover.sources.arxiv import read_arxiv
from leagent_eee.discover.sources.awesome_eval_lists import read_awesome_eval_lists
from leagent_eee.discover.sources.curated_web_hubs import read_curated_web_hubs
from leagent_eee.discover.sources.epoch_ai import read_epoch_ai
from leagent_eee.discover.sources.eval_frameworks import read_eval_frameworks
from leagent_eee.discover.sources.github_benchmarks import read_github_benchmarks
from leagent_eee.discover.sources.hf_benchmarks import read_hf_benchmarks
from leagent_eee.discover.sources.hf_daily_papers import read_hf_daily_papers
from leagent_eee.discover.sources.inspect_evals import read_inspect_evals
from leagent_eee.discover.sources.lm_eval_harness import read_lm_eval_harness
from leagent_eee.discover.sources.openreview_benchmarks import read_openreview_benchmarks
from leagent_eee.discover.sources.rss_newsletters import read_rss_newsletters
from leagent_eee.discover.sources.web_search_discovery import read_web_search_discovery

__all__ = [
    'read_arxiv',
    'read_awesome_eval_lists',
    'read_curated_web_hubs',
    'read_epoch_ai',
    'read_eval_frameworks',
    'read_github_benchmarks',
    'read_hf_benchmarks',
    'read_hf_daily_papers',
    'read_inspect_evals',
    'read_lm_eval_harness',
    'read_openreview_benchmarks',
    'read_rss_newsletters',
    'read_web_search_discovery',
]
