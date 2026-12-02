"""Extraction utilities including recursive sheet walker and EEE schema normalizer."""

from leagent_eee.extract.eee_normalizer import (
    canonical_repo_path,
    extract_record_list,
    normalize_extracted_record,
    stage_path_for_record,
    structured_json_to_eee_records,
    tables_to_eee_records,
)
from leagent_eee.extract.sheet_walker import (
    ExtractedTable,
    flatten_headers,
    map_columns_deterministic,
    segment_blocks,
    walk_csv_text,
    walk_grid,
    walk_workbook,
)

__all__ = [
    'ExtractedTable',
    'canonical_repo_path',
    'extract_record_list',
    'flatten_headers',
    'map_columns_deterministic',
    'normalize_extracted_record',
    'segment_blocks',
    'stage_path_for_record',
    'structured_json_to_eee_records',
    'tables_to_eee_records',
    'walk_csv_text',
    'walk_grid',
    'walk_workbook',
]
