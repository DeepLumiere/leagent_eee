"""Single source of truth for loading and querying EveryEvalEver JSON schemas.

All prompts, templates, validators, and adapter generators must obtain schema
versions, enums, required fields, and section specs through this module rather
than hardcoding schema version strings or duplicating schema definitions.
"""

from __future__ import annotations

import copy
from typing import Any

from every_eval_ever.schema import (
    get_schema_fingerprint,
    get_schema_version,
    schema_json,
    schema_path,
    schema_text,
)

__all__ = [
    'get_schema_version',
    'get_schema_fingerprint',
    'schema_json',
    'schema_text',
    'schema_path',
    'get_top_level_properties',
    'get_required_fields',
    'resolve_ref',
    'describe_schema_section',
    'describe_schema_summary',
    'build_record_skeleton',
]

_DEFAULT_SCHEMA_NAME = 'eval.schema.json'


def get_top_level_properties(name: str = _DEFAULT_SCHEMA_NAME) -> dict[str, Any]:
    """Return the top-level ``properties`` dict from ``every_eval_ever/schemas/<name>``."""
    props = schema_json(name).get('properties')
    return dict(props) if isinstance(props, dict) else {}


def get_required_fields(name: str = _DEFAULT_SCHEMA_NAME) -> list[str]:
    """Return top-level ``required`` field names from the bundled schema."""
    req = schema_json(name).get('required')
    return [str(r) for r in req] if isinstance(req, list) else []


def resolve_ref(schema: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    """Resolve a local JSON Pointer ``$ref`` like ``#/$defs/model_info``."""
    ref = node.get('$ref')
    if not isinstance(ref, str) or not ref.startswith('#/'):
        return node
    cur: Any = schema
    for part in ref[2:].split('/'):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return node
    return cur if isinstance(cur, dict) else node


def _summarize_node(
    schema: dict[str, Any],
    node: dict[str, Any],
    *,
    depth: int = 0,
    max_depth: int = 2,
) -> dict[str, Any]:
    resolved = resolve_ref(schema, node)
    out: dict[str, Any] = {}
    if 'type' in resolved:
        out['type'] = resolved['type']
    if 'enum' in resolved:
        out['enum'] = list(resolved['enum'])
    if 'description' in resolved and isinstance(resolved['description'], str):
        desc = ' '.join(resolved['description'].split())
        out['description'] = desc[:200]
    if 'required' in resolved and isinstance(resolved['required'], list):
        out['required'] = list(resolved['required'])

    if depth >= max_depth:
        if 'properties' in resolved and isinstance(resolved['properties'], dict):
            out['properties'] = list(resolved['properties'].keys())
        elif 'oneOf' in resolved and isinstance(resolved['oneOf'], list):
            out['oneOf_refs'] = [
                str(opt.get('$ref') or opt.get('type') or 'variant')
                for opt in resolved['oneOf']
                if isinstance(opt, dict)
            ]
        return out

    if 'properties' in resolved and isinstance(resolved['properties'], dict):
        out['properties'] = {
            k: _summarize_node(schema, v, depth=depth + 1, max_depth=max_depth)
            for k, v in resolved['properties'].items()
            if isinstance(v, dict)
        }
    elif 'items' in resolved and isinstance(resolved['items'], dict):
        out['items'] = _summarize_node(schema, resolved['items'], depth=depth + 1, max_depth=max_depth)
    elif 'oneOf' in resolved and isinstance(resolved['oneOf'], list):
        out['oneOf'] = [
            _summarize_node(schema, opt, depth=depth + 1, max_depth=max_depth)
            for opt in resolved['oneOf']
            if isinstance(opt, dict)
        ]
    return out


def describe_schema_section(
    section: str,
    *,
    name: str = _DEFAULT_SCHEMA_NAME,
    max_depth: int = 3,
) -> dict[str, Any]:
    """Return a resolved summary of a top-level property or ``$defs/<key>`` section."""
    schema = schema_json(name)
    key = section.strip()
    if key.startswith('$defs/'):
        def_name = key.split('/', 1)[1]
        node = (schema.get('$defs') or {}).get(def_name)
    elif '.' in key:
        cur: Any = schema
        for part in key.split('.'):
            resolved = resolve_ref(schema, cur) if isinstance(cur, dict) else {}
            props = resolved.get('properties') or {}
            items = resolved.get('items')
            if part in props:
                cur = props[part]
            elif part == 'items' and isinstance(items, dict):
                cur = items
            elif isinstance(items, dict) and part in (resolve_ref(schema, items).get('properties') or {}):
                cur = resolve_ref(schema, items)['properties'][part]
            else:
                cur = None
                break
        node = cur
    else:
        node = (schema.get('properties') or {}).get(key) or (schema.get('$defs') or {}).get(key)

    if not isinstance(node, dict):
        available = sorted(
            set((schema.get('properties') or {}).keys())
            | {f'$defs/{k}' for k in (schema.get('$defs') or {}).keys()}
        )
        return {
            'error': f'Unknown schema section {section!r}',
            'available_sections': available,
        }

    return {
        'schema_file': name,
        'schema_version': get_schema_version(),
        'section': key,
        'spec': _summarize_node(schema, node, depth=0, max_depth=max_depth),
    }


def describe_schema_summary(name: str = _DEFAULT_SCHEMA_NAME) -> dict[str, Any]:
    """Compact structural summary of ``eval.schema.json`` for agent prompts/tools."""
    schema = schema_json(name)
    return {
        'schema_file': name,
        'schema_version': get_schema_version(),
        'required': get_required_fields(name),
        'additionalProperties': schema.get('additionalProperties'),
        'top_level_properties': {
            k: _summarize_node(schema, v, depth=0, max_depth=1)
            for k, v in (schema.get('properties') or {}).items()
            if isinstance(v, dict)
        },
        'defs': sorted((schema.get('$defs') or {}).keys()),
    }


def _skeleton_for_node(
    schema: dict[str, Any],
    node: dict[str, Any],
    *,
    depth: int = 0,
    max_depth: int = 2,
) -> Any:
    resolved = resolve_ref(schema, node)
    if 'enum' in resolved and isinstance(resolved['enum'], list) and resolved['enum']:
        return f"<{'|'.join(str(x) for x in resolved['enum'])}>"
    ntype = resolved.get('type')
    if ntype == 'object' or 'properties' in resolved:
        if depth >= max_depth:
            return {}
        props = resolved.get('properties') or {}
        req = set(resolved.get('required') or [])
        out: dict[str, Any] = {}
        for k, v in props.items():
            if not isinstance(v, dict):
                continue
            if k in req or depth == 0:
                out[k] = _skeleton_for_node(schema, v, depth=depth + 1, max_depth=max_depth)
        return out
    if ntype == 'array' and isinstance(resolved.get('items'), dict):
        if depth >= max_depth:
            return []
        return [_skeleton_for_node(schema, resolved['items'], depth=depth + 1, max_depth=max_depth)]
    if ntype == 'boolean':
        return False
    if ntype in ('number', 'integer'):
        return 0.0
    if 'oneOf' in resolved and isinstance(resolved['oneOf'], list) and resolved['oneOf']:
        first = resolved['oneOf'][0]
        if isinstance(first, dict):
            return _skeleton_for_node(schema, first, depth=depth, max_depth=max_depth)
    return f'<{ntype or "value"}>'


def build_record_skeleton(name: str = _DEFAULT_SCHEMA_NAME) -> dict[str, Any]:
    """Build a minimal record skeleton dynamically from ``every_eval_ever/schemas/<name>``."""
    schema = schema_json(name)
    skeleton = _skeleton_for_node(schema, schema, depth=0, max_depth=3)
    if not isinstance(skeleton, dict):
        return {}
    out = copy.deepcopy(skeleton)
    out['schema_version'] = get_schema_version()
    return out
