"""Validate advisory reduction/transfer scoring metadata.

The native scorer owns the launch decision. The facts describe programmed DMA
bytes rather than measured DDR/cache traffic or cycles.
"""
import math

I64_MAX = (1 << 63) - 1


def _require(ok, reason):
    if not ok:
        raise RuntimeError('invalid candidate L1 score: ' + reason)


def _number(x):
    try:
        return type(x) in (int, float) and math.isfinite(x) and x >= 0
    except OverflowError:
        return False


def _validate_expr(e, seen=None):
    seen = set() if seen is None else seen
    if id(e) in seen:
        return
    seen.add(id(e))
    _require(isinstance(e, list) and len(e) >= 3, 'extent expression')
    op, bits = e[:2]
    _require(type(bits) is int and 2 <= bits <= 64, 'integer width')
    if op in ('const', 'arg', 'grid', 'pid'):
        _require(len(e) == 3 and type(e[2]) is int, 'integer source')
        if op == 'arg':
            _require(e[2] >= 2, 'public argument')
        if op in ('grid', 'pid'):
            _require(0 <= e[2] < 3, 'axis')
    else:
        _require(op in ('cast', 'add', 'sub', 'mul', 'min', 'max') and len(e) == (3 if op == 'cast' else 4),
                 'integer operation')
        for child in e[2:]:
            _validate_expr(child, seen)


def validate_candidate_score(c):
    required = {
        'version', 'mode', 'threshold', 'work_reason', 'allocated_bytes', 'geometry_reason', 'geometry', 'bf16_policy'
    }
    _require(
        isinstance(c, dict) and required <= c.keys() and set(c) <= required | {
            'work', 'reduction_score', 'conditional_bf16_work', 'conditional_bf16_reason',
            'static_gm_l1_bytes_per_tile', 'static_transfer_score'
        }, 'fields')
    _require(c['version'] in (1, 2) and type(c['version']) is int and c['mode'] == 'advisory' and c['threshold'] == 40,
             'version/policy')
    _require(c['bf16_policy'] == 'explicit_lowering_only', 'BF16 policy')
    _require(all(isinstance(c[k], str) for k in ('work_reason', 'geometry_reason')), 'reasons')
    _require(_number(c['allocated_bytes']), 'allocation bytes')
    _require(('work' in c) == ('reduction_score' in c), 'work/score presence')
    if 'work' in c:
        _require(_number(c['work']) and _number(c['reduction_score']) and c['allocated_bytes'] > 0, 'work')
        _require(
            math.isclose(c['reduction_score'], c['work'] * 1024 / c['allocated_bytes'], rel_tol=1e-12, abs_tol=1e-12),
            'work normalization')
    _require(('conditional_bf16_work' in c) == ('conditional_bf16_reason' in c), 'conditional BF16 fields')
    if 'conditional_bf16_work' in c:
        _require(
            'work' not in c and _number(c['conditional_bf16_work'])
            and c['conditional_bf16_reason'] == 'requires_verified_fp32_promotion_lowering',
            'conditional BF16 evidence')
    if 'static_gm_l1_bytes_per_tile' in c:
        _require(
            type(c['static_gm_l1_bytes_per_tile']) is int and 0 < c['static_gm_l1_bytes_per_tile'] <= I64_MAX,
            'static transfer bytes')
    if 'static_transfer_score' in c:
        _require(
            'work' in c and 'static_gm_l1_bytes_per_tile' in c and _number(c['static_transfer_score'])
            and math.isclose(c['static_transfer_score'], c['work'] * 1024 / c['static_gm_l1_bytes_per_tile'],
                             rel_tol=1e-12, abs_tol=1e-12), 'static transfer score')
    g = c['geometry']
    _require(isinstance(g, dict), 'geometry')
    if not g:
        _require('static_gm_l1_bytes_per_tile' not in c and 'static_transfer_score' not in c, 'static geometry missing')
        _require(c['geometry_reason'] not in ('launch_partition', 'program_extent_expressions'),
                 'missing proved geometry')
        return
    _require({'kind', 'contract'} <= g.keys()
             and set(g) <= {'kind', 'contract', 'inputs', 'nodes', 'fixed_work_domain'}, 'geometry fields')
    # Reuse the established launch-contract validator at the decode boundary.
    from .l1_launch_contract import POINTER_BITS, validate_runtime_contract
    validate_runtime_contract(g['contract'])
    _require(g['kind'] == g['contract']['guard']['kind'], 'geometry kind')
    if 'fixed_work_domain' in g:
        domain = g['fixed_work_domain']
        _require(
            g['kind'] == 'fixed_programs' and isinstance(domain, dict)
            and set(domain) == {'persistent_steps', 'row_tasks', 'stride'}
            and all(type(v) is int and 0 < v <= (1 << 31) - 1 for v in domain.values())
            and domain['stride'] % g['contract']['guard']['tile']['cols'] == 0, 'fixed work domain')
    if c['geometry_reason'] == 'launch_partition':
        _require(g['kind'] in ('flat_tiles', 'tiles_2d'), 'partition kind')
    if c['geometry_reason'] == 'program_extent_expressions':
        _require(g['kind'] == 'program_tiles' and 'inputs' in g, 'program geometry')
    g = _decode_geometry(c)
    if 'inputs' in g:
        _require(isinstance(g['inputs'], list), 'inputs')
        for inp in g['inputs']:
            _require(
                isinstance(inp, dict) and set(inp) == {'rows', 'cols', 'row_limit', 'col_limit', 'element_bits'},
                'input fields')
            for key in ('row_limit', 'col_limit'):
                _require(type(inp[key]) is int and 0 < inp[key] <= I64_MAX, 'tile bound')
            _require(type(inp['element_bits']) is int and inp['element_bits'] in (8, 16, 32, 64), 'element width')
            _validate_expr(inp['rows'])
            _validate_expr(inp['cols'])
        if c['geometry_reason'] == 'program_extent_expressions':
            _require(len(g['inputs']) == len(g['contract']['guard']['roles']['inputs']) > 0, 'input census')
            for inp, role in zip(g['inputs'], g['contract']['guard']['roles']['inputs']):
                _require(inp['element_bits'] == POINTER_BITS[role['type']], 'input element width')

    if 'static_gm_l1_bytes_per_tile' in c or 'static_transfer_score' in c:
        _require(
            c['geometry_reason'] == 'program_extent_expressions' and g['kind'] == 'program_tiles'
            and bool(g.get('inputs')), 'static geometry')
        total = 0
        for inp in g['inputs']:
            for dim, limit in (('rows', 'row_limit'), ('cols', 'col_limit')):
                e = inp[dim]
                _require(e[0] == 'const' and 0 < e[2] <= inp[limit] and e[2] < 1 << (e[1] - 1), 'static extent')
            total += inp['rows'][2] * ((inp['cols'][2] * (inp['element_bits'] // 8) + 31) // 32 * 32)
        _require(total <= I64_MAX and total == c['static_gm_l1_bytes_per_tile'], 'static geometry byte total')


def static_one_tile(candidate):
    """Prove depth without assuming a launch grid or inventing argument ranges."""
    g = candidate.get('geometry', {})
    if g.get('kind') == 'fixed_programs' and 'fixed_work_domain' in g:
        d = g['fixed_work_domain']
        n = g['contract']['launch']['logical_programs']
        maximum = min(d['persistent_steps'],
                      ((d['row_tasks'] + n - 1) // n) * (d['stride'] // g['contract']['guard']['tile']['cols']))
        return maximum <= 1
    return False


def _decode_geometry(c):
    """Rebuild shared references once, never expand the serialized DAG to a tree."""
    g = c['geometry']
    if 'inputs' not in g or c['version'] == 1:
        _require('nodes' not in g, 'unexpected node table')
        return g
    nodes = g.get('nodes')
    _require(isinstance(nodes, list), 'extent node table')
    decoded = []
    leaves = ('const', 'arg', 'grid', 'pid')
    for node in nodes:
        _require(isinstance(node, list) and len(node) >= 3, 'extent node')
        op = node[0]
        if op in leaves:
            value = node
        else:
            _require(op in ('cast', 'add', 'sub', 'mul', 'min', 'max') and len(node) == (3 if op == 'cast' else 4),
                     'extent node operation')
            _require(all(type(i) is int and 0 <= i < len(decoded) for i in node[2:]),
                     'extent operand must precede user')
            value = node[:2] + [decoded[i] for i in node[2:]]
        # Children were already validated; check this node without revisiting them.
        _validate_expr(value, {id(x) for x in value[2:] if isinstance(x, list)})
        decoded.append(value)
    inputs = []
    for inp in g['inputs']:
        _require(
            isinstance(inp, dict)
            and all(type(inp.get(k)) is int and 0 <= inp[k] < len(decoded) for k in ('rows', 'cols')), 'extent root')
        inputs.append(dict(inp, rows=decoded[inp['rows']], cols=decoded[inp['cols']]))
    return dict(g, inputs=inputs)
