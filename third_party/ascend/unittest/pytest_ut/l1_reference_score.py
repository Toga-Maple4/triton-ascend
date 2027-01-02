"""Independent Python reference for device-free native L1 scorer tests."""
from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2] / 'backend'
PACKAGE = '_l1_score_test_backend'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
spec = importlib.util.spec_from_file_location(PACKAGE + '.l1_scoring', ROOT / 'l1_scoring.py')
scoring = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = scoring
spec.loader.exec_module(scoring)


class UnknownScore(ValueError):
    pass


@dataclass
class _Extent:
    axis: object
    # Half-open integer ranges; each value is a * program_id + b.
    pieces: list


def _runtime_expression(e, memo=None):
    memo = {} if memo is None else memo
    if id(e) not in memo:
        memo[id(e)] = e[0] in ('arg', 'grid', 'pid') or any(
            _runtime_expression(child, memo) for child in e[2:] if isinstance(child, list))
    return memo[id(e)]


def _constant(value):
    return _Extent(None, [(0, 1, 0, value)])


def _ranges(value, length):
    return value.pieces if value.axis is not None else [(0, length, 0, value.pieces[0][3])]


def _bounds(e):
    values = [a * i + b for lo, hi, a, b in e.pieces for i in (lo, hi - 1)]
    return min(values), max(values)


def _checked(e, bits):
    lo, hi = _bounds(e)
    if lo < -(1 << (bits - 1)) or hi >= 1 << (bits - 1):
        raise UnknownScore('extent_integer_overflow')
    return e


def _merge(left, right, op, grid):
    axes = {e.axis for e in (left, right) if e.axis is not None}
    if len(axes) > 1:
        raise UnknownScore('nonseparable_extent_axes')
    axis = next(iter(axes), None)
    length = 1 if axis is None else grid[axis]
    result = []
    for l0, l1, a, b in _ranges(left, length):
        for r0, r1, c, d in _ranges(right, length):
            lo, hi = max(l0, r0), min(l1, r1)
            if lo >= hi:
                continue
            if op == 'add':
                result.append((lo, hi, a + c, b + d))
            elif op == 'sub':
                result.append((lo, hi, a - c, b - d))
            elif op == 'mul':
                if a and c:
                    raise UnknownScore('nonlinear_extent_product')
                result.append((lo, hi, a * d + c * b, b * d))
            else:
                # The ordering can change only at the affine intersection.
                cuts = [lo, hi]
                if a != c:
                    crossing = (d - b) // (a - c)
                    cuts += [x for x in (crossing, crossing + 1) if lo < x < hi]
                cuts = sorted(set(cuts))
                for start, end in zip(cuts, cuts[1:]):
                    choose_left = (a * start + b <= c * start + d)
                    if op == 'max':
                        choose_left = not choose_left
                    x, y = (a, b) if choose_left else (c, d)
                    result.append((start, end, x, y))
    return _Extent(axis, result)


def _expression(e, args, grid, memo=None):
    memo = {} if memo is None else memo
    if id(e) in memo:
        return memo[id(e)]
    op, bits = e[:2]
    if op == 'const':
        value = _constant(e[2])
    elif op == 'arg':
        if e[2] not in args or type(args[e[2]]) is not int:
            raise UnknownScore('missing_integer_launch_argument')
        value = _constant(args[e[2]])
    elif op == 'grid':
        value = _constant(grid[e[2]])
    elif op == 'pid':
        value = _Extent(e[2], [(0, grid[e[2]], 1, 0)])
    elif op == 'cast':
        value = _expression(e[2], args, grid, memo)
    else:
        value = _merge(_expression(e[2], args, grid, memo), _expression(e[3], args, grid, memo), op, grid)
    memo[id(e)] = _checked(value, bits)
    return memo[id(e)]


def _floor_sum(n, m, a, b):
    """sum(floor((a*i+b)/m), i=0..n-1), Euclidean O(log m)."""
    answer = 0
    while True:
        qa, a = divmod(a, m)
        qb, b = divmod(b, m)
        answer += qa * n * (n - 1) // 2 + qb * n
        y = a * n + b
        if y < m:
            return answer
        n, b = divmod(y, m)
        m, a = a, m


def _sum(e, element_bytes=None):
    total = 0
    for lo, hi, a, b in e.pieces:
        n = hi - lo
        if element_bytes is None:
            total += a * (lo + hi - 1) * n // 2 + b * n
        else:
            total += 32 * _floor_sum(n, 32, a * element_bytes, (a * lo + b) * element_bytes + 31)
    return total


def _input_total(inp, args, grid):
    rows, cols = (_expression(inp[k], args, grid) for k in ('rows', 'cols'))
    for e, limit in ((rows, inp['row_limit']), (cols, inp['col_limit'])):
        lo, hi = _bounds(e)
        if lo <= 0:
            raise UnknownScore('empty_program_payload_domain')
        if hi > limit:
            raise UnknownScore('extent_exceeds_allocation')
    if rows.axis is not None and rows.axis == cols.axis:
        raise UnknownScore('coupled_row_column_extent')
    axes = {v.axis for v in (rows, cols) if v.axis is not None}
    repeats = math.prod(grid[a] for a in range(3) if a not in axes)
    return _sum(rows) * _sum(cols, inp['element_bits'] // 8) * repeats


def _role(role, args, grid):
    if 'const' in role:
        value = role['const']
    elif 'grid' in role:
        value = grid['xyz'.index(role['grid'])]
    else:
        value = args.get(role['arg'])
    if type(value) is not int or value <= 0 or value > (1 << 31) - 1:
        raise UnknownScore('invalid_launch_extent')
    return value


def _ceil(n, d):
    return (n + d - 1) // d


def _partition_bytes(length, tile, element_bytes):
    full, tail = divmod(length, tile)
    return full * _ceil(tile * element_bytes, 32) * 32 + _ceil(tail * element_bytes, 32) * 32


def evaluate_candidate_score(candidate, arguments=None, logical_grid=None):
    """Evaluate advisory facts. arguments maps original ABI indices to scalars.

    No device access, kernel selection, launch rejection or timing modification.
    Missing runtime values return UNKNOWN. Malformed serialized facts raise.
    """
    scoring.validate_candidate_score(candidate)
    candidate = dict(candidate, geometry=scoring._decode_geometry(candidate))
    result = {
        'version': 1, 'mode': 'advisory', 'reduction_score': candidate.get('reduction_score'), 'transfer_score': None,
        'decision': 'unknown', 'reason': candidate['geometry_reason'], 'useful_tiles': None, 'tiles_per_aiv_max': None,
        'one_tile_decision': 'unknown'
    }
    try:
        if candidate['geometry_reason'] not in ('launch_partition', 'program_extent_expressions'):
            return result
        args = arguments or {}
        if logical_grid is None:
            # Constant Program input extents have a constant average even before
            # launch. Using one point is valid only when no PID/grid occurs.
            g = candidate['geometry']
            if g['kind'] != 'program_tiles' or any(
                    _runtime_expression(inp[key]) for inp in g['inputs'] for key in ('rows', 'cols')):
                raise UnknownScore('launch_dimensions_required')
            grid = [1, 1, 1]
        else:
            grid = list(logical_grid) + [1] * (3 - len(logical_grid))
            if len(grid) != 3 or any(type(x) is not int or x <= 0 or x > (1 << 31) - 1 for x in grid):
                raise UnknownScore('invalid_logical_grid')
        geometry = candidate['geometry']
        contract = geometry['contract']
        kind = geometry['kind']
        guard = contract['guard']
        tile = guard['tile']
        roles = guard['roles']
        count = len(roles['inputs'])
        size = tile['element_bits'] // 8
        if kind != 'program_tiles' and grid[1:] != [1, 1]:
            raise UnknownScore('non_program_grid_must_be_1d')
        if not contract['launch']['allow_odd_grid'] and grid[0] % 2:
            raise UnknownScore('paired_grid_must_be_even')
        if kind == 'program_tiles':
            tiles = math.prod(grid)
            total = sum(_input_total(inp, args, grid) for inp in geometry['inputs'])
        elif kind == 'flat_tiles':
            n = _role(roles['size'], args, grid)
            tiles = _ceil(n, tile['cols'])
            if math.prod(grid) != tiles:
                raise UnknownScore('flat_grid_mismatch')
            total = count * _partition_bytes(n, tile['cols'], size)
        elif kind == 'tiles_2d':
            rows = _role(roles['rows'], args, grid)
            cols = _role(roles['cols'], args, grid)
            tiles = _ceil(rows, tile['rows']) * _ceil(cols, tile['cols'])
            total = count * rows * _partition_bytes(cols, tile['cols'], size)
        else:
            raise UnknownScore('unsupported_payload_domain')
        if not 0 < total <= scoring.I64_MAX or not 0 < tiles <= scoring.I64_MAX:
            raise UnknownScore('transfer_total_overflow')
        result.update(programmed_gm_l1_bytes=total, useful_tiles=tiles, average_gm_l1_bytes=total / tiles,
                      reason=candidate['work_reason'])
        if 'conditional_bf16_work' in candidate:
            result['conditional_bf16_transfer_score'] = candidate['conditional_bf16_work'] * tiles * 1024 / total
            result['conditional_bf16_reason'] = candidate['conditional_bf16_reason']
        work = candidate.get('work')
        if work is not None:
            # Compare the transmitted numeric work exactly at the threshold;
            # a rounded display value must not flip an equality to 'filtered'.
            work_num, work_den = work.as_integer_ratio()
            numerator, denominator = work_num * tiles * 1024, work_den * total
            try:
                score = numerator / denominator
            except OverflowError as error:
                raise UnknownScore('score_overflow') from error
            if not math.isfinite(score):
                raise UnknownScore('score_overflow')
            below = numerator < candidate['threshold'] * denominator
            result.update(transfer_score=score, decision='filtered' if below else 'passed',
                          reason='candidate_score_below_threshold' if below else 'candidate_score_at_least_threshold')
        if logical_grid is not None:
            launch = contract['launch']
            workers = 2 * launch['resident_stride'] if 'resident_stride' in launch else grid[0]
            depth = _ceil(tiles, workers)
            # Rectangular schedules distribute row tiles; columns remain with
            # their row owner, so ceil(total/workers) would understate max depth.
            if kind == 'tiles_2d':
                depth = _ceil(_ceil(rows, tile['rows']), workers) * _ceil(cols, tile['cols'])
            result.update(tiles_per_aiv_max=depth, one_tile_decision='filtered' if depth <= 1 else 'passed')
    except UnknownScore as error:
        result.update(transfer_score=None, decision='unknown', reason=str(error))
    return result
