"""Schema-2 launch facts and runtime premises for program-split L1.

Access/effect completeness and physical feasibility belong to the backend.
Roles describe only values consumed by these checks; unrelated arguments need
no roles. This module never selects an alternative kernel or changes its work.
"""
import os
from pathlib import Path

INT32_MAX = (1 << 31) - 1
INT64_MAX = (1 << 63) - 1
SCHEMA_VERSION = 2
SPLIT_KIND = "split_mix_half_grid"
# Runtime predicate identities, independent of internal recognizer names.
REQUIRED_ROLES = {
    "fixed_programs": (),
    "persistent_tiles": ("logical_programs", "persistent_steps", "row_tasks", "stride"),
    "tiles_2d": ("rows", "cols", "stride"),
    "flat_tiles": ("size", ),
    "program_tiles": ("input_strides", ),
    "program_loop_tiles": ("input_strides", ),
    "metadata_bounded_tiles": ("input_stride", "stride", "matrix_stride", "offsets"),
}
POINTER_BITS = {"*fp16": 16, "*bf16": 16, "*fp32": 32, "*fp64": 64, "*i8": 8, "*i16": 16, "*i32": 32, "*i64": 64}


def _require(condition, message="invalid runtime program-split contract"):
    if not condition:
        raise RuntimeError(message)


def _validate_tile(tile):
    _require(isinstance(tile, dict) and set(tile) == {"rows", "cols", "element_bits"},
             "L1 staging tile requires rows, cols and element_bits")
    # Dimensions bound the emitted index arithmetic.
    _require(all(type(tile[k]) is int and 0 < tile[k] <= INT32_MAX for k in ("rows", "cols")),
             "L1 staging tile dimensions must be positive i32 values")
    _require(type(tile["element_bits"]) is int and tile["element_bits"] in POINTER_BITS.values(),
             "unsupported L1 staging tile element width")


def validate_runtime_contract(contract):
    _require(isinstance(contract, dict) and set(contract) == {"launch", "guard"},
             "L1 staging runtime contract requires launch and guard fields")
    launch, guard = contract["launch"], contract["guard"]
    _require(isinstance(launch, dict) and isinstance(guard, dict), "L1 staging launch and guard must be objects")
    kind = guard.get("kind")
    _require(isinstance(kind, str) and kind in REQUIRED_ROLES, "invalid or missing L1 staging guard kind")
    expected_guard = {"kind", "tile", "tile_mode", "roles"}
    if "input_tiles" in guard:
        # Per-input geometry is only meaningful for resident-program kinds,
        # whose selected payloads are enumerated per input role.
        _require(kind in ("program_tiles", "program_loop_tiles"),
                 f"L1 staging guard {kind} cannot describe per-input tiles")
        expected_guard.add("input_tiles")
    _require(set(guard) == expected_guard, f"invalid fields for L1 staging guard {kind}")
    _require(guard["tile_mode"] in ("full", "partial"), "invalid L1 staging tile mode")
    tile = guard["tile"]
    _validate_tile(tile)
    input_tiles = None
    if "input_tiles" in guard:
        input_tiles = guard["input_tiles"]
        # Nonemptiness is a contract fact, not an indexing convenience:
        # reject a missing/empty list before any element access.
        _require(isinstance(input_tiles, list) and input_tiles, "L1 staging input_tiles must be a nonempty list")
        for entry in input_tiles:
            _validate_tile(entry)
        _require(tile == input_tiles[0], "L1 staging representative tile must match the first input tile")
    mode = launch.get("distribution")
    if mode in ("fixed", "half_grid", "adjacent", "resident_pairs", "resident_adjacent"):
        raise RuntimeError("obsolete L1 staging distribution; rebuild the kernel with the matching compiler pair")
    resident = kind in ("flat_tiles", "program_tiles", "program_loop_tiles", "metadata_bounded_tiles")
    expected_mode = "resident_adaptive" if resident else "adaptive"
    _require(mode == expected_mode, f"L1 staging guard {kind} requires distribution {expected_mode}")
    fields = {"distribution", "allow_odd_grid"}
    if resident:
        fields.add("resident_stride")
    if kind == "fixed_programs":
        fields.add("logical_programs")
    if kind in ("program_tiles", "program_loop_tiles"):
        fields.add("logical_grid")
    if kind == "program_loop_tiles":
        fields.update(("ordinary_vector_stride", "paired_domains", "ancestor_domain"))
    _require(set(launch) == fields, f"invalid launch fields for L1 staging guard {kind}")
    if "logical_grid" in fields:
        _require(launch["logical_grid"] == "xyz", "L1 staging programs require an XYZ logical grid")
    _require(type(launch["allow_odd_grid"]) is bool
             and launch["allow_odd_grid"] == (kind in ("flat_tiles", "program_tiles")),
             f"invalid odd-grid policy for L1 staging guard {kind}")
    if kind == "fixed_programs":
        n = launch["logical_programs"]
        _require(type(n) is int and 0 < n <= INT32_MAX and n % 2 == 0, "invalid fixed L1 logical grid size")
    if resident:
        n = launch["resident_stride"]
        _require(type(n) is int and 0 < n <= INT32_MAX // 2, "invalid L1 resident stride")
    if kind == "program_loop_tiles":
        _require(type(launch["paired_domains"]) is bool and type(launch["ancestor_domain"]) is bool
                 and not (launch["paired_domains"] and launch["ancestor_domain"]),
                 "invalid L1 program-loop domain flags")
        _require(type(launch["ordinary_vector_stride"]) is int
                 and launch["ordinary_vector_stride"] == 2 * launch["resident_stride"],
                 "L1 program-loop vector stride must be twice its resident stride")
    if kind == "persistent_tiles":
        _require(guard["tile_mode"] == "full")
    if kind == "flat_tiles":
        _require(tile["rows"] == 1 and guard["tile_mode"] == "partial")
    if kind == "metadata_bounded_tiles":
        _require(guard["tile_mode"] == "partial")
    roles = guard["roles"]
    _require(isinstance(roles, dict) and set(roles) == {"inputs", "output"} | set(REQUIRED_ROLES[kind]),
             f"invalid argument roles for L1 staging guard {kind}")
    _require(isinstance(roles["inputs"], list) and bool(roles["inputs"]),
             "L1 staging requires at least one input pointer role")
    if kind in ("program_tiles", "program_loop_tiles"):
        _require(guard["tile_mode"] == "partial" and isinstance(roles["input_strides"], list)
                 and len(roles["input_strides"]) == len(roles["inputs"]))
    named = _named_roles(roles)
    pointers = []
    for name, role in named:
        _require(isinstance(role, dict))
        # Exactly one source; never give arg/const precedence.
        _require(
            set(role) in ({"arg", "type"}, {"const", "type"})
            or kind == "persistent_tiles" and set(role) == {"grid", "type"})
        pointer = name in ("input", "output", "offsets")
        if pointer:
            _require("arg" in role and isinstance(role["type"], str) and role["type"] in POINTER_BITS)
            pointers.append(role["arg"])
        else:
            _require(role["type"] == "i32")
        if "arg" in role:
            _require(type(role["arg"]) is int and 2 <= role["arg"] <= INT32_MAX)
        elif "grid" in role:
            _require(not pointer and role["grid"] in ("x", "y", "z"))
        else:
            _require(type(role["const"]) is int and -(1 << 31) <= role["const"] <= INT32_MAX)
    if kind == "persistent_tiles":
        stride = roles["stride"]
        _require(set(stride) == {"const", "type"} and stride["const"] > 0 and stride["const"] % tile["cols"] == 0)
    _require(len(set(pointers)) == len(pointers), "overlapping program-split pointer roles")
    if input_tiles is not None:
        _require(len(input_tiles) == len(roles["inputs"]))
    payloads = roles["inputs"] + ([] if kind in ("program_tiles", "program_loop_tiles") else [roles["output"]])
    if input_tiles is not None:
        _require(all(POINTER_BITS[r["type"]] == entry["element_bits"]
                     for r, entry in zip(roles["inputs"], input_tiles)))
    else:
        _require(
            len({r["type"]
                 for r in payloads}) == 1 and all(POINTER_BITS[r["type"]] == tile["element_bits"] for r in payloads))


def _named_roles(roles):
    return ([("input", r) for r in roles["inputs"]] + [(f"input_stride_{i}", r)
                                                       for i, r in enumerate(roles.get("input_strides", []))] +
            [(k, v) for k, v in roles.items() if k not in ("inputs", "input_strides")])


def validate_profitability(facts):
    """Validate reporting facts; the backend alone decides whether to retry.

    This module participates in triton_key, so changing this policy invalidates
    previously cached kernels, including binaries compiled without the filter.
    """
    import math
    _require(isinstance(facts, dict), "missing L1 staging profitability facts")
    version = facts.get("version")
    required = {"version", "threshold", "decision", "reason", "inputs", "compute_score"}
    if version == 3:
        required.add("model")
    _require(
        set(facts) - {"candidate"} == required, "missing or invalid L1 staging profitability facts; rebuild compiler")
    if "candidate" in facts:
        from .l1_scoring import validate_candidate_score
        validate_candidate_score(facts["candidate"])
    score = facts["compute_score"]
    _require(
        type(version) is int and version in (2, 3) and type(facts["threshold"]) is int and facts["threshold"] == 40
        and type(facts["inputs"]) is int and facts["inputs"] >= 0 and isinstance(facts["reason"], str)
        and (score is None or type(score) in (int, float) and math.isfinite(score) and score >= 0),
        "invalid L1 staging profitability facts")
    if version == 3:
        _require(facts["model"] in ("selected_allocation_v2", "programmed_gm_l1_v1"),
                 "unsupported L1 staging score model")
        if facts["model"] == "programmed_gm_l1_v1":
            candidate = facts.get("candidate", {})
            _require(
                score is not None and "static_transfer_score" in candidate
                and score == candidate["static_transfer_score"], "static transfer decision lacks exact compiler facts")
    decision = "unknown" if score is None else "filtered" if score < 40 else "passed"
    if facts["reason"] == "at_most_one_work_tile_per_aiv":
        from .l1_scoring import static_one_tile
        _require(static_one_tile(facts.get("candidate", {})), "unproved static one-tile decision")
        decision = "filtered"
    _require(facts["decision"] == decision, "inconsistent L1 staging profitability decision")


def validate_compile_result(result, metadata, *, require_profitability=False):
    _require(isinstance(result, dict))
    if type(result.get("schema_version")) is not int or result["schema_version"] != SCHEMA_VERSION:
        raise RuntimeError("unsupported program-split result schema; recompile kernel")
    profitability = result.get("profitability")
    if require_profitability or "profitability" in result:
        validate_profitability(profitability)
        _require(
            result.get("kind") != SPLIT_KIND or profitability["decision"] != "filtered",
            "filtered L1 staging candidate produced a split binary")
        result = {k: v for k, v in result.items() if k != "profitability"}
    if "runtime_dispatch" in result:
        from .l1_dispatch import validate_descriptor
        _require(result.get("kind") == SPLIT_KIND, "runtime dispatch without L1 binary")
        validate_descriptor(result["runtime_dispatch"], (profitability or {}).get("candidate"))
        result = {k: v for k, v in result.items() if k != "runtime_dispatch"}
    if "compile_options" in result:
        options = result["compile_options"]
        flags = {"enable_vf_fusion", "disable_vf_reachable_check", "enable_auto_multi_buffer"}
        _require(
            isinstance(options, dict) and set(options) == flags | {"hfusion_max_buffer_count_tuning"}
            and all(type(options[k]) is bool for k in flags)
            and type(options["hfusion_max_buffer_count_tuning"]) is int, "invalid program-split compile options")
        result = {k: v for k, v in result.items() if k != "compile_options"}
    if result.get("kind") == "ordinary":
        _require(set(result) == {"schema_version", "kind", "reason"} and isinstance(result["reason"], str))
        return
    _require(set(result) == {"schema_version", "kind", "target", "launch", "guard"})
    _require(
        result["kind"] == SPLIT_KIND and result["target"] == metadata["target"].arch and metadata["mix_mode"] == "aiv"
        and metadata.get("coalesce_factor", 1) == 1, "program-split result does not match the compiled kernel")
    _require(
        not metadata.get("program_grid_mapping_applied") and metadata.get("program_grid_transforms") is None
        and metadata.get("block_batching") is None,
        "accepted L1 staging split and block batching or program-grid transforms require different launch contracts")
    validate_runtime_contract({k: result[k] for k in ("launch", "guard")})


def validate_launch_metadata(metadata, coalesce_factor):
    kind = getattr(metadata, "l1_program_split_kind", "ordinary")
    _require(kind in ("ordinary", SPLIT_KIND), "invalid program-split launch kind")
    schema = getattr(metadata, "l1_program_split_schema", None)
    if schema is not None or kind == SPLIT_KIND:
        _require(
            type(schema) is int and schema == SCHEMA_VERSION,
            "incompatible cached program-split metadata; recompile kernel")
    contract = getattr(metadata, "l1_program_split_runtime_contract", None)
    if kind == "ordinary":
        _require(contract is None, "runtime contract without accepted MIX binary")
        return
    _require(coalesce_factor == 1, "program-split cannot coalesce logical blocks")
    _require(
        not any(
            getattr(metadata, "l1_program_split_" + k, None) is not None
            for k in ("logical_programs", "physical_programs", "persistent_steps", "row_tasks")),
        "conflicting program-split launch metadata")
    validate_runtime_contract(contract)
    return contract


def bind_adaptive_capacity(expected, *, c_return="return;"):
    """Verify the host stub's capacity on the submitting thread before dispatch."""
    _require(type(expected) is int and 0 < expected <= INT32_MAX, "invalid physical MIX core limit")
    # The regular device-property reader has already validated the counts.
    # Standalone C consumers have no Python Unicode normalization at submission.
    limit = os.environ.get("NPU_DEVICE_LIMIT")
    if limit is not None and not all(c in "0123456789, \t\n\v\f\r" for c in limit):
        raise ValueError("adaptive launchers require ASCII digits and whitespace in NPU_DEVICE_LIMIT")
    definition = r"""
static bool valid_adaptive_mix_capacity(int expected) {
  int32_t device;
  if (aclrtGetDevice(&device) != ACL_SUCCESS) return false;
  // Hardware properties are immutable per device. NPU_DEVICE_LIMIT is process
  // state and must be read on every submission, including exported C calls.
  static thread_local int32_t last_device = -1;
  static thread_local int64_t cubes = 0, vectors = 0;
  if (last_device != device) {
    int64_t c, v;
    if (aclrtGetDeviceInfo(device, ACL_DEV_ATTR_CUBE_CORE_NUM, &c) != ACL_SUCCESS ||
        aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &v) != ACL_SUCCESS ||
        c <= 0 || v <= 0 || c > INT32_MAX || v > INT32_MAX) return false;
    cubes = c;
    vectors = v;
    last_device = device;
  }
  const char *limits = std::getenv("NPU_DEVICE_LIMIT");
  if (!limits) return std::min(cubes, vectors / 2) == expected;
  auto spaces = [&] {
    while (*limits == ' ' || (*limits >= '\t' && *limits <= '\r')) ++limits;
  };
  auto count = [&](int64_t maximum) -> int64_t {
    if (*limits < '0' || *limits > '9') return 0;
    char *end;
    unsigned long value = std::strtoul(limits, &end, 10);
    limits = end;
    return value <= static_cast<unsigned long>(maximum) ? value : 0;
  };
  spaces();
  int64_t c = count(cubes);
  while (*limits == ' ') ++limits;
  if (!c || *limits != ',') return false;
  ++limits;
  while (*limits == ' ') ++limits;
  int64_t v = count(vectors);
  spaces();
  return v && !*limits && c * vectors == v * cubes && std::min(c, v / 2) == expected;
}
"""
    message = "L1 staging launcher capacity differs from the effective device limit; regenerate the launcher for this device and NPU_DEVICE_LIMIT"
    check = f"if (!valid_adaptive_mix_capacity({expected}))"
    return (definition, f'{check} {{ PyErr_SetString(PyExc_ValueError, "{message}"); return NULL; }}\n',
            f'{check} {{ fprintf(stderr, "Error: {message}\\n"); {c_return} }}\n')


def _bind_roles(contract, constants, signature):
    # Backend positions refer to the specialized ABI, not source parameters.
    # ast_to_ttir removes specialization constants before assigning arguments;
    # the driver's exported-C kernel_args array uses this same compact order.
    # ASTSource uses tuple paths for constexpr keys. The flattened
    # launcher signature explicitly labels those arguments as constexpr.
    args = [(i, ty)
            for i, ty in signature.items()
            if ty != "constexpr" and i not in constants and (i, ) not in constants]
    roles = contract["guard"]["roles"]
    values, indices = {}, {}
    for name, role in _named_roles(roles):
        if "const" in role:
            values[name] = str(role["const"])
            continue
        if "grid" in role:
            values[name] = "grid" + role["grid"].upper()
            continue
        index = role["arg"] - 2  # TTAdapter hidden pointers are not public args.
        # Triton maps torch.bool to u1; TTAdapter's LoadConverter stores
        # both i1 spellings as byte i8
        # (was_bool_to_int8 preserves their logical conversion on AIV). Match
        # that established storage ABI only; equal-width unrelated dtypes do
        # not become interchangeable pointer roles.
        storage_type = "*i8" if index < len(args) and args[index][1] in ("*i1", "*u1") else (
            args[index][1] if index < len(args) else None)
        _require(index < len(args) and storage_type == role["type"], "program-split role does not match signature")
        if not role["type"].startswith("*"):
            indices[name] = index
            values[name] = f"_arg{args[index][0]}"
    return args, values, indices


def _emit_checks(predicate, function, names, args, values, indices, message, *, diagnostic_role=None,
                 c_return="return;"):
    def diagnostic(bindings):
        if diagnostic_role is None:
            return f'"{message}"'
        return f'(gridX != {bindings[diagnostic_role]} ? "persistent_grid_count_mismatch" : "{message}")'

    call = ', '.join(["gridX", "gridY", "gridZ"] + [values[n] for n in names])
    python = f"""if (!{function}({call})) {{
    PyErr_SetString(PyExc_ValueError, {diagnostic(values)});
    return NULL;
  }}"""
    checks = ''.join(
        f" || !kernel_args[{i}] || arg_sizes[{i}] != sizeof(int32_t)" for i in sorted(set(indices.values())))
    init = []
    c_values = dict(values)
    for name in names:
        if name in indices:
            c_values[name] = f"split_{name}"
            init.append(
                f"int32_t split_{name} = 0; memcpy(&split_{name}, kernel_args[{indices[name]}], sizeof(int32_t));")
    call = ', '.join(["gridX", "gridY", "gridZ"] + [c_values[n] for n in names])
    initialization = '\n  '.join(init)
    c_api = f"""if (num_args != {len(args)} || !kernel_args || !arg_sizes{checks}) {{
    fprintf(stderr, "Error: invalid split MIX arguments\\n");
    {c_return}
  }}
  {initialization}
  if (!{function}({call})) {{
    fprintf(stderr, "Error: %s\\n", {diagnostic(c_values)});
    {c_return}
  }}"""
    return predicate, python, c_api


def _guard_bindings(contract, constants, signature, capacity):
    _require(type(capacity) is int and 0 < capacity <= INT32_MAX, "invalid physical MIX core limit")
    return _bind_roles(contract, constants, signature)


def emit_runtime_guards(contract, constants, signature, max_physical_blocks):
    validate_runtime_contract(contract)
    bindings = _guard_bindings(contract, constants, signature, max_physical_blocks)
    return _emit_runtime_guards(contract, bindings, max_physical_blocks)


def _emit_runtime_guards(contract, bindings, capacity, *, c_return="return;"):
    args, values, indices = bindings
    guard, launch = contract["guard"], contract["launch"]
    kind = guard["kind"]
    rows, cols, bits = (guard["tile"][k] for k in ("rows", "cols", "element_bits"))
    stride = launch.get("resident_stride")
    diagnostic_role = None
    if kind in ("program_tiles", "program_loop_tiles"):
        names = tuple(f"input_stride_{i}" for i in range(len(guard["roles"]["inputs"])))
        function = f"valid_{kind}"
        loop = str(kind == "program_loop_tiles").lower()
        predicate = f"programGrid(gridX, gridY, gridZ, {{{', '.join(names)}}}, {stride}, {capacity}, {loop})"
        label = "Program-loop" if kind == "program_loop_tiles" else "program"
        message = f"split MIX {label} grid/transfer stride violates the runtime contract"
    elif kind == "fixed_programs":
        names = ()
        function = "valid_fixed_program_split"
        predicate = f"fixedGrid(gridX, gridY, gridZ, {launch['logical_programs']}, {capacity})"
        message = "split MIX requires its compiled logical grid"
    elif kind == "persistent_tiles":
        names = ("logical_programs", "persistent_steps", "row_tasks", "stride")
        function = "valid_persistent_tiles"
        compiled_stride = guard["roles"]["stride"]["const"]
        predicate = (f"persistentTiles(gridX, gridY, gridZ, {', '.join(names)}, "
                     f"{compiled_stride}, {rows}, {cols}, {bits // 8}, {capacity})")
        message = "persistent_launch_domain_violation"
        diagnostic_role = "logical_programs"
    elif kind == "tiles_2d":
        names = ("rows", "cols", "stride")
        function = "valid_runtime_program_split"
        partial = str(guard["tile_mode"] == "partial").lower()
        predicate = (f"tiles2D(gridX, gridY, gridZ, rows, cols, stride, "
                     f"{rows}, {cols}, {bits // 8}, {capacity}, {partial})")
        message = "split MIX shape/grid/stride violates the runtime contract or physical core limit"
    elif kind == "metadata_bounded_tiles":
        names = ("input_stride", "stride", "matrix_stride")
        function = "valid_jagged_program_split"
        predicate = (f"jaggedTiles(gridX, gridY, gridZ, input_stride, stride, matrix_stride, "
                     f"{rows}, {cols}, {stride}, {capacity})")
        message = "split MIX jagged shape/grid/stride violates the runtime contract"
    else:
        names = ("size", )
        function = "valid_flat_program_split"
        predicate = f"flatTiles(gridX, gridY, gridZ, size, {cols}, {stride}, {capacity})"
        message = "split MIX flat-tile shape/grid violates the runtime contract"
    parameters = ''.join(f", int64_t {name}" for name in names)
    # The fixed native source is embedded in the launcher artifact. This keeps
    # its bytes in the existing export cache key and needs no installed header
    # search path for the standalone launcher or host tests.
    native = Path(__file__).with_name("launcher_src").joinpath("launcher_l1_guards.h").read_text()
    definition = native + f"""
static bool {function}(int gridX, int gridY, int gridZ{parameters}) {{
  return triton::ascend::l1guard::{predicate};
}}
"""
    return _emit_checks(definition, function, names, args, values, indices, message,
                        diagnostic_role=diagnostic_role, c_return=c_return)


def export_guard_source(metadata, constants, signature, capacity, *, validated_contract=None):
    """Bind the tested launch predicates to a per-kernel native export adapter."""
    from .launcher import expanded_argument_types, ty_to_cpp
    from .l1_c_dispatch import emit

    contract = validated_contract
    if contract is None:
        contract = validate_launch_metadata(metadata, getattr(metadata, "coalesce_factor", 1))
    _require(contract is not None, "missing L1 staging launch contract for export")
    # Roles refer to compact TTAdapter arguments. The C exporter and dispatcher
    # can represent a flat public signature, including specialized constants.
    if getattr(metadata, "l1_dispatch", None) is not None and any(not isinstance(ty, str) or ty.startswith("tensordesc")
                                                                  for ty in signature.values()):
        raise RuntimeError("L1 staging dispatch requires a flat public argument ABI")
    signature = dict(enumerate(expanded_argument_types(signature, constants)))
    bindings = _guard_bindings(contract, (), signature, capacity)
    definition, python_guard, c_guard = _emit_runtime_guards(contract, bindings, capacity, c_return="return false;")
    public, _, indices = bindings
    binding, python_binding, c_binding = bind_adaptive_capacity(capacity, c_return="return false;")
    role_slots = sorted({public[index][0] for index in indices.values()})
    reads = "".join(
        f"int _arg{slot}; if (!read_i32(args[{slot + 9}], _arg{slot})) return nullptr;\n" for slot in role_slots)
    c_check = c_binding + c_guard

    def public_type(ty):
        # ArgLayout::pack consumes the encoded device value for half types.
        return "uint16_t" if ty in ("fp16", "bf16") else ty_to_cpp(ty)

    dual = emit(metadata, (), signature, public_type)
    return f"""
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <acl/acl.h>
using cann_func_handle = void *;
using cann_stream = void *;
{binding}
{definition}
static bool read_i32(PyObject *value, int &out) {{
  auto n = PyLong_AsLongLong(value);
  if (n == -1 && PyErr_Occurred()) return false;
  if (n < INT32_MIN || n > INT32_MAX) {{
    PyErr_SetString(PyExc_OverflowError, "L1 staging launch argument exceeds int32");
    return false;
  }}
  out = static_cast<int>(n);
  return true;
}}
template<bool submit, bool device> static PyObject *split_python(
    PyObject *native, PyObject *const *args, Py_ssize_t count) {{
  if (count != {9 + len(signature)} + (submit ? {int(bool(getattr(metadata, "profile_scratch_size", 0)))} : 0)) {{
    PyErr_SetString(PyExc_TypeError, "invalid L1 staging launch argument count");
    return nullptr;
  }}
  int gridX, gridY, gridZ;
  if (!read_i32(args[0], gridX) || !read_i32(args[1], gridY) || !read_i32(args[2], gridZ)) return nullptr;
  {reads}
  if constexpr (device) {{ {python_binding} }}
  {python_guard}
  if constexpr (submit) return PyObject_Vectorcall(native, args, count, nullptr);
  Py_RETURN_NONE;
}}
static bool split_c(int gridX, int gridY, int gridZ, const void *const *kernel_args,
                    const size_t *arg_sizes, int num_args) {{
  {c_check}
  return true;
}}
{dual}
"""
