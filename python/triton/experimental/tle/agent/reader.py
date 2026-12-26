"""Export a single verified, canonical FlagTree module as a portable SSA graph.

SSA identity, block membership, types, regions and edges come from libtriton.
The pinned Python API lacks integer/dense attribute getters. For those attributes
alone, use the same module's debug-free printer and validate the per-op counts.
No SSA name or kernel name controls lowering.
"""

from collections import Counter, defaultdict, deque
import hashlib
import re
import struct


class Unsupported(ValueError):
    """The strict importer cannot prove a property required by this subset."""


def require(ok, detail):
    if not ok:
        raise Unsupported(detail)


def _constant(value, ty, line):
    if value in ("true", "false"):
        return value == "true"
    if re.fullmatch(r"0x[\da-fA-F]+", value):
        # A hex float is a bit pattern. Keep infinities and NaN payloads
        # as strings for portable JSON; lower them with a typed bitcast.
        dtype = re.search(r"(bf16|f16|f32|f64)>?$", ty)
        require(dtype is not None, f"line {line}: untyped hex float")
        bits = int(value, 16)
        width = int(dtype[1][-2:])
        require(bits < 2**width, f"line {line}: overflowing float literal")
        if dtype[1] == "bf16":
            bits <<= 16
            width = 32
        data = bits.to_bytes(width // 8, "big")
        result = struct.unpack({16: ">e", 32: ">f", 64: ">d"}[width], data)[0]
        if not (-float("inf") < result < float("inf")):
            return {"bits": bits, "width": width}
        return result
    require(re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", value), f"line {line}: unsupported constant")
    return float(value) if any(c in value for c in ".eE") else int(value)


# Triton-mangled helper names include literal tuple syntax. MLIR prints
# such names as quoted symbols. Never treat the symbol as source code.
_SYMBOL = r'(?:"([^"\\]+)"|([\w$.\-]+))'

# Input arity excludes destination tensors. These are the only named
# operations whose source ABI and vector scratch contract we implement.
_SORT_ABI = {"sort_1d_pack": (6, 1), "unpack_sort": (2, 2), "merge_exhaust_sort4": (10, 2)}


def _custom(text, line):
    # Strictly recognize FlagTree's built-in vector registration. Never load
    # bitcode, resolve an arbitrary path or dispatch on a user kernel name.
    match = re.fullmatch(
        r'hivm\.hir\.custom \{arg_attrs = \[((?:\{\}, )*\{\})\], bitcode = '
        r'"([^"]*/triton/experimental/tle/language/dsa/ascend/custom_ops/custom_ops\.bc)", '
        r'extra_buffers_sizes = \[0\], extra_buffers_types = \[f16\], '
        r'hivm\.pipe = #hivm\.pipe<PIPE_V>, hivm\.tcore_type = #hivm\.tcore_type<VECTOR>, '
        r'hivm\.vf_mode = #hivm\.vf_mode<SIMD>, symbol = "custom_(\w+)_float"\} '
        r'"(\w+)" ins\([^)]+\) outs\([^)]+\) -> [^{}]+', text)
    require(match and match[3] == match[4] and match[3] in _SORT_ABI, f"line {line}: unknown custom ABI")
    kind = match[3]
    inputs, _ = _SORT_ABI[kind]
    require(match[1].count("{}") == inputs + 1, f"line {line}: custom argument attributes")
    return dict(kind=kind, inputs=inputs)


def _project(text):
    attrs = defaultdict(deque)
    regions = []
    layouts = set()
    smem = False
    for line_num, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("#"):
            if s == "#smem = #ttg.shared_memory":
                require(not smem, "duplicate shared address space")
                smem = True
                continue
            layout = re.fullmatch(r"(#shared\d*) = #ttg\.(?:swizzled_shared|nvmma_shared)<\{[^{}]+\}>", s)
            require(layout and layout[1] not in layouts, f"line {line_num}: unrecognized memory layout")
            layouts.add(layout[1])
            continue
        if s.startswith("}") and regions and len(line) - len(line.lstrip()) == regions[-1][0]:
            _, region, params = regions.pop()
            if s.startswith("} {") and region in ("scf.for", "scope.scope"):
                tail = s[3:].split("}")[0]
                for attr in tail.split(", "):
                    stages = re.fullmatch(r"tt\.(num_stages|loop_unroll_factor) = (\d+) : i32", attr)
                    core = re.fullmatch(r"hivm\.tcore_type = #hivm\.tcore_type<(\w+)>", attr)
                    if stages:
                        params[stages[1]] = int(stages[2])
                    elif core:
                        params["core"] = core[1]
                    else:
                        require(attr == "noinline", f"line {line_num}: unrecognized region attribute {attr}")
        if not s or s.startswith(("module ", "tt.func ", "^", "}")):
            continue
        if s.startswith("%"):
            s = s.partition(" = ")[2]
        name = re.split(r"[ (\[]", s, maxsplit=1)[0].strip('"')
        a = {}
        hints = re.search(r"\{(tt\.(?:contiguity|divisibility|constancy) = [^{}]+)\}", s)
        if hints:
            entries = re.findall(r"tt\.(contiguity|divisibility|constancy) = dense<([\d,\[\] ]+)> : tensor<(\d+)xi32>",
                                 hints[1])
            rendered = ", ".join(f"tt.{k} = dense<{v}> : tensor<{n}xi32>" for k, v, n in entries)
            require(entries and rendered == hints[1], f"line {line_num}: invalid alignment hints")
            a["hints"] = {k: dict(dense=v, rank=int(n)) for k, v, n in entries}
            s = s.replace(hints[0], "")
        if name == "arith.constant":
            value = s[len(name):].strip().partition(" : ")[0]
            if value.startswith("dense<") and value.endswith(">"):
                value = value[6:-1]
            a["value"] = _constant(value, s.partition(" : ")[2], line_num)
        elif name == "hivm.hir.custom":
            a = _custom(s, line_num)
        elif name == "tt.assert":
            match = re.fullmatch(r'tt\.assert %[\w.]+, "((?:[^"\\]|\\.)*)" : (?:i1|tensor<[^>]+>)', s)
            require(match, f"line {line_num}: unsupported assertion syntax")
            a["message"] = match[1]
        elif name == "tt.elementwise_inline_asm":
            # An empty, pure, single tied register carries only a bit pattern.
            # Real inline assembly, multiple lanes and untied outputs are ISA-specific.
            asm = 'tt.elementwise_inline_asm "" {constraints = "=v,0", packed_element = 1 : i32, pure = true} '
            # Recognize only the unconditional FlagGems uniform trap idiom.
            # Do not execute or forward PTX to BiSheng.
            trap = ('tt.elementwise_inline_asm "{ .reg .pred p; setp.ne.b32 p, $1, 0; @p trap; mov.u32 $0, 0; }" '
                    '{constraints = "=r,r", packed_element = 1 : i32, pure = false} ')
            if s.startswith(trap):
                require(re.fullmatch(r"%[\w.]+ : i32 -> i32", s[len(trap):]), "expected a scalar trap")
                a["trap_if"] = True
            else:
                require(s.startswith(asm), f"line {line_num}: target-specific assembly")
                a["tied_register"] = True
        elif name == "annotation.mark":
            hint = re.fullmatch(r"annotation\.mark %[\w.]+ \{(dot_pad_only_k|hivm\.multi_buffer = (\d+) : i32)\} : .+",
                                s)
            require(hint is not None, f"line {line_num}: unsupported accelerator annotation")
            if hint[2] is None:
                a["dot_pad_only_k"] = True
            else:
                require(int(hint[2]) > 0, "invalid multibuffer count")
                a["multi_buffer"] = int(hint[2])
        elif name in ("tile.load", "tile.store") and "!tv.tensor_view<" in s:
            field = "dst_space" if name == "tile.load" else "src_space"
            if "{" in s or "}" in s:
                require(
                    s.count("{") == s.count("}") == 1 and "{" + field + " = 5 : i64}" in s,
                    f"line {line_num}: unsupported TensorView memory space or attributes")
            a["space"] = "ub"
        elif name == "tile.to_tensor" and "{" in s:
            # 3.5.x annotates the view that a destination-style custom op
            # may update in place. packed.custom rebinds the original slot.
            require(re.fullmatch(r"tile\.to_tensor %[\w.]+ \{writable\} : [^{}]+", s),
                    f"line {line_num}: unknown to_tensor attributes")
            a["writable"] = True
        elif name == "tile.copy" and "{" in s:
            require(s.count("{") == 1 and "{inter_no_alias = true}" in s, f"line {line_num}: unknown DMA attributes")
            a["inter_no_alias"] = True
        elif name == "tt.clampf":
            mode = re.search(r"propagateNan = (none|all)\b", s)
            require(mode, f"line {line_num}: expected clamp NaN semantics")
            a["nan"] = mode[1]
        elif name == "tt.extern_elementwise":
            symbol = "__tle_agent_local_add_relaxed_i32"
            if ('{libname = "", libpath = "", pure = false, symbol = "' + symbol + '"}') in s:
                a["local_add"] = symbol
            else:
                ext = re.search(r'\{libname = "", libpath = "", pure = true, symbol = "([A-Za-z_]\w*)"\}', s)
                require(ext, f"line {line_num}: expected pure built-in external math")
                a["symbol"] = ext[1]
        elif name in ("scf.for", "scf.if", "scf.while", "scf.condition", "scf.yield"):
            if s == "scf.yield":
                continue  # empty terminators can also be explicit in scf.while
            require("attributes" not in s and "{" not in s.rstrip("{"), "unrecognized SCF attribute")
        elif name == "tt.map_elementwise":
            pack = re.search(r"pack = (\d+) : i32", s)
            require(pack is not None, "missing map pack size")
            a["pack"] = int(pack[1])
        elif name in ("cf.br", "cf.cond_br"):
            edges = re.findall(r"\^bb(\d+)(?:\(([^)]*)\))?", s)
            require(len(edges) == (1 if name == "cf.br" else 2) and "{" not in s, "invalid CFG branch")
            a["edges"] = [(int(b), payload.partition(" : ")[0].count("%")) for b, payload in edges]
        elif name == "tt.call":
            callee = re.match(r"tt\.call @" + _SYMBOL + r"\(", s)
            require(callee and "{" not in s, f"line {line_num}: invalid TTIR call")
            a["callee"] = callee[1] or callee[2]
        elif name == "tt.make_range":
            values = re.findall(r"(end|start) = (-?\d+) : i32", s)
            a.update({k: int(v) for k, v in values})
            require(len(a) == 2, "missing tt.make_range extent")
        elif name in ("tt.get_program_id", "tt.get_num_programs"):
            axis = s.split()[1]
            require(axis in ("x", "y", "z"), f"invalid grid axis {axis}")
            a["axis"] = "xyz".index(axis)
        elif name == "scope.scope":
            # The SSA reader checks result arity and types against scope.return.
            require(re.fullmatch(r"scope\.scope : \(\) -> (?:\([^{}]*\)|[^ {}]+) \{", s),
                    f"line {line_num}: unsupported accelerator scope signature")
        elif name == "hivm.hir.sync_block":
            require(s == "hivm.hir.sync_block[<ALL>, 0 : index] tcube_pipe = <PIPE_ALL> tvector_pipe = <PIPE_ALL>",
                    f"line {line_num}: unsupported block synchronization scope")
            a["all_pipes"] = True
        elif name in ("tt.load", "tt.store"):
            if "volatile" in s.lower():
                mark = "{isVolatile = true}"
                require(name == "tt.load" and s.count(mark) == 1 and s.lower().count("volatile") == 1,
                        f"line {line_num}: unsupported volatile attributes")
                a["volatile"] = True
                s = s.replace(mark, "")
            # TLE asynchronous loads permit an earlier issue. The serialized
            # schedule waits for completion before the first consumer.
            hint = re.search(r"(?<=[{ ])tt\.load\.async = (true|false)(?=,|\})", s)
            if hint:
                require(name == "tt.load" and s.count("tt.load.async") == 1, "invalid async load")
                a["async"] = hint[1] == "true"
                s = s.replace(", " + hint[0], "").replace(hint[0] + ", ", "").replace("{" + hint[0] + "}", "")
            if "{was_bool_to_int8 = true}" in s:
                require("!tt.ptr<i8>" in s, "boolean memory needs byte storage")
                a["was_bool_to_int8"] = True
                s = s.replace("{was_bool_to_int8 = true}", "")
            if "{" in s:
                match = re.search(r"\{boundaryCheck = array<i32: ([\d, ]+)>(?:, padding = ([12]) : i32)?\}", s)
                require(match and s.count("{") == 1, f"line {line_num}: unsupported attributes on {name}")
                a["boundary"] = list(map(int, match[1].split(",")))
                if match[2]:
                    a["padding"] = "zero" if match[2] == "1" else "nan"
            for key, allowed in (("cacheModifier", ("ca", "cg", "cs", "wb", "wt")),
                                 ("evictionPolicy", ("evict_first", "evict_last", "normal"))):
                if key in s:
                    item = re.search(rf"\b{key} = (\w+)", s)
                    require(item and item[1] in allowed, f"line {line_num}: unknown {key}")
                    a[key] = item[1]
        elif name in ("tensor.extract_slice", "tensor.insert_slice"):
            pieces = re.findall(r"\[([^\]]+)\]", s)
            require(len(pieces) == 3, "incomplete slice coordinates")
            for k, data in zip(("offsets", "sizes", "strides"), pieces):
                a[k] = [None if x.strip().startswith("%") else int(x) for x in data.split(",")]
        elif name == "ascend.index_select_simd":
            val = r"%[\w.-]+(?:#\d+)?"
            pair = rf"\[{val}, {val}\]"
            spec = re.fullmatch(
                rf"ascend\.index_select_simd {val}, {val}, 0, {pair}, {pair}, "
                r"\[-1, (\d+)\] : !tt\.ptr<\w+>, tensor<\d+xi32> -> tensor<\d+x\d+x\w+>", s)
            require(spec, f"line {line_num}: expected a row-major index selection")
            a.update(axis=0, read_shape=[-1, int(spec[1])])
        elif name == "ascend.sort":
            spec = re.search(r", (-?\d+), (true|false) :", s)
            require(spec, "missing sort order")
            a.update(axis=int(spec[1]), descending=spec[2] == "true")
        elif name in ("arith.cmpi", "arith.cmpf"):
            a["predicate"] = s.split()[1].rstrip(",")
        elif name in ("tile.set_flag", "tile.wait_flag", "tile.pipe_barrier"):
            pipe = r"PIPE_(MTE[123]|FIX|[MVS])"
            if name == "tile.pipe_barrier":
                m = re.fullmatch(r"tile\.pipe_barrier\[" + pipe + r"\]", s)
                require(m, f"line {line_num}: invalid barrier")
                a["pipe"] = m[1]
            else:
                m = re.fullmatch(re.escape(name) + r"\[" + pipe + ", " + pipe + r", EVENT_ID([0-5])\]", s)
                require(m, f"line {line_num}: invalid event")
                a.update(src=m[1], dst=m[2], event=int(m[3]))
        elif name in ("tt.reduce", "tt.scan", "tt.expand_dims", "tt.gather", "tt.join", "tt.split"):
            axis = re.search(r"\baxis = (\d+) : i32\b", s)
            if axis or name not in ("tt.join", "tt.split"):
                require(axis, f"line {line_num}: missing {name} axis")
                a["axis"] = int(axis[1])
            if name == "tt.scan":
                rev = re.search(r"reverse = (true|false)", s)
                require(rev, "missing scan direction")
                a["reverse"] = rev[1] == "true"
        elif name == "tt.trans":
            perm = re.search(r"order = array<i32: ([\d, ]+)>", s)
            require(perm, "missing transpose order")
            a["order"] = list(map(int, perm[1].split(",")))
        elif name == "tt.atomic_rmw":
            m = re.match(r"tt.atomic_rmw (\w+), (\w+), (\w+),", s)
            require(m, "invalid atomic operation")
            a.update(kind=m[1], semantics=m[2], scope=m[3])
        elif name == "tt.atomic_cas":
            m = re.match(r"tt.atomic_cas (\w+), (\w+),", s)
            require(m, "invalid atomic CAS")
            a.update(semantics=m[1], scope=m[2])
        elif name == "tt.make_tensor_ptr":
            permutation = re.search(r"\{order = array<i32: ([\d, ]+)>\}", s)
            require(permutation, "missing tensor pointer order")
            a["order"] = list(map(int, permutation[1].split(",")))
        elif name == "tt.fp_to_fp":
            match = re.fullmatch(r"tt\.fp_to_fp %[^ ,]+(?:, rounding = (rtne|rtz))? : [^{}]+ -> [^{}]+", s)
            require(match, f"line {line_num}: unexpected floating conversion attributes")
            if match[1]:
                a["rounding"] = match[1]
        elif name == "ttg.local_alloc":
            spec = re.fullmatch(
                r"ttg\.local_alloc : \(\) -> !ttg\.memdesc<((?:\d+x)+)"
                r"(f32|i32|f16|bf16|i8|i64), (#shared\d*), #smem, mutable>", s)
            require(spec and smem and spec[3] in layouts, "unrecognized CTA allocation")
            a.update(shape=list(map(int, spec[1][:-1].split("x"))), dtype=spec[2], layout=spec[3])
        elif name == "tile.alloc":
            spec = re.search(r"\{space = ([1-5]) : i64\}", s)
            require(spec, "unrecognized tile.alloc attributes")
            a["space"] = ("", "l1", "l0a", "l0b", "l0c", "ub")[int(spec[1])]
        elif name == "tile.cube_launch":
            spec = re.search(r"\{([^}]*)\}", s)
            for flag in spec[1].split(", ") if spec else ():
                if flag.startswith("mma = "):
                    a["mma"] = flag.split('"')[1]
                else:
                    require(flag in ("init", "transpose_a", "transpose_b"), f"unknown Cube attribute {flag}")
                    a[flag] = True
        elif name == "tile.subview":
            dims = re.findall(r"\[\[([-\d, ]+)\]\]", s)
            require(len(dims) == 2, "missing subview rank or stride")
            sizes, strides = (list(map(int, group.split(","))) for group in dims)
            require(len(sizes) == len(strides), "subview rank mismatch")
            if len(sizes) == 1:
                a.update(width=sizes[0], stride=strides[0])
            else:
                a.update(sizes=sizes, strides=strides)
        elif "{" in s:
            raise Unsupported(f"line {line_num}: unsupported attributes on {name}")
        if name in ("scf.for", "scope.scope"):
            regions.append((len(line) - len(line.lstrip()), name, a))
        attrs[name].append((line_num, a))
    return attrs


def _typed_pointer_choices(graph):
    """Undo scalar pointer packing across a single-use integer select tree.

    Only accept exact round trips of the same pointee type. Ownership of
    each recovered pointer must still be proved on the actual launch grid.
    """
    ops = graph["ops"]
    types = dict(graph["types"])
    users = Counter(k for op in ops for k in op["inputs"])
    choices = {}
    rewritten = {}
    aliases = {}
    drop = set()
    for op in ops:
        name = op["name"]
        if name not in {"tt.ptr_to_int", "arith.select", "tt.int_to_ptr"}:
            continue
        if len(op["outputs"]) != 1 or op["regions"] or op["attrs"]:
            continue
        key, = op["outputs"]
        inputs = op["inputs"]
        if name == "tt.int_to_ptr":
            bits, = inputs
            choice = choices.get(bits)
            if choice is None or choice[0] != types[key] or choice[1] != bits:
                continue
            aliases[key] = bits
            todo = [bits]
            while todo:
                value = todo.pop()
                ty, source, node = choices[value]
                if source != value:
                    drop.add(value)
                    continue
                cond, left, right = node["inputs"]
                rewritten[value] = dict(node, inputs=[cond, choices[left][1], choices[right][1]])
                types[value] = ty
                todo.extend((left, right))
        elif types[key] == "i64" and users[key] == 1:
            if name == "tt.ptr_to_int":
                raw, = inputs
                if types[raw].startswith("!tt.ptr<"):
                    choices[key] = types[raw], raw, op
            else:
                cond, left, right = inputs
                if (types[cond] == "i1" and left in choices and right in choices
                        and choices[left][0] == choices[right][0]):
                    choices[key] = choices[left][0], key, op
    if not aliases:
        return graph
    result = []
    for op in ops:
        if any(k in aliases or k in drop for k in op["outputs"]):
            continue
        if len(op["outputs"]) == 1:
            op = rewritten.get(op["outputs"][0], op)
        result.append(dict(op, inputs=[aliases.get(k, k) for k in op["inputs"]]))
    return dict(graph, ops=result, types=types, packed_pointer_aliases=aliases)


def fold_pointer_identities(graph):
    """Fold only exact ptr -> i64 -> same pointer round trips.

    Reject conversions from arithmetic values or integer loads downstream.
    Never infer ownership across a pointer reinterpretation.
    """
    graph = _typed_pointer_choices(graph)
    defs = {k: op for op in graph["ops"] for k in op["outputs"]}
    types = graph["types"]
    aliases = {}
    candidates = set()
    for op in graph["ops"]:
        if op["name"] != "tt.int_to_ptr":
            continue
        bits, = op["inputs"]
        prev = defs.get(bits)
        if not prev or prev["name"] != "tt.ptr_to_int" or types[bits] != "i64":
            continue
        raw, = prev["inputs"]
        dst, = op["outputs"]
        if types[raw] == types[dst] and types[dst].startswith("!tt.ptr<"):
            aliases[dst] = aliases.get(raw, raw)
            candidates.add(bits)
    if not aliases:
        return graph
    ops = [
        dict(op, inputs=[aliases.get(k, k)
                         for k in op["inputs"]])
        for op in graph["ops"]
        if not any(k in aliases for k in op["outputs"])
    ]
    used = {k for op in ops for k in op["inputs"]}
    redundant = candidates - used
    return dict(graph, ops=[op for op in ops if redundant.isdisjoint(op["outputs"])], pointer_identities=aliases)


def capture(module, *, inspect_only=False):
    """Project the verified module using native SSA identity.

    Diagnostic mode keeps each helper CFG and all call edges before
    specializing private storage or changing the value graph. Its schema
    is intentionally incompatible with the executable importer.
    """
    require(module.verify(), "invalid MLIR module")
    text = module.str_nodebug()
    fields = _project(text)
    ids, types, blocks, block_params, records = {}, {}, {}, {}, []
    layouts = defaultdict(dict)
    parents = {}
    ops = Counter()
    annotations = defaultdict(list)
    entry = module.get_function(module.get_entry_func_name())

    def value(v):
        key = v.id()
        if key not in ids:
            ids[key] = f"v{len(ids)}"
            types[ids[key]] = str(v.get_type())
        return ids[key]

    args = [value(entry.args(i)) for i in range(entry.get_num_args())]

    def visit(op):
        name = op.get_name()
        ops[name] += 1
        if name in ("tt.func", "builtin.module"):
            return
        if name == "scf.yield" and op.get_num_operands() == 0:
            # The custom printer elides implicit, empty SCF terminators.
            line, attrs = 0, {}
        else:
            require(fields[name], f"missing attribute projection for {name}")
            line, attrs = fields[name].popleft()
        if name == "tt.call" and hasattr(op, "get_flat_symbol_ref_attr"):
            require(op.get_flat_symbol_ref_attr("callee") == attrs["callee"], "callee mismatch")
        if name == "tt.extern_elementwise" and attrs.get("local_add"):
            require(
                op.get_num_operands() == 3 and op.get_num_results() == 1 and op.get_num_regions() == 0
                and str(op.get_operand(1).get_type()) == str(op.get_result(0).get_type()),
                "invalid local atomic signature")
            if hasattr(op, "get_str_attr"):
                require(
                    op.get_str_attr("symbol") == attrs["local_add"] and op.get_bool_attr("pure") is False,
                    "local atomic effect disagrees with the verified module")
            name = "agent.local_add"
            attrs = {}
        if name == "tt.extern_elementwise" and hasattr(op, "get_str_attr"):
            require(
                op.get_str_attr("symbol") == attrs["symbol"] and op.get_bool_attr("pure") is True,
                "external math attributes disagree with the verified module")
        block = op.get_block()
        region = block.get_parent().id()
        # Retain the block references for the duration of the walk. The 3.5
        # binding exposes a stable id for regions, and block objects by reference.
        layout = layouts[region]
        if block not in layout:
            layout[block] = len(block_params)
        bi = layout[block]
        blocks.setdefault(region, bi)
        parents[bi] = region
        if bi not in block_params:
            block_params[bi] = [value(block.get_argument(i)) for i in range(block.get_num_arguments())]
        regions = [blocks.get(op.get_region(i).id()) for i in range(op.get_num_regions())]
        ins = [value(op.get_operand(i)) for i in range(op.get_num_operands())]
        outs = [value(op.get_result(i)) for i in range(op.get_num_results())]
        if name == "hivm.hir.custom":
            nin, nout = _SORT_ABI[attrs["kind"]]
            require(
                len(ins) == nin + nout and len(outs) == nout and not regions
                and all(types[l] == types[r] for l, r in zip(ins[nin:], outs)), "invalid custom destinations")
            if hasattr(op, "get_str_attr"):
                require(op.get_str_attr("symbol") == "custom_" + attrs["kind"] + "_float", "custom symbol mismatch")
        if name == "llvm.intr.assume":
            # Keep optimizer assumptions executable on the checked path.
            # A false premise is reported before any outputs are committed.
            require(len(ins) == 1 and types[ins[0]] == "i1" and not outs and not regions, "assume requires a scalar i1")
            name = "tt.assert"
            attrs = {"message": "violated llvm.intr.assume"}
        if name == "tt.elementwise_inline_asm" and attrs.get("trap_if"):
            require(
                len(ins) == len(outs) == 1 and not regions and types[ins[0]] == types[outs[0]] == "i32",
                "unexpected conditional trap operands")
            name = "agent.trap_if"
        if name == "tt.elementwise_inline_asm":
            require(len(ins) == len(outs) == 1 and not regions, "invalid tied register arity")
            typespec = r"((?:tensor<(?:\d+x)+)?)(?:i32|f32)(>?)"
            before, after = (re.fullmatch(typespec, types[k]) for k in (ins[0], outs[0]))
            require(before and after and before.groups() == after.groups(), "unsupported tied register shape")
            name = "tt.bitcast"
        if name == "annotation.mark":
            require(len(ins) == 1 and not outs and not regions, "unsupported annotation signature")
            annotations[ins[0]].append(dict(line=line, **attrs))
            return
        record = dict(name=name, line=line, block=bi, regions=regions, inputs=ins, outputs=outs, attrs=attrs)
        for i in range(op.get_num_regions()):
            child = op.get_region(i)
            if child.size() > 1:
                members = list(layouts[child.id()].values())
                require(name == "tt.map_elementwise" and len(members) == child.size(),
                        f"line {line}: multi-block region outside a map")
                record["cfg"] = members
        records.append(record)

    module.walk(visit)
    require(ops["tt.func"] >= 1 and ops["builtin.module"] == 1, "expected a TTIR kernel")
    require(not any(fields.values()), "incomplete attribute projection")
    main = blocks.get(entry.get_region(0).id())
    top = list(layouts[entry.get_region(0).id()].values())
    require(len(top) == entry.get_region(0).size(), "incomplete function block layout")
    require(main is not None and block_params[main] == args, "entry block identity mismatch")
    for op in records:
        marks = {k: annotations[k] for k in op["outputs"] if k in annotations}
        if marks:
            op["attrs"]["annotations"] = list(marks.values())
        if op["name"] in ("cf.br", "cf.cond_br"):
            siblings = list(layouts[parents[op["block"]]].values())
            edges = op["attrs"].pop("edges")
            require(all(i < len(siblings) and n == len(block_params[siblings[i]]) for i, n in edges),
                    "invalid branch successor arity")
            require(
                sum(n for _, n in edges) + (op["name"] == "cf.cond_br") == len(op["inputs"]), "invalid branch operands")
            op["successors"] = [siblings[i] for i, _ in edges]
    graph = dict(
        schema=1,
        source_sha256=hashlib.sha256(text.encode()).hexdigest(),
        args=args,
        entry=main,
        blocks=[block_params[i] for i in range(len(block_params))],
        types=types,
        ops=records,
    )
    if len(top) > 1:
        graph["function_blocks"] = top
    if ops["tt.func"] > 1 or ops["tt.call"] or inspect_only:
        helpers = [a or b for a, b in re.findall(r"(?m)^\s*tt\.func private @" + _SYMBOL + r"\(", text)]
        require(len(set(helpers)) == ops["tt.func"] - 1, "expected one public TTIR kernel")
        regions = {name: module.get_function(name).get_region(0) for name in helpers}
        if inspect_only:
            groups = {name: list(layouts[r.id()].values()) for name, r in regions.items()}
            require(all(len(groups[name]) == r.size() for name, r in regions.items()), "missing helper blocks")
            targets = {op["attrs"]["callee"] for op in records if op["name"] == "tt.call"}
            require(targets <= groups.keys(), "unknown private call target")
            return dict(graph, schema="ttir.functions.v1", function_blocks=top, helpers=groups)
        from .inline import inline
        require(not any("cfg" in op for op in records), "cannot inline a multi-block helper")
        roots = {name: blocks[r.id()] for name, r in regions.items()}
        graph = inline(graph, roots)
    if ops["ttg.local_alloc"] or ops["tle.local_pointers"]:
        from .private import classify
        graph = classify(graph)
    if ops["tv.make_tensor_view"]:
        from .native_views import expand_views
        graph = expand_views(graph)
    if ops["ascend.index_select_simd"]:
        from .rows import expand_rows
        graph = expand_rows(graph)
    return fold_pointer_identities(graph)
