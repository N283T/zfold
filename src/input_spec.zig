//! Unified Pure-Zig Input Specification Parser for `zfold --input <job.yaml|job.json>`.
//!
//! Supports three input dialects automatically through a single zero-dependency parser:
//!   1. **Unified zfold YAML** (`.yaml` / `.yml`) — protein/DNA/RNA/ligand chains, per-chain MSA
//!      (file or inline A3M), `cyclic: true`, covalent bonds, pocket/contact constraints,
//!      structural templates, PATCHR++ `inpaint`, RGI `restraints`, ShellFold++ `symmetry`,
//!      Boltz-2 `affinity`, `--screen`, and multi-model `models: [af3, boltz2, ...]`.
//!   2. **Boltz-2 YAML** — `version`, `sequences: [{protein|dna|rna|ligand: ...}]`,
//!      `constraints: [{bond|pocket|contact: ...}]`, `templates: [{cif: ...}]`,
//!      `properties: [{affinity: {binder: ...}}]`.
//!   3. **Official AlphaFold 3 JSON** (`dialect: "alphafold3"`, directly compatible with `zafdb`) —
//!      `name`, `modelSeeds`, `sequences: [{protein|rna|dna|ligand: ...}]` with inline
//!      `unpairedMsa`/`pairedMsa` or `*Path`, `templates` (`mmcif`/`mmcifPath`, `queryIndices`,
//!      `templateIndices`), and `bondedAtomPairs`.

const std = @import("std");
const Allocator = std.mem.Allocator;

// ============================================================================
// Lightweight Pure-Zig YAML / JSON Value DOM
// ============================================================================

pub const Value = union(enum) {
    null_val,
    bool_val: bool,
    int_val: i64,
    float_val: f64,
    string: []const u8,
    array: []Value,
    object: []Entry,

    pub const Entry = struct {
        key: []const u8,
        val: Value,
    };

    pub fn get(self: Value, key: []const u8) ?Value {
        if (self != .object) return null;
        for (self.object) |e| {
            if (std.mem.eql(u8, e.key, key)) return e.val;
        }
        return null;
    }

    pub fn asString(self: Value) ?[]const u8 {
        return switch (self) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn asBool(self: Value) ?bool {
        return switch (self) {
            .bool_val => |b| b,
            else => null,
        };
    }

    pub fn asInt(self: Value) ?i64 {
        return switch (self) {
            .int_val => |v| v,
            .float_val => |f| @intFromFloat(f),
            else => null,
        };
    }

    pub fn asFloat(self: Value) ?f64 {
        return switch (self) {
            .float_val => |f| f,
            .int_val => |v| @floatFromInt(v),
            else => null,
        };
    }

    pub fn asArray(self: Value) ?[]const Value {
        return switch (self) {
            .array => |a| a,
            else => null,
        };
    }
};

// ============================================================================
// Pure-Zig Indentation-Aware YAML 1.2 Subset Parser
// ============================================================================

const YamlLine = struct {
    indent: usize,
    text: []const u8, // trimmed of leading indent and trailing comment/whitespace
    raw_after_indent: []const u8, // raw slice starting at `indent` (for block scalars)
    raw_full: []const u8,
    line_no: usize,
};

fn stripYamlComment(s: []const u8) []const u8 {
    var in_single = false;
    var in_double = false;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (in_double) {
            if (c == '\\' and i + 1 < s.len) {
                i += 1;
                continue;
            }
            if (c == '"') in_double = false;
        } else if (in_single) {
            if (c == '\'') {
                if (i + 1 < s.len and s[i + 1] == '\'') {
                    i += 1;
                    continue;
                }
                in_single = false;
            }
        } else {
            if (c == '"') {
                in_double = true;
            } else if (c == '\'') {
                in_single = true;
            } else if (c == '#') {
                if (i == 0 or s[i - 1] == ' ' or s[i - 1] == '\t') {
                    return std.mem.trimEnd(u8, s[0..i], " \t\r");
                }
            }
        }
    }
    return std.mem.trimEnd(u8, s, " \t\r");
}

fn findColonOutsideQuotes(s: []const u8) ?usize {
    var in_single = false;
    var in_double = false;
    var bracket_depth: usize = 0;
    var brace_depth: usize = 0;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (in_double) {
            if (c == '\\' and i + 1 < s.len) {
                i += 1;
                continue;
            }
            if (c == '"') in_double = false;
        } else if (in_single) {
            if (c == '\'') {
                if (i + 1 < s.len and s[i + 1] == '\'') {
                    i += 1;
                    continue;
                }
                in_single = false;
            }
        } else {
            if (c == '"') {
                in_double = true;
            } else if (c == '\'') {
                in_single = true;
            } else if (c == '[') {
                bracket_depth += 1;
            } else if (c == ']') {
                if (bracket_depth > 0) bracket_depth -= 1;
            } else if (c == '{') {
                brace_depth += 1;
            } else if (c == '}') {
                if (brace_depth > 0) brace_depth -= 1;
            } else if (c == ':' and bracket_depth == 0 and brace_depth == 0) {
                if (i + 1 == s.len or s[i + 1] == ' ' or s[i + 1] == '\t') {
                    return i;
                }
            }
        }
    }
    return null;
}

fn unquoteString(arena: Allocator, raw: []const u8) ![]const u8 {
    const s = std.mem.trim(u8, raw, " \t\r");
    if (s.len >= 2 and s[0] == '"' and s[s.len - 1] == '"') {
        var out: std.ArrayList(u8) = .empty;
        var i: usize = 1;
        while (i + 1 < s.len) : (i += 1) {
            if (s[i] == '\\' and i + 2 < s.len) {
                i += 1;
                const esc: u8 = switch (s[i]) {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    '"' => '"',
                    '\\' => '\\',
                    else => s[i],
                };
                try out.append(arena, esc);
            } else {
                try out.append(arena, s[i]);
            }
        }
        return out.toOwnedSlice(arena);
    }
    if (s.len >= 2 and s[0] == '\'' and s[s.len - 1] == '\'') {
        var out: std.ArrayList(u8) = .empty;
        var i: usize = 1;
        while (i + 1 < s.len) : (i += 1) {
            if (s[i] == '\'' and i + 2 < s.len and s[i + 1] == '\'') {
                try out.append(arena, '\'');
                i += 1;
            } else {
                try out.append(arena, s[i]);
            }
        }
        return out.toOwnedSlice(arena);
    }
    return try arena.dupe(u8, s);
}

fn parseScalar(arena: Allocator, raw: []const u8) !Value {
    const s = std.mem.trim(u8, raw, " \t\r");
    if (s.len == 0 or std.mem.eql(u8, s, "null") or std.mem.eql(u8, s, "~") or std.mem.eql(u8, s, "Null") or std.mem.eql(u8, s, "NULL")) {
        return .null_val;
    }
    if ((s.len >= 2 and s[0] == '"' and s[s.len - 1] == '"') or (s.len >= 2 and s[0] == '\'' and s[s.len - 1] == '\'')) {
        return .{ .string = try unquoteString(arena, s) };
    }
    if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "True") or std.mem.eql(u8, s, "TRUE")) {
        return .{ .bool_val = true };
    }
    if (std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "False") or std.mem.eql(u8, s, "FALSE")) {
        return .{ .bool_val = false };
    }
    // Check flow array/object (only treat as flow array if it ends with ']' and isn't a bare SMILES like `[Zn+2]` or `[C@@H](C)N`)
    if (s[0] == '[') {
        if (s[s.len - 1] == ']') {
            // Try parsing as YAML flow array; fall back to literal string for single-bracket SMILES like `[Zn+2]`
            if (parseFlowArray(arena, s)) |arr| {
                if (arr == .array and arr.array.len == 1 and arr.array[0] == .string) {
                    const inner = arr.array[0].string;
                    if (std.mem.indexOfAny(u8, inner, "+-@#") != null and std.mem.indexOfScalar(u8, inner, ',') == null) {
                        return .{ .string = try arena.dupe(u8, s) };
                    }
                }
                return arr;
            } else |_| {
                return .{ .string = try arena.dupe(u8, s) };
            }
        }
        return .{ .string = try arena.dupe(u8, s) };
    }
    if (s[0] == '{') return try parseFlowObject(arena, s);

    if (std.fmt.parseInt(i64, s, 10)) |iv| {
        return .{ .int_val = iv };
    } else |_| {}
    if (std.fmt.parseFloat(f64, s)) |fv| {
        if (std.math.isFinite(fv)) return .{ .float_val = fv };
    } else |_| {}

    return .{ .string = try arena.dupe(u8, s) };
}

fn splitTopLevelComma(s: []const u8, arena: Allocator) ![][]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    var in_single = false;
    var in_double = false;
    var b_depth: usize = 0;
    var c_depth: usize = 0;
    var start: usize = 0;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (in_double) {
            if (ch == '\\' and i + 1 < s.len) {
                i += 1;
                continue;
            }
            if (ch == '"') in_double = false;
        } else if (in_single) {
            if (ch == '\'') {
                if (i + 1 < s.len and s[i + 1] == '\'') {
                    i += 1;
                    continue;
                }
                in_single = false;
            }
        } else {
            if (ch == '"') {
                in_double = true;
            } else if (ch == '\'') {
                in_single = true;
            } else if (ch == '[') {
                b_depth += 1;
            } else if (ch == ']') {
                if (b_depth > 0) b_depth -= 1;
            } else if (ch == '{') {
                c_depth += 1;
            } else if (ch == '}') {
                if (c_depth > 0) c_depth -= 1;
            } else if (ch == ',' and b_depth == 0 and c_depth == 0) {
                const seg = std.mem.trim(u8, s[start..i], " \t\r\n");
                if (seg.len > 0) try parts.append(arena, seg);
                start = i + 1;
            }
        }
    }
    const tail = std.mem.trim(u8, s[start..], " \t\r\n");
    if (tail.len > 0) try parts.append(arena, tail);
    return parts.toOwnedSlice(arena);
}

fn parseFlowArray(arena: Allocator, raw: []const u8) anyerror!Value {
    const s = std.mem.trim(u8, raw, " \t\r");
    if (s.len < 2 or s[0] != '[' or s[s.len - 1] != ']') return error.InvalidYamlFlowArray;
    const inner = std.mem.trim(u8, s[1 .. s.len - 1], " \t\r");
    if (inner.len == 0) return .{ .array = try arena.alloc(Value, 0) };
    const parts = try splitTopLevelComma(inner, arena);
    const arr = try arena.alloc(Value, parts.len);
    for (parts, 0..) |p, idx| {
        arr[idx] = try parseScalar(arena, p);
    }
    return .{ .array = arr };
}

fn parseFlowObject(arena: Allocator, raw: []const u8) anyerror!Value {
    const s = std.mem.trim(u8, raw, " \t\r");
    if (s.len < 2 or s[0] != '{' or s[s.len - 1] != '}') return error.InvalidYamlFlowObject;
    const inner = std.mem.trim(u8, s[1 .. s.len - 1], " \t\r");
    if (inner.len == 0) return .{ .object = try arena.alloc(Value.Entry, 0) };
    const parts = try splitTopLevelComma(inner, arena);
    const entries = try arena.alloc(Value.Entry, parts.len);
    for (parts, 0..) |p, idx| {
        const colon = findColonOutsideQuotes(p) orelse std.mem.indexOfScalar(u8, p, ':') orelse return error.InvalidYamlFlowEntry;
        const k = try unquoteString(arena, p[0..colon]);
        const v = try parseScalar(arena, p[colon + 1 ..]);
        entries[idx] = .{ .key = k, .val = v };
    }
    return .{ .object = entries };
}

const YamlParser = struct {
    arena: Allocator,
    lines: []const YamlLine,
    pos: usize = 0,

    fn skipEmpty(self: *YamlParser) void {
        while (self.pos < self.lines.len and self.lines[self.pos].text.len == 0) {
            self.pos += 1;
        }
    }

    fn parseBlockScalar(self: *YamlParser, parent_indent: usize, folded: bool) ![]const u8 {
        var block_indent: ?usize = null;
        var out: std.ArrayList(u8) = .empty;
        var first = true;
        while (self.pos < self.lines.len) {
            const ln = self.lines[self.pos];
            const raw_trimmed = std.mem.trimEnd(u8, ln.raw_full, "\r");
            const only_ws = std.mem.trim(u8, raw_trimmed, " \t").len == 0;
            if (!only_ws) {
                var ind: usize = 0;
                while (ind < raw_trimmed.len and raw_trimmed[ind] == ' ') : (ind += 1) {}
                if (ind <= parent_indent) break;
                if (block_indent == null) block_indent = ind;
                const cut = @min(block_indent.?, raw_trimmed.len);
                if (!first) {
                    try out.append(self.arena, if (folded) ' ' else '\n');
                }
                first = false;
                try out.appendSlice(self.arena, raw_trimmed[cut..]);
            } else if (block_indent != null) {
                try out.append(self.arena, '\n');
            }
            self.pos += 1;
        }
        if (!folded and out.items.len > 0) try out.append(self.arena, '\n');
        return out.toOwnedSlice(self.arena);
    }

    fn isSeqItem(text: []const u8) bool {
        return (text.len == 1 and text[0] == '-') or (text.len >= 2 and text[0] == '-' and (text[1] == ' ' or text[1] == '\t'));
    }

    fn parseNode(self: *YamlParser, min_indent: usize) anyerror!Value {
        self.skipEmpty();
        if (self.pos >= self.lines.len) return .null_val;
        const ln = self.lines[self.pos];
        if (ln.indent < min_indent) return .null_val;
        if (isSeqItem(ln.text)) {
            return try self.parseSeq(ln.indent);
        }
        if (findColonOutsideQuotes(ln.text) != null) {
            return try self.parseMap(ln.indent);
        }
        self.pos += 1;
        return try parseScalar(self.arena, ln.text);
    }

    fn parseSeq(self: *YamlParser, seq_indent: usize) anyerror!Value {
        var items: std.ArrayList(Value) = .empty;
        while (true) {
            self.skipEmpty();
            if (self.pos >= self.lines.len) break;
            const ln = self.lines[self.pos];
            if (ln.indent != seq_indent or !isSeqItem(ln.text)) break;

            const rest_raw = if (ln.text.len > 1) ln.text[1..] else "";
            const rest = std.mem.trim(u8, rest_raw, " \t");
            self.pos += 1;

            if (rest.len == 0) {
                const v = try self.parseNode(seq_indent + 1);
                try items.append(self.arena, v);
            } else if (std.mem.eql(u8, rest, "|") or std.mem.eql(u8, rest, "|-") or std.mem.eql(u8, rest, ">") or std.mem.eql(u8, rest, ">-")) {
                const s = try self.parseBlockScalar(seq_indent, rest[0] == '>');
                try items.append(self.arena, .{ .string = s });
            } else if (findColonOutsideQuotes(rest)) |colon| {
                // Inline map item starting on the `- ` line (e.g. `- protein:` or `- id: A`)
                var entries: std.ArrayList(Value.Entry) = .empty;
                const item_indent = seq_indent + 2;
                const k = try unquoteString(self.arena, rest[0..colon]);
                const val_str = std.mem.trim(u8, rest[colon + 1 ..], " \t");
                const v = try self.parseMapValue(val_str, item_indent);
                try entries.append(self.arena, .{ .key = k, .val = v });
                // Additional sibling keys at indent > seq_indent
                while (true) {
                    self.skipEmpty();
                    if (self.pos >= self.lines.len) break;
                    const nln = self.lines[self.pos];
                    if (nln.indent <= seq_indent) break;
                    if (isSeqItem(nln.text)) break;
                    const nc = findColonOutsideQuotes(nln.text) orelse break;
                    const nk = try unquoteString(self.arena, nln.text[0..nc]);
                    const nv_str = std.mem.trim(u8, nln.text[nc + 1 ..], " \t");
                    self.pos += 1;
                    const nv = try self.parseMapValue(nv_str, nln.indent);
                    try entries.append(self.arena, .{ .key = nk, .val = nv });
                }
                try items.append(self.arena, .{ .object = try entries.toOwnedSlice(self.arena) });
            } else {
                try items.append(self.arena, try parseScalar(self.arena, rest));
            }
        }
        return .{ .array = try items.toOwnedSlice(self.arena) };
    }

    fn parseMapValue(self: *YamlParser, val_str: []const u8, key_indent: usize) anyerror!Value {
        if (val_str.len == 0) {
            self.skipEmpty();
            if (self.pos >= self.lines.len) return .null_val;
            const nln = self.lines[self.pos];
            // YAML allows block sequence items at the same indent as the parent mapping key!
            if (nln.indent == key_indent and isSeqItem(nln.text)) {
                return try self.parseSeq(nln.indent);
            }
            if (nln.indent > key_indent) {
                return try self.parseNode(nln.indent);
            }
            return .null_val;
        }
        if (std.mem.eql(u8, val_str, "|") or std.mem.eql(u8, val_str, "|-") or std.mem.eql(u8, val_str, ">") or std.mem.eql(u8, val_str, ">-")) {
            const s = try self.parseBlockScalar(key_indent, val_str[0] == '>');
            return .{ .string = s };
        }
        return try parseScalar(self.arena, val_str);
    }

    fn parseMap(self: *YamlParser, map_indent: usize) anyerror!Value {
        var entries: std.ArrayList(Value.Entry) = .empty;
        while (true) {
            self.skipEmpty();
            if (self.pos >= self.lines.len) break;
            const ln = self.lines[self.pos];
            if (ln.indent != map_indent or isSeqItem(ln.text)) break;
            const colon = findColonOutsideQuotes(ln.text) orelse break;
            const k = try unquoteString(self.arena, ln.text[0..colon]);
            const val_str = std.mem.trim(u8, ln.text[colon + 1 ..], " \t");
            self.pos += 1;
            const v = try self.parseMapValue(val_str, map_indent);
            try entries.append(self.arena, .{ .key = k, .val = v });
        }
        return .{ .object = try entries.toOwnedSlice(self.arena) };
    }
};

pub fn parseYaml(arena: Allocator, text: []const u8) !Value {
    var lines: std.ArrayList(YamlLine) = .empty;
    var it = std.mem.splitScalar(u8, text, '\n');
    var lno: usize = 0;
    while (it.next()) |raw| {
        lno += 1;
        const no_cr = std.mem.trimEnd(u8, raw, "\r");
        // Skip YAML document start/end markers
        const trimmed_all = std.mem.trim(u8, no_cr, " \t");
        if (std.mem.eql(u8, trimmed_all, "---") or std.mem.eql(u8, trimmed_all, "...")) {
            try lines.append(arena, .{ .indent = 0, .text = "", .raw_after_indent = "", .raw_full = no_cr, .line_no = lno });
            continue;
        }
        var ind: usize = 0;
        while (ind < no_cr.len and no_cr[ind] == ' ') : (ind += 1) {}
        const after = no_cr[ind..];
        const stripped = stripYamlComment(after);
        try lines.append(arena, .{
            .indent = ind,
            .text = stripped,
            .raw_after_indent = after,
            .raw_full = no_cr,
            .line_no = lno,
        });
    }
    var parser = YamlParser{ .arena = arena, .lines = lines.items };
    return try parser.parseNode(0);
}

fn convertJsonValue(arena: Allocator, jv: std.json.Value) !Value {
    return switch (jv) {
        .null => .null_val,
        .bool => |b| .{ .bool_val = b },
        .integer => |i| .{ .int_val = i },
        .float => |f| .{ .float_val = f },
        .number_string => |ns| blk: {
            if (std.fmt.parseInt(i64, ns, 10)) |iv| break :blk .{ .int_val = iv } else |_| {}
            if (std.fmt.parseFloat(f64, ns)) |fv| break :blk .{ .float_val = fv } else |_| {}
            break :blk .{ .string = try arena.dupe(u8, ns) };
        },
        .string => |s| .{ .string = try arena.dupe(u8, s) },
        .array => |arr| blk: {
            const out = try arena.alloc(Value, arr.items.len);
            for (arr.items, 0..) |item, i| out[i] = try convertJsonValue(arena, item);
            break :blk .{ .array = out };
        },
        .object => |obj| blk: {
            const out = try arena.alloc(Value.Entry, obj.count());
            var idx: usize = 0;
            var it = obj.iterator();
            while (it.next()) |e| : (idx += 1) {
                out[idx] = .{
                    .key = try arena.dupe(u8, e.key_ptr.*),
                    .val = try convertJsonValue(arena, e.value_ptr.*),
                };
            }
            break :blk .{ .object = out };
        },
    };
}

pub fn parseJson(arena: Allocator, text: []const u8) !Value {
    var parsed = try std.json.parseFromSlice(std.json.Value, arena, text, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    return try convertJsonValue(arena, parsed.value);
}

// ============================================================================
// Unified Biomolecular Job Specification
// ============================================================================

pub const Dialect = enum {
    zfold_yaml,
    boltz_yaml,
    af3_json,
    zfold_json,
};

pub const EntityKind = enum {
    protein,
    dna,
    rna,
    ligand_smiles,
    ligand_ccd,
};

pub const TemplateSpec = struct {
    /// Target chain index (`0..entities.len-1`), or null for auto-match across chains.
    target_chain_idx: ?usize = null,
    /// Optional chain ID filter inside the template structure file (e.g. "A").
    template_chain_id: ?[]const u8 = null,
    /// Path to a `.cif` or `.pdb` template file (mutually exclusive with `mmcif_inline`).
    path: ?[]const u8 = null,
    /// Inline mmCIF text (from official AlphaFold 3 JSON `templates[].mmcif` / `zafdb`).
    mmcif_inline: ?[]const u8 = null,
    /// Explicit 0-based query residue indices (AF3 JSON `queryIndices`).
    query_indices: []const u32 = &.{},
    /// Explicit 0-based template residue indices (AF3 JSON `templateIndices`).
    template_indices: []const u32 = &.{},
};

pub const EntitySpec = struct {
    chain_id: []const u8,
    kind: EntityKind,
    value: []const u8, // AA/DNA/RNA sequence, SMILES, or CCD code/path
    msa_path: ?[]const u8 = null,
    msa_inline: ?[]const u8 = null, // inline A3M (AF3 JSON unpairedMsa/pairedMsa or YAML block scalar)
    cyclic: bool = false,
};

pub const AtomRef = struct {
    chain_id: []const u8,
    res_idx: u32, // 1-based residue index
    atom_name: []const u8,
};

pub const BondSpec = struct {
    atom1: AtomRef,
    atom2: AtomRef,
    distance: ?f64 = null, // optional override (default inferred from atom names/elements)
};

pub const ContactSpec = struct {
    chain1: []const u8,
    res1: u32, // 1-based
    chain2: []const u8,
    res2: u32, // 1-based
    max_distance: f64 = 8.0,
};

pub const PocketSpec = struct {
    binder_chain: []const u8,
    pocket_chains: []const []const u8,
    pocket_res: []const u32, // 1-based
    max_distance: f64 = 6.0,
};

pub const JobSpec = struct {
    dialect: Dialect = .zfold_yaml,
    name: ?[]const u8 = null,
    base_dir: []const u8 = ".",

    entities: []EntitySpec = &.{},
    templates: []TemplateSpec = &.{},
    bonds: []BondSpec = &.{},
    contacts: []ContactSpec = &.{},
    pockets: []PocketSpec = &.{},

    // Optional run/feature directives (overridable by CLI)
    models: []const []const u8 = &.{},
    precision: ?[]const u8 = null, // fp32, bf16, q8, q4
    steps: ?u32 = null,
    recycles: ?u32 = null,
    num_samples: ?u32 = null,
    seed: ?u64 = null,
    out_path: ?[]const u8 = null,
    json_summary: ?[]const u8 = null,
    ccd_dir: ?[]const u8 = null,

    affinity: bool = false,
    affinity_binder: ?[]const u8 = null,
    inpaint_path: ?[]const u8 = null,
    restraints_path: ?[]const u8 = null,
    symmetry: ?[]const u8 = null,
    sym_lattice: ?u32 = null,
    sym_copies: ?u32 = null,
    sym_rounds: ?u32 = null,
    screen_path: ?[]const u8 = null,
    screen_genfree: bool = false,
};

fn resolvePath(arena: Allocator, io: ?std.Io, base_dir: []const u8, raw_path: []const u8) ![]const u8 {
    if (std.fs.path.isAbsolute(raw_path) or std.mem.eql(u8, base_dir, ".") or base_dir.len == 0) {
        return try arena.dupe(u8, raw_path);
    }
    if (io) |io_inst| {
        // Prefer relative to input file directory if it exists there
        const joined = try std.fs.path.join(arena, &.{ base_dir, raw_path });
        if (std.Io.Dir.cwd().openFile(io_inst, joined, .{})) |f| {
            f.close(io_inst);
            return joined;
        } else |_| {}
    }
    return try arena.dupe(u8, raw_path);
}

fn parseIdList(arena: Allocator, val_opt: ?Value, fallback_idx: usize) ![]const []const u8 {
    if (val_opt) |v| {
        switch (v) {
            .string => |s| {
                const out = try arena.alloc([]const u8, 1);
                out[0] = try arena.dupe(u8, s);
                return out;
            },
            .array => |arr| {
                if (arr.len > 0) {
                    const out = try arena.alloc([]const u8, arr.len);
                    for (arr, 0..) |item, i| {
                        out[i] = item.asString() orelse try std.fmt.allocPrint(arena, "{c}", .{@as(u8, 'A') + @as(u8, @intCast((fallback_idx + i) % 26))});
                    }
                    return out;
                }
            },
            else => {},
        }
    }
    const out = try arena.alloc([]const u8, 1);
    out[0] = try std.fmt.allocPrint(arena, "{c}", .{@as(u8, 'A') + @as(u8, @intCast(fallback_idx % 26))});
    return out;
}

fn parseU32Array(arena: Allocator, val_opt: ?Value) ![]const u32 {
    const arr = (val_opt orelse return &.{}).asArray() orelse return &.{};
    const out = try arena.alloc(u32, arr.len);
    for (arr, 0..) |item, i| {
        const iv = item.asInt() orelse return error.InvalidIndexArray;
        if (iv < 0) return error.InvalidIndexArray;
        out[i] = @intCast(iv);
    }
    return out;
}

fn parseAtomRefTuple(arena: Allocator, arr: []const Value) !AtomRef {
    if (arr.len < 3) return error.InvalidBondAtomTuple;
    const ch = arr[0].asString() orelse return error.InvalidBondAtomTuple;
    const res_i = arr[1].asInt() orelse return error.InvalidBondAtomTuple;
    if (res_i <= 0) return error.InvalidBondAtomTuple;
    const aname = arr[2].asString() orelse return error.InvalidBondAtomTuple;
    return .{
        .chain_id = try arena.dupe(u8, ch),
        .res_idx = @intCast(res_i),
        .atom_name = try arena.dupe(u8, aname),
    };
}

fn combineAf3Msa(arena: Allocator, paired_opt: ?[]const u8, unpaired_opt: ?[]const u8) !?[]const u8 {
    const p = if (paired_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
    const u = if (unpaired_opt) |s| std.mem.trim(u8, s, " \t\r\n") else "";
    if (p.len == 0 and u.len == 0) return null;
    if (p.len == 0) return try arena.dupe(u8, u);
    if (u.len == 0) return try arena.dupe(u8, p);
    return try std.fmt.allocPrint(arena, "{s}\n{s}\n", .{ p, u });
}

fn decodeRootValue(arena: Allocator, io: ?std.Io, root_val: Value, is_json: bool, base_dir: []const u8) !JobSpec {
    // AF3 AlphaFold Server format wraps job in a top-level array `[ { ... } ]`
    const root: Value = if (root_val == .array and root_val.array.len > 0) root_val.array[0] else root_val;
    if (root != .object) return error.InvalidInputRoot;

    var spec: JobSpec = .{ .base_dir = try arena.dupe(u8, base_dir) };
    if (root.get("dialect")) |d| {
        if (d.asString()) |ds| {
            if (std.mem.eql(u8, ds, "alphafold3") or std.mem.eql(u8, ds, "alphafoldserver")) {
                spec.dialect = .af3_json;
            }
        }
    } else if (is_json) {
        spec.dialect = if (root.get("modelSeeds") != null or root.get("bondedAtomPairs") != null) .af3_json else .zfold_json;
    } else if (root.get("version") != null and root.get("properties") != null) {
        spec.dialect = .boltz_yaml;
    } else {
        spec.dialect = .zfold_yaml;
    }

    if (root.get("name")) |n| spec.name = n.asString();
    if (root.get("seed")) |s| {
        if (s.asInt()) |iv| if (iv >= 0) {
            spec.seed = @intCast(iv);
        };
    } else if (root.get("modelSeeds")) |ms| {
        if (ms.asArray()) |arr| {
            if (arr.len > 0) {
                if (arr[0].asInt()) |iv| if (iv >= 0) {
                    spec.seed = @intCast(iv);
                };
                if (arr.len > 1 and spec.num_samples == null) {
                    spec.num_samples = @intCast(arr.len);
                }
            }
        }
    }

    // Parse models (`model: af3` or `models: [af3, boltz2, ...]`)
    var models_list: std.ArrayList([]const u8) = .empty;
    if (root.get("models")) |mv| {
        if (mv.asArray()) |arr| {
            for (arr) |item| {
                if (item.asString()) |ms| try models_list.append(arena, ms);
            }
        } else if (mv.asString()) |ms| {
            var it = std.mem.splitScalar(u8, ms, ',');
            while (it.next()) |seg| {
                const tr = std.mem.trim(u8, seg, " \t");
                if (tr.len > 0) try models_list.append(arena, tr);
            }
        }
    } else if (root.get("model")) |mv| {
        if (mv.asString()) |ms| {
            var it = std.mem.splitScalar(u8, ms, ',');
            while (it.next()) |seg| {
                const tr = std.mem.trim(u8, seg, " \t");
                if (tr.len > 0) try models_list.append(arena, tr);
            }
        }
    }
    spec.models = try models_list.toOwnedSlice(arena);

    if (root.get("precision") orelse root.get("quant")) |pv| spec.precision = pv.asString();
    if (root.get("steps")) |sv| if (sv.asInt()) |iv| if (iv > 0) {
        spec.steps = @intCast(iv);
    };
    if (root.get("recycles")) |rv| if (rv.asInt()) |iv| if (iv >= 0) {
        spec.recycles = @intCast(iv);
    };
    if (root.get("num_samples") orelse root.get("samples")) |nv| if (nv.asInt()) |iv| if (iv > 0) {
        spec.num_samples = @intCast(iv);
    };
    if (root.get("out") orelse root.get("output")) |ov| spec.out_path = ov.asString();
    if (root.get("json_summary")) |jv| spec.json_summary = jv.asString();
    if (root.get("ccd_dir")) |cv| if (cv.asString()) |cs| {
        spec.ccd_dir = try resolvePath(arena, io, base_dir, cs);
    };

    // Parse sequences
    var entities: std.ArrayList(EntitySpec) = .empty;
    var templates: std.ArrayList(TemplateSpec) = .empty;

    if (root.get("sequences")) |seq_v| {
        const seq_arr = seq_v.asArray() orelse return error.InvalidSequencesField;
        for (seq_arr) |entry| {
            if (entry != .object) continue;

            if (entry.get("protein")) |pv| {
                if (pv != .object) continue;
                const seq_raw = (pv.get("sequence") orelse return error.MissingProteinSequence).asString() orelse return error.MissingProteinSequence;
                // Strip internal whitespace/newlines from folded multi-line sequences
                var clean_seq: std.ArrayList(u8) = .empty;
                for (seq_raw) |ch| {
                    if (!std.ascii.isWhitespace(ch)) try clean_seq.append(arena, std.ascii.toUpper(ch));
                }
                const seq = try clean_seq.toOwnedSlice(arena);

                const ids = try parseIdList(arena, pv.get("id"), entities.items.len);
                const cyclic = if (pv.get("cyclic")) |cv| cv.asBool() orelse false else false;

                var msa_path: ?[]const u8 = null;
                var msa_inline: ?[]const u8 = null;

                if (pv.get("msa")) |mv| {
                    if (mv.asString()) |ms| {
                        const tr = std.mem.trim(u8, ms, " \t\r\n");
                        if (tr.len > 0 and !std.mem.eql(u8, tr, "empty")) {
                            if (tr[0] == '>') {
                                msa_inline = try arena.dupe(u8, tr);
                            } else {
                                msa_path = try resolvePath(arena, io, base_dir, tr);
                            }
                        }
                    }
                }
                // Official AF3 JSON MSA fields (`unpairedMsa`, `pairedMsa`, `unpairedMsaPath`, `pairedMsaPath`)
                const af3_unpaired = if (pv.get("unpairedMsa")) |v| v.asString() else null;
                const af3_paired = if (pv.get("pairedMsa")) |v| v.asString() else null;
                if (try combineAf3Msa(arena, af3_paired, af3_unpaired)) |comb| {
                    msa_inline = comb;
                }
                if (msa_path == null) {
                    if (pv.get("unpairedMsaPath")) |vp| {
                        if (vp.asString()) |ps| {
                            if (ps.len > 0) msa_path = try resolvePath(arena, io, base_dir, ps);
                        }
                    }
                    if (msa_path == null) {
                        if (pv.get("pairedMsaPath")) |vp| {
                            if (vp.asString()) |ps| {
                                if (ps.len > 0) msa_path = try resolvePath(arena, io, base_dir, ps);
                            }
                        }
                    }
                }

                // Expand copies (`count: N` or `id: [A, B]`)
                const copies: usize = if (pv.get("count")) |cv| @intCast(@max(cv.asInt() orelse 1, 1)) else ids.len;
                for (0..copies) |ci| {
                    const cid = if (ci < ids.len)
                        ids[ci]
                    else
                        try std.fmt.allocPrint(arena, "{c}", .{@as(u8, 'A') + @as(u8, @intCast(entities.items.len % 26))});
                    const ent_idx = entities.items.len;
                    try entities.append(arena, .{
                        .chain_id = cid,
                        .kind = .protein,
                        .value = seq,
                        .msa_path = msa_path,
                        .msa_inline = msa_inline,
                        .cyclic = cyclic,
                    });

                    // Per-protein AF3 JSON `templates: [{mmcif / mmcifPath, queryIndices, templateIndices}]`
                    if (pv.get("templates")) |tv| {
                        if (tv.asArray()) |tarr| {
                            for (tarr) |titem| {
                                if (titem != .object) continue;
                                var tspec: TemplateSpec = .{
                                    .target_chain_idx = ent_idx,
                                    .query_indices = try parseU32Array(arena, titem.get("queryIndices")),
                                    .template_indices = try parseU32Array(arena, titem.get("templateIndices")),
                                };
                                if (titem.get("mmcif")) |mc| tspec.mmcif_inline = mc.asString();
                                if (titem.get("mmcifPath") orelse titem.get("cif") orelse titem.get("pdb") orelse titem.get("path")) |mp| {
                                    if (mp.asString()) |mps| {
                                        if (mps.len > 0) tspec.path = try resolvePath(arena, io, base_dir, mps);
                                    }
                                }
                                if (titem.get("template_id") orelse titem.get("template_chain")) |tc| {
                                    tspec.template_chain_id = tc.asString();
                                }
                                if (tspec.path != null or tspec.mmcif_inline != null) {
                                    try templates.append(arena, tspec);
                                }
                            }
                        }
                    }
                }
            } else if (entry.get("dna") orelse entry.get("dnaSequence")) |dv| {
                if (dv != .object) continue;
                const seq_raw = (dv.get("sequence") orelse return error.MissingNucleicSequence).asString() orelse return error.MissingNucleicSequence;
                var clean_seq: std.ArrayList(u8) = .empty;
                for (seq_raw) |ch| {
                    if (!std.ascii.isWhitespace(ch)) try clean_seq.append(arena, std.ascii.toUpper(ch));
                }
                const seq = try clean_seq.toOwnedSlice(arena);
                const ids = try parseIdList(arena, dv.get("id"), entities.items.len);
                const copies: usize = if (dv.get("count")) |cv| @intCast(@max(cv.asInt() orelse 1, 1)) else ids.len;
                for (0..copies) |ci| {
                    const cid = if (ci < ids.len) ids[ci] else try std.fmt.allocPrint(arena, "{c}", .{@as(u8, 'A') + @as(u8, @intCast(entities.items.len % 26))});
                    try entities.append(arena, .{ .chain_id = cid, .kind = .dna, .value = seq });
                }
            } else if (entry.get("rna") orelse entry.get("rnaSequence")) |rv| {
                if (rv != .object) continue;
                const seq_raw = (rv.get("sequence") orelse return error.MissingNucleicSequence).asString() orelse return error.MissingNucleicSequence;
                var clean_seq: std.ArrayList(u8) = .empty;
                for (seq_raw) |ch| {
                    if (!std.ascii.isWhitespace(ch)) try clean_seq.append(arena, std.ascii.toUpper(ch));
                }
                const seq = try clean_seq.toOwnedSlice(arena);
                const ids = try parseIdList(arena, rv.get("id"), entities.items.len);
                var msa_path: ?[]const u8 = null;
                var msa_inline: ?[]const u8 = null;
                if (rv.get("unpairedMsa")) |v| msa_inline = v.asString();
                if (rv.get("unpairedMsaPath") orelse rv.get("msa")) |v| {
                    if (v.asString()) |ps| if (ps.len > 0 and !std.mem.eql(u8, ps, "empty")) {
                        msa_path = try resolvePath(arena, io, base_dir, ps);
                    };
                }
                const copies: usize = if (rv.get("count")) |cv| @intCast(@max(cv.asInt() orelse 1, 1)) else ids.len;
                for (0..copies) |ci| {
                    const cid = if (ci < ids.len) ids[ci] else try std.fmt.allocPrint(arena, "{c}", .{@as(u8, 'A') + @as(u8, @intCast(entities.items.len % 26))});
                    try entities.append(arena, .{ .chain_id = cid, .kind = .rna, .value = seq, .msa_path = msa_path, .msa_inline = msa_inline });
                }
            } else if (entry.get("ligand")) |lv| {
                if (lv != .object) continue;
                const ids = try parseIdList(arena, lv.get("id"), entities.items.len);
                const copies: usize = if (lv.get("count")) |cv| @intCast(@max(cv.asInt() orelse 1, 1)) else ids.len;

                if (lv.get("smiles")) |sv| {
                    const smi = sv.asString() orelse return error.InvalidLigandSmiles;
                    for (0..copies) |ci| {
                        const cid = if (ci < ids.len) ids[ci] else try std.fmt.allocPrint(arena, "{c}", .{@as(u8, 'A') + @as(u8, @intCast(entities.items.len % 26))});
                        try entities.append(arena, .{ .chain_id = cid, .kind = .ligand_smiles, .value = smi });
                    }
                } else if (lv.get("ccd")) |cv| {
                    const code = cv.asString() orelse return error.InvalidLigandCcd;
                    for (0..copies) |ci| {
                        const cid = if (ci < ids.len) ids[ci] else try std.fmt.allocPrint(arena, "{c}", .{@as(u8, 'A') + @as(u8, @intCast(entities.items.len % 26))});
                        try entities.append(arena, .{ .chain_id = cid, .kind = .ligand_ccd, .value = code });
                    }
                } else if (lv.get("ccdCodes")) |ccv| {
                    // AF3 JSON `ccdCodes: ["ATP"]`
                    const carr = ccv.asArray() orelse return error.InvalidLigandCcd;
                    if (carr.len > 0) {
                        const code = carr[0].asString() orelse return error.InvalidLigandCcd;
                        for (0..copies) |ci| {
                            const cid = if (ci < ids.len) ids[ci] else try std.fmt.allocPrint(arena, "{c}", .{@as(u8, 'A') + @as(u8, @intCast(entities.items.len % 26))});
                            try entities.append(arena, .{ .chain_id = cid, .kind = .ligand_ccd, .value = code });
                        }
                    }
                }
            }
        }
    }

    // Helper: map chain_id string -> entity index
    const findChainIdx = struct {
        fn find(ents: []const EntitySpec, cid: []const u8) ?usize {
            for (ents, 0..) |e, i| {
                if (std.mem.eql(u8, e.chain_id, cid)) return i;
            }
            return null;
        }
    }.find;

    // Top-level `templates:` (Boltz-2 / zfold YAML)
    if (root.get("templates")) |tv| {
        if (tv.asArray()) |tarr| {
            for (tarr) |titem| {
                if (titem == .string) {
                    try templates.append(arena, .{ .path = try resolvePath(arena, io, base_dir, titem.string) });
                } else if (titem == .object) {
                    const path_val: ?Value = titem.get("cif") orelse titem.get("pdb") orelse titem.get("path") orelse titem.get("mmcifPath");
                    const path_raw = if (path_val) |pv| pv.asString() else null;
                    const inline_mc = if (titem.get("mmcif")) |mc| mc.asString() else null;
                    if (path_raw == null and inline_mc == null) continue;
                    const resolved = if (path_raw) |pr| try resolvePath(arena, io, base_dir, pr) else null;
                    const tmpl_cid = if (titem.get("template_id") orelse titem.get("template_chain")) |tc| tc.asString() else null;

                    if (titem.get("chain_id")) |cid_v| {
                        if (cid_v.asString()) |cs| {
                            try templates.append(arena, .{
                                .target_chain_idx = findChainIdx(entities.items, cs),
                                .template_chain_id = tmpl_cid,
                                .path = resolved,
                                .mmcif_inline = inline_mc,
                            });
                        } else if (cid_v.asArray()) |carr| {
                            for (carr) |citem| {
                                if (citem.asString()) |cs| {
                                    try templates.append(arena, .{
                                        .target_chain_idx = findChainIdx(entities.items, cs),
                                        .template_chain_id = tmpl_cid,
                                        .path = resolved,
                                        .mmcif_inline = inline_mc,
                                    });
                                }
                            }
                        }
                    } else {
                        try templates.append(arena, .{
                            .target_chain_idx = null,
                            .template_chain_id = tmpl_cid,
                            .path = resolved,
                            .mmcif_inline = inline_mc,
                        });
                    }
                }
            }
        }
    }

    // Parse covalent bonds, contacts, pockets (`constraints:` from Boltz-2 / zfold YAML, `bondedAtomPairs:` from AF3 JSON)
    var bonds: std.ArrayList(BondSpec) = .empty;
    var contacts: std.ArrayList(ContactSpec) = .empty;
    var pockets: std.ArrayList(PocketSpec) = .empty;

    if (root.get("bondedAtomPairs")) |bv| {
        if (bv.asArray()) |barr| {
            for (barr) |pair_v| {
                const pair = pair_v.asArray() orelse continue;
                if (pair.len < 2) continue;
                const a1 = try parseAtomRefTuple(arena, pair[0].asArray() orelse continue);
                const a2 = try parseAtomRefTuple(arena, pair[1].asArray() orelse continue);
                try bonds.append(arena, .{ .atom1 = a1, .atom2 = a2 });
            }
        }
    }

    if (root.get("constraints")) |cv| {
        if (cv.asArray()) |carr| {
            for (carr) |citem| {
                if (citem != .object) continue;
                if (citem.get("bond")) |bv| {
                    if (bv != .object) continue;
                    const a1 = try parseAtomRefTuple(arena, (bv.get("atom1") orelse continue).asArray() orelse continue);
                    const a2 = try parseAtomRefTuple(arena, (bv.get("atom2") orelse continue).asArray() orelse continue);
                    const dist = if (bv.get("distance")) |dv| dv.asFloat() else null;
                    try bonds.append(arena, .{ .atom1 = a1, .atom2 = a2, .distance = dist });
                } else if (citem.get("contact")) |ctv| {
                    if (ctv != .object) continue;
                    const t1 = (ctv.get("token1") orelse continue).asArray() orelse continue;
                    const t2 = (ctv.get("token2") orelse continue).asArray() orelse continue;
                    if (t1.len < 2 or t2.len < 2) continue;
                    const c1 = t1[0].asString() orelse continue;
                    const r1 = t1[1].asInt() orelse continue;
                    const c2 = t2[0].asString() orelse continue;
                    const r2 = t2[1].asInt() orelse continue;
                    if (r1 <= 0 or r2 <= 0) continue;
                    const max_d = if (ctv.get("max_distance")) |md| md.asFloat() orelse 8.0 else 8.0;
                    try contacts.append(arena, .{
                        .chain1 = try arena.dupe(u8, c1),
                        .res1 = @intCast(r1),
                        .chain2 = try arena.dupe(u8, c2),
                        .res2 = @intCast(r2),
                        .max_distance = max_d,
                    });
                } else if (citem.get("pocket")) |pv| {
                    if (pv != .object) continue;
                    const binder = (pv.get("binder") orelse continue).asString() orelse continue;
                    const max_d = if (pv.get("max_distance")) |md| md.asFloat() orelse 6.0 else 6.0;
                    const carr_p = (pv.get("contacts") orelse continue).asArray() orelse continue;
                    var p_chains: std.ArrayList([]const u8) = .empty;
                    var p_res: std.ArrayList(u32) = .empty;
                    for (carr_p) |tok_v| {
                        const tok = tok_v.asArray() orelse continue;
                        if (tok.len < 2) continue;
                        const pc = tok[0].asString() orelse continue;
                        const pr = tok[1].asInt() orelse continue;
                        if (pr <= 0) continue;
                        try p_chains.append(arena, try arena.dupe(u8, pc));
                        try p_res.append(arena, @intCast(pr));
                    }
                    if (p_chains.items.len > 0) {
                        try pockets.append(arena, .{
                            .binder_chain = try arena.dupe(u8, binder),
                            .pocket_chains = try p_chains.toOwnedSlice(arena),
                            .pocket_res = try p_res.toOwnedSlice(arena),
                            .max_distance = max_d,
                        });
                    }
                }
            }
        }
    }

    // Properties (Boltz-2 `properties: [{affinity: {binder: L}}]`) & top-level `affinity: true`
    if (root.get("properties")) |pv| {
        if (pv.asArray()) |parr| {
            for (parr) |pitem| {
                if (pitem != .object) continue;
                if (pitem.get("affinity")) |av| {
                    spec.affinity = true;
                    if (av == .object) {
                        if (av.get("binder")) |bv| spec.affinity_binder = bv.asString();
                    }
                }
            }
        }
    }
    if (root.get("affinity")) |av| {
        if (av.asBool()) |b| {
            spec.affinity = b;
        } else if (av == .object) {
            spec.affinity = true;
            if (av.get("binder")) |bv| spec.affinity_binder = bv.asString();
        }
    }

    // zfold-native directives (`inpaint`, `restraints`, `symmetry`, `screen`)
    if (root.get("inpaint")) |iv| {
        if (iv.asString()) |s| {
            spec.inpaint_path = try resolvePath(arena, io, base_dir, s);
        } else if (iv == .object) {
            if (iv.get("path") orelse iv.get("structure")) |ps| {
                if (ps.asString()) |s| spec.inpaint_path = try resolvePath(arena, io, base_dir, s);
            }
        }
    }
    if (root.get("restraints")) |rv| {
        if (rv.asString()) |s| spec.restraints_path = try resolvePath(arena, io, base_dir, s);
    }
    if (root.get("symmetry")) |sv| {
        if (sv.asString()) |s| {
            spec.symmetry = s;
        } else if (sv == .object) {
            if (sv.get("group")) |g| spec.symmetry = g.asString();
            if (sv.get("lattice")) |l| if (l.asInt()) |iv| if (iv > 0) {
                spec.sym_lattice = @intCast(iv);
            };
            if (sv.get("copies")) |cp| if (cp.asInt()) |iv| if (iv > 0) {
                spec.sym_copies = @intCast(iv);
            };
            if (sv.get("rounds")) |rd| if (rd.asInt()) |iv| if (iv >= 0) {
                spec.sym_rounds = @intCast(iv);
            };
        }
    }
    if (root.get("screen")) |sv| {
        if (sv.asString()) |s| {
            spec.screen_path = try resolvePath(arena, io, base_dir, s);
        } else if (sv == .object) {
            if (sv.get("library") orelse sv.get("path")) |lp| {
                if (lp.asString()) |s| spec.screen_path = try resolvePath(arena, io, base_dir, s);
            }
            if (sv.get("genfree")) |gf| spec.screen_genfree = gf.asBool() orelse false;
        }
    }

    spec.entities = try entities.toOwnedSlice(arena);
    spec.templates = try templates.toOwnedSlice(arena);
    spec.bonds = try bonds.toOwnedSlice(arena);
    spec.contacts = try contacts.toOwnedSlice(arena);
    spec.pockets = try pockets.toOwnedSlice(arena);
    return spec;
}

/// Parse a unified YAML or AF3/zfold JSON string into a `JobSpec` (arena-allocated).
pub fn parseSpecText(arena: Allocator, io: ?std.Io, text: []const u8, path_hint: []const u8) !JobSpec {
    const trimmed = std.mem.trimStart(u8, text, " \t\r\n");
    const is_json = std.mem.endsWith(u8, path_hint, ".json") or
        (trimmed.len > 0 and (trimmed[0] == '{' or trimmed[0] == '['));
    const base_dir = std.fs.path.dirname(path_hint) orelse ".";
    const root_val = if (is_json) try parseJson(arena, text) else try parseYaml(arena, text);
    return try decodeRootValue(arena, io, root_val, is_json, base_dir);
}

/// Read and parse a `.yaml`, `.yml`, or `.json` input specification file.
pub fn loadSpecFile(arena: Allocator, io: std.Io, path: []const u8) !JobSpec {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
    return try parseSpecText(arena, io, raw, path);
}

/// Infer ideal covalent bond length (in Angstroms) between two atom names/elements.
pub fn inferCovalentBondDistance(elem1: u8, name1: []const u8, elem2: u8, name2: []const u8) f64 {
    // Peptide C-N bond
    if ((std.mem.eql(u8, name1, "C") and std.mem.eql(u8, name2, "N")) or
        (std.mem.eql(u8, name1, "N") and std.mem.eql(u8, name2, "C")))
    {
        return 1.33;
    }
    const a = @min(elem1, elem2);
    const b = @max(elem1, elem2);
    if (a == 16 and b == 16) return 2.05; // S-S disulfide
    if (a == 6 and b == 16) return 1.82; // C-S thioether / covalent Cys
    if (a == 6 and b == 7) return 1.46; // C-N
    if (a == 6 and b == 8) return 1.43; // C-O
    if (a == 6 and b == 6) return 1.54; // C-C
    if (a == 8 and b == 15) return 1.60; // P-O
    return 1.54;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parse Boltz-2 unified YAML with cyclic, bonds, pockets, templates, affinity, models" {
    var arena_impl = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    const yaml_text =
        \\version: 1
        \\name: strep_biotin_job
        \\models: [af3, boltz2, chai1]
        \\precision: bf16
        \\steps: 50
        \\recycles: 3
        \\sequences:
        \\  - protein:
        \\      id: [A, B]
        \\      sequence: ACDEFGHIK
        \\      cyclic: true
        \\      msa: empty
        \\  - ligand:
        \\      id: L
        \\      smiles: "OC(=O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12"
        \\constraints:
        \\  - bond:
        \\      atom1: [A, 2, SG]
        \\      atom2: [B, 2, SG]
        \\  - pocket:
        \\      binder: L
        \\      contacts: [[A, 3], [A, 5]]
        \\      max_distance: 5.5
        \\  - contact:
        \\      token1: [A, 1]
        \\      token2: [B, 9]
        \\      max_distance: 7.0
        \\templates:
        \\  - cif: ref.cif
        \\    chain_id: A
        \\properties:
        \\  - affinity:
        \\      binder: L
        \\
    ;

    const spec = try parseSpecText(arena, null, yaml_text, "job.yaml");
    try std.testing.expectEqual(Dialect.boltz_yaml, spec.dialect);
    try std.testing.expectEqualStrings("strep_biotin_job", spec.name.?);
    try std.testing.expectEqual(@as(usize, 3), spec.models.len);
    try std.testing.expectEqualStrings("af3", spec.models[0]);
    try std.testing.expectEqualStrings("boltz2", spec.models[1]);
    try std.testing.expectEqualStrings("chai1", spec.models[2]);
    try std.testing.expectEqualStrings("bf16", spec.precision.?);
    try std.testing.expectEqual(@as(u32, 50), spec.steps.?);

    try std.testing.expectEqual(@as(usize, 3), spec.entities.len);
    try std.testing.expectEqualStrings("A", spec.entities[0].chain_id);
    try std.testing.expectEqualStrings("B", spec.entities[1].chain_id);
    try std.testing.expect(spec.entities[0].cyclic);
    try std.testing.expect(spec.entities[1].cyclic);
    try std.testing.expectEqual(EntityKind.ligand_smiles, spec.entities[2].kind);
    try std.testing.expectEqualStrings("L", spec.entities[2].chain_id);

    try std.testing.expectEqual(@as(usize, 1), spec.bonds.len);
    try std.testing.expectEqualStrings("SG", spec.bonds[0].atom1.atom_name);
    try std.testing.expectEqual(@as(u32, 2), spec.bonds[0].atom2.res_idx);

    try std.testing.expectEqual(@as(usize, 1), spec.pockets.len);
    try std.testing.expectEqualStrings("L", spec.pockets[0].binder_chain);
    try std.testing.expectEqual(@as(usize, 2), spec.pockets[0].pocket_res.len);
    try std.testing.expectApproxEqAbs(@as(f64, 5.5), spec.pockets[0].max_distance, 1e-6);

    try std.testing.expectEqual(@as(usize, 1), spec.contacts.len);
    try std.testing.expectEqual(@as(u32, 9), spec.contacts[0].res2);

    try std.testing.expectEqual(@as(usize, 1), spec.templates.len);
    try std.testing.expectEqual(@as(?usize, 0), spec.templates[0].target_chain_idx);
    try std.testing.expectEqualStrings("ref.cif", spec.templates[0].path.?);

    try std.testing.expect(spec.affinity);
    try std.testing.expectEqualStrings("L", spec.affinity_binder.?);
}

test "parse official AlphaFold 3 JSON with inline MSA, templates, and bondedAtomPairs" {
    var arena_impl = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    const af3_json =
        \\{
        \\  "name": "zafdb_demo",
        \\  "dialect": "alphafold3",
        \\  "version": 4,
        \\  "modelSeeds": [42, 43],
        \\  "sequences": [
        \\    {
        \\      "protein": {
        \\        "id": "A",
        \\        "sequence": "MQIFVKTLTG",
        \\        "unpairedMsa": ">q\nMQIFVKTLTG\n>h1\nMQIFIKTLTG\n",
        \\        "pairedMsa": "",
        \\        "templates": [
        \\          {
        \\            "mmcif": "data_t\nloop_\n_atom_site.group_PDB\n",
        \\            "queryIndices": [0, 1, 2],
        \\            "templateIndices": [0, 1, 2]
        \\          }
        \\        ]
        \\      }
        \\    },
        \\    {
        \\      "rna": {
        \\        "id": "R",
        \\        "sequence": "GGGCCC"
        \\      }
        \\    },
        \\    {
        \\      "ligand": {
        \\        "id": "L",
        \\        "ccdCodes": ["ATP"]
        \\      }
        \\    }
        \\  ],
        \\  "bondedAtomPairs": [
        \\    [["A", 1, "CA"], ["L", 1, "PG"]]
        \\  ]
        \\}
    ;

    const spec = try parseSpecText(arena, null, af3_json, "zafdb_demo.json");
    try std.testing.expectEqual(Dialect.af3_json, spec.dialect);
    try std.testing.expectEqual(@as(u64, 42), spec.seed.?);
    try std.testing.expectEqual(@as(u32, 2), spec.num_samples.?);
    try std.testing.expectEqual(@as(usize, 3), spec.entities.len);
    try std.testing.expect(spec.entities[0].msa_inline != null);
    try std.testing.expectEqual(EntityKind.rna, spec.entities[1].kind);
    try std.testing.expectEqual(EntityKind.ligand_ccd, spec.entities[2].kind);
    try std.testing.expectEqualStrings("ATP", spec.entities[2].value);
    try std.testing.expectEqual(@as(usize, 1), spec.templates.len);
    try std.testing.expectEqual(@as(usize, 3), spec.templates[0].query_indices.len);
    try std.testing.expectEqual(@as(usize, 1), spec.bonds.len);
    try std.testing.expectEqualStrings("PG", spec.bonds[0].atom2.atom_name);
}
