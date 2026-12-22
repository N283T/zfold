//! ShellFold++ Pure-Zig Symmetry-Guided Macromolecular Assembly Engine.
//!
//! Inspired by Anthropic's ShellFold (`uplifting-biomolecular-modeling/shell_fold`),
//! generalized in pure Zig + Apple Metal to work across all 5 diffusion models in `zfold`
//! (`boltz2`, `chai1`, `protenix2`, `esmfold2`, `bioemu2`) and all quantization modes
//! (`--bf16`, `--q8`, `--q4`), with support for ligands and nucleic acids:
//!
//! 1. Exact symmetry group generators (`C<n>`, `D<n>`, `T`, `O`, `I`, and Helical `H`)
//!    with group multiplication tables (`relative[a][b]`).
//! 2. Multi-start robust Gauss-Newton SE(3) symmetry-axis pose solver (`fitSymmetryFromOligomer`):
//!    fits observed inter-subunit interfaces from a small oligomer prediction onto the
//!    canonical symmetry axes of group `G`, ranking poses by interface fit and full-assembly
//!    steric clash freedom.
//! 3. `SymmetryGlue`: step-by-step symmetry projection hooked directly into diffusion
//!    sampling (`x_0_hat` -> rigid crop alignment -> symmetrized ASU average -> projection
//!    back to all `K` contacting neighborhood copies).
//! 4. Whole-assembly judge (`evaluateAssembly`): interface contact graph connectivity
//!    (`weakest_interface`), full-assembly Cα clash rate, shell radius & thickness.
//! 5. Full-assembly mmCIF writer (`writeAssemblyCif`) supporting 60+ chains with standard
//!    multi-character mmCIF chain identifiers (`A..Z, AA..ZZ`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const boltz2 = @import("boltz2.zig");
const rgi = @import("rgi.zig");

pub const Mat3 = [3][3]f64;
pub const Vec3 = [3]f64;

pub const HelixParams = struct {
    twist_deg: f64 = 22.03,
    rise: f64 = 1.41,
    order: u32 = 1,
    dyad: bool = false,
    steps: u32 = 7, // generates steps in [-steps..+steps] -> (2*steps+1) * order * (1+dyad) copies
};

pub const GroupKind = union(enum) {
    C: u32, // Cyclic C_n (n >= 1)
    D: u32, // Dihedral D_n (n >= 2)
    T, // Tetrahedral (12)
    O, // Octahedral (24)
    I, // Icosahedral (60)
    H: HelixParams, // Helical filament/tube
    CK: u32, // Caspar-Klug hexagonal-net local patch for triangulation number T (60 local ops)
};

pub const CasparKlugHK = struct {
    h: u32,
    k: u32,
};

/// Return Caspar-Klug indices `(h, k)` with `h >= k >= 0` such that `h^2 + h*k + k^2 == T`,
/// or `null` if `T` is not a valid Caspar-Klug triangulation number (`1, 3, 4, 7, 9, 12, 13, ...`).
pub fn latticeHK(T: u32) ?CasparKlugHK {
    if (T == 0) return null;
    var h: u32 = 1;
    while (h <= T) : (h += 1) {
        if (h * h > T) break;
        var k: u32 = 0;
        while (k <= h) : (k += 1) {
            if (h * h + h * k + k * k == T) return .{ .h = h, .k = k };
        }
    }
    return null;
}

/// True when `T` is chiral (`0 < k < h`, e.g. `T = 7, 13, 19, 21, ...`), where `laevo` and `dextro` differ.
pub fn isHanded(T: u32) bool {
    const hk = latticeHK(T) orelse return false;
    return hk.k > 0 and hk.k < hk.h;
}

pub const SymmetryGroup = struct {
    allocator: Allocator,
    kind: GroupKind,
    name: []u8,
    ops: []Mat3, // [G] proper 3x3 rotations, ops[0] = I
    shifts: []Vec3, // [G] translations (0 for point groups, [0,0,step*rise] for H)
    relative: []u32, // [G * G] index of ops[a]^T @ ops[b] (or G if outside truncated helix window)
    is_cyclic: bool,
    is_helical: bool,
    is_ck: bool = false,

    pub fn parseSpec(spec: []const u8, helix_opts: HelixParams) !GroupKind {
        const s = std.mem.trim(u8, spec, " \t\r\n");
        if (s.len == 0) return error.InvalidSymmetryGroup;
        const c0 = std.ascii.toUpper(s[0]);
        if (s.len == 1) {
            return switch (c0) {
                'T' => .T,
                'O' => .O,
                'I' => .I,
                'H' => .{ .H = helix_opts },
                else => error.InvalidSymmetryGroup,
            };
        }
        if (c0 == 'C') {
            const n = std.fmt.parseInt(u32, s[1..], 10) catch return error.InvalidSymmetryGroup;
            if (n < 1 or n > 120) return error.InvalidSymmetryGroup;
            return .{ .C = n };
        }
        if (c0 == 'D') {
            const n = std.fmt.parseInt(u32, s[1..], 10) catch return error.InvalidSymmetryGroup;
            if (n < 2 or n > 120) return error.InvalidSymmetryGroup;
            return .{ .D = n };
        }
        return error.InvalidSymmetryGroup;
    }

    pub fn init(allocator: Allocator, kind: GroupKind) !SymmetryGroup {
        var ops_list: std.ArrayList(Mat3) = .empty;
        errdefer ops_list.deinit(allocator);
        var shifts_list: std.ArrayList(Vec3) = .empty;
        errdefer shifts_list.deinit(allocator);

        var name_buf: [64]u8 = undefined;
        var name_slice: []const u8 = "";
        var is_cyclic = false;
        var is_helical = false;
        var is_ck = false;

        switch (kind) {
            .C => |n| {
                name_slice = try std.fmt.bufPrint(&name_buf, "C{d}", .{n});
                is_cyclic = true;
                for (0..n) |k| {
                    const ang = 2.0 * std.math.pi * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n));
                    try ops_list.append(allocator, rotZ(ang));
                    try shifts_list.append(allocator, .{ 0, 0, 0 });
                }
            },
            .D => |n| {
                name_slice = try std.fmt.bufPrint(&name_buf, "D{d}", .{n});
                // Identity + C_n rotations around z
                for (0..n) |k| {
                    const ang = 2.0 * std.math.pi * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n));
                    try ops_list.append(allocator, rotZ(ang));
                    try shifts_list.append(allocator, .{ 0, 0, 0 });
                }
                // n twofold flips: R_z(2*pi*k/n) @ diag(1, -1, -1)
                const flip = Mat3{ .{ 1, 0, 0 }, .{ 0, -1, 0 }, .{ 0, 0, -1 } };
                for (0..n) |k| {
                    const ang = 2.0 * std.math.pi * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n));
                    try ops_list.append(allocator, matMul3(rotZ(ang), flip));
                    try shifts_list.append(allocator, .{ 0, 0, 0 });
                }
            },
            .T => {
                name_slice = "T";
                // Generate tetrahedral group (12) from 3-fold about (1,1,1) and 2-fold about z
                const g1 = rotAxisAngle(.{ 1, 1, 1 }, 2.0 * std.math.pi / 3.0);
                const g2 = rotAxisAngle(.{ 0, 0, 1 }, std.math.pi);
                try generatePointGroup(allocator, &ops_list, &.{ g1, g2 });
                for (0..ops_list.items.len) |_| try shifts_list.append(allocator, .{ 0, 0, 0 });
            },
            .O => {
                name_slice = "O";
                // Generate octahedral group (24) from 4-fold about z and 3-fold about (1,1,1)
                const g1 = rotAxisAngle(.{ 0, 0, 1 }, std.math.pi / 2.0);
                const g2 = rotAxisAngle(.{ 1, 1, 1 }, 2.0 * std.math.pi / 3.0);
                try generatePointGroup(allocator, &ops_list, &.{ g1, g2 });
                for (0..ops_list.items.len) |_| try shifts_list.append(allocator, .{ 0, 0, 0 });
            },
            .I => {
                name_slice = "I";
                // Generate icosahedral group (60) from 5-fold about z and adjacent 2-fold
                // Exact angle between 5-fold and 2-fold in I: cos(theta) = cos(pi/3) / sin(pi/5)
                const c = @cos(std.math.pi / 3.0) / @sin(std.math.pi / 5.0);
                const s = @sqrt(@max(0.0, 1.0 - c * c));
                const g5 = rotAxisAngle(.{ 0, 0, 1 }, 2.0 * std.math.pi / 5.0);
                const g2 = rotAxisAngle(.{ s, 0, c }, std.math.pi);
                try generatePointGroup(allocator, &ops_list, &.{ g5, g2 });
                for (0..ops_list.items.len) |_| try shifts_list.append(allocator, .{ 0, 0, 0 });
            },
            .H => |hp| {
                name_slice = try std.fmt.bufPrint(&name_buf, "H(tw={d:.1},r={d:.2},C{d}{s})", .{
                    hp.twist_deg, hp.rise, hp.order, if (hp.dyad) ",D2" else "",
                });
                is_helical = true;
                is_cyclic = !hp.dyad;
                const twist_rad = hp.twist_deg * std.math.pi / 180.0;
                const ord: usize = @max(hp.order, 1);
                const n_over: usize = if (hp.dyad) 2 else 1;
                const flip = Mat3{ .{ 1, 0, 0 }, .{ 0, -1, 0 }, .{ 0, 0, -1 } };
                // Order steps by distance from 0: 0, +1, -1, +2, -2, ... so op 0 is always identity!
                const max_s: i32 = @intCast(hp.steps);
                var step_order: std.ArrayList(i32) = .empty;
                defer step_order.deinit(allocator);
                try step_order.append(allocator, 0);
                var k: i32 = 1;
                while (k <= max_s) : (k += 1) {
                    try step_order.append(allocator, k);
                    try step_order.append(allocator, -k);
                }
                for (step_order.items) |st| {
                    for (0..ord) |turn| {
                        for (0..n_over) |over| {
                            const ang = @as(f64, @floatFromInt(st)) * twist_rad +
                                @as(f64, @floatFromInt(turn)) * 2.0 * std.math.pi / @as(f64, @floatFromInt(ord));
                            const Rz = rotZ(ang);
                            const R = if (over == 1) matMul3(Rz, flip) else Rz;
                            try ops_list.append(allocator, R);
                            try shifts_list.append(allocator, .{ 0, 0, @as(f64, @floatFromInt(st)) * hp.rise });
                        }
                    }
                }
            },
            .CK => |T| {
                const hk = latticeHK(T) orelse return error.InvalidCasparKlugT;
                name_slice = try std.fmt.bufPrint(&name_buf, "I(T={d},h={d},k={d})", .{ T, hk.h, hk.k });
                is_ck = true;
                try buildCasparKlugPatchOps(allocator, T, &ops_list);
                for (0..ops_list.items.len) |_| try shifts_list.append(allocator, .{ 0, 0, 0 });
            },
        }

        // Ensure identity is at index 0 (already true for C/D/H/CK; sort by trace descending for T/O/I)
        if (!is_helical and !is_ck) {
            var best_id: usize = 0;
            var best_tr: f64 = -10.0;
            for (ops_list.items, 0..) |R, i| {
                const tr = R[0][0] + R[1][1] + R[2][2];
                if (tr > best_tr) {
                    best_tr = tr;
                    best_id = i;
                }
            }
            if (best_id != 0) {
                std.mem.swap(Mat3, &ops_list.items[0], &ops_list.items[best_id]);
                std.mem.swap(Vec3, &shifts_list.items[0], &shifts_list.items[best_id]);
            }
        }

        const G = ops_list.items.len;
        const ops = try ops_list.toOwnedSlice(allocator);
        errdefer allocator.free(ops);
        const shifts = try shifts_list.toOwnedSlice(allocator);
        errdefer allocator.free(shifts);
        const name = try allocator.dupe(u8, name_slice);
        errdefer allocator.free(name);

        // Compute relative[a * G + b] = index g such that (ops[a], shifts[a])^-1 o (ops[b], shifts[b]) == (ops[g], shifts[g])
        const relative = try allocator.alloc(u32, G * G);
        errdefer allocator.free(relative);
        for (0..G) |a| {
            const RaT = matT3(ops[a]);
            for (0..G) |b| {
                const Rrel = matMul3(RaT, ops[b]);
                const trel = matVec3(RaT, sub3(shifts[b], shifts[a]));
                var best_g: u32 = @intCast(G); // sentinel = out of truncated window
                var best_err: f64 = 1e-3;
                for (0..G) |g| {
                    const err = matFrobDist(Rrel, ops[g]) + vecDist3(trel, shifts[g]);
                    if (err < best_err) {
                        best_err = err;
                        best_g = @intCast(g);
                    }
                }
                relative[a * G + b] = best_g;
            }
        }

        return .{
            .allocator = allocator,
            .kind = kind,
            .name = name,
            .ops = ops,
            .shifts = shifts,
            .relative = relative,
            .is_cyclic = is_cyclic,
            .is_helical = is_helical,
            .is_ck = is_ck,
        };
    }

    pub fn deinit(self: *SymmetryGroup) void {
        self.allocator.free(self.name);
        self.allocator.free(self.ops);
        self.allocator.free(self.shifts);
        self.allocator.free(self.relative);
        self.* = undefined;
    }

    /// Recommended number of oligomer copies for initial interface discovery & refinement crops.
    pub fn defaultCropCopies(self: *const SymmetryGroup) u32 {
        return switch (self.kind) {
            .C => |n| @min(n, 3),
            .D => |n| @min(2 * n, 4),
            .T => 4,
            .O => 4,
            .I => 5,
            .H => 4,
            .CK => 5,
        };
    }

    /// Representative non-identity generator / neighbor operators for rapid pose fitting.
    /// For point groups with G <= 60 we evaluate all non-identity ops (exact!).
    pub fn fitOps(self: *const SymmetryGroup, allocator: Allocator) ![]usize {
        var list: std.ArrayList(usize) = .empty;
        errdefer list.deinit(allocator);
        const cap: usize = @min(self.ops.len, 60);
        for (1..cap) |g| {
            try list.append(allocator, g);
        }
        return list.toOwnedSlice(allocator);
    }

    /// Apply operator `g` to point `p`: `ops[g] @ p + shifts[g]`.
    pub inline fn apply(self: *const SymmetryGroup, g: usize, p: Vec3) Vec3 {
        return add3(matVec3(self.ops[g], p), self.shifts[g]);
    }

    /// Apply inverse of operator `g` to point `p`: `ops[g]^T @ (p - shifts[g])`.
    pub inline fn applyInv(self: *const SymmetryGroup, g: usize, p: Vec3) Vec3 {
        return matVec3(matT3(self.ops[g]), sub3(p, self.shifts[g]));
    }
};

// ============================================================================
// Multi-Start Robust SE(3) Symmetry-Axis Pose Solver
// ============================================================================

pub const FittedAssembly = struct {
    allocator: Allocator,
    asu_coords: []f32, // [N_asu * 3] asymmetric unit coords in canonical symmetry frame
    crop_ops: []u32, // [K] symmetry op index assigned to each oligomer copy (crop_ops[0] = 0)
    fit_rmsd: f32, // RMSD of oligomer interface copies vs exact symmetry ops
    clash_frac: f32, // fraction of ASU CA atoms clashing (< 3.5 A) with any symmetry copy
    score: f32,

    pub fn deinit(self: *FittedAssembly) void {
        self.allocator.free(self.asu_coords);
        self.allocator.free(self.crop_ops);
        self.* = undefined;
    }
};

const InterfacePair = struct {
    chain_a: usize,
    chain_b: usize,
    weight: f64,
    ca_a: []Vec3, // [M] sampled CA coords of chain_a (oligomer frame)
    ca_b: []Vec3, // [M] sampled CA coords of chain_b (oligomer frame)
};

/// Extract asymmetric unit Cα atom indices (and Cβ fallback to Cα) from `asu_atoms`.
pub fn extractCaCbIndices(allocator: Allocator, asu_atoms: []const boltz2.AtomRecord) !struct { ca: []u32, cb: []u32 } {
    var ca_list: std.ArrayList(u32) = .empty;
    errdefer ca_list.deinit(allocator);
    var cb_list: std.ArrayList(u32) = .empty;
    errdefer cb_list.deinit(allocator);

    var i: usize = 0;
    while (i < asu_atoms.len) {
        const a = asu_atoms[i];
        if (a.is_het) {
            i += 1;
            continue;
        }
        var ca_i: ?u32 = null;
        var cb_i: ?u32 = null;
        var first_i: u32 = @intCast(i);
        while (i < asu_atoms.len and !asu_atoms[i].is_het and asu_atoms[i].chain_id == a.chain_id and asu_atoms[i].resseq == a.resseq) : (i += 1) {
            const nm = asu_atoms[i].atomName();
            if (std.mem.eql(u8, nm, "CA")) ca_i = @intCast(i) else if (std.mem.eql(u8, nm, "CB")) cb_i = @intCast(i) else if (std.mem.eql(u8, nm, "C1'")) first_i = @intCast(i);
        }
        const ca = ca_i orelse first_i;
        try ca_list.append(allocator, ca);
        try cb_list.append(allocator, cb_i orelse ca);
    }
    return .{
        .ca = try ca_list.toOwnedSlice(allocator),
        .cb = try cb_list.toOwnedSlice(allocator),
    };
}

/// Fit an oligomer prediction (`K` identical copies of an ASU of `n_asu_atoms` atoms each,
/// stored contiguously in `oligo_coords[0 .. K * n_asu_atoms * 3]`) into the canonical
/// symmetry frame of `group`.
///
/// Uses multi-start robust Gauss-Newton / IRLS (matching ShellFold `axes.posed`) over
/// `n_starts` random SO(3) + radial initializations, followed by full-assembly clash scoring
/// across all `|G|` symmetry copies!
pub fn fitSymmetryFromOligomer(
    allocator: Allocator,
    group: *const SymmetryGroup,
    asu_atoms: []const boltz2.AtomRecord,
    oligo_coords: []const f32,
    k_copies: usize,
    seed: u64,
    n_starts: usize,
) !FittedAssembly {
    const n_asu = asu_atoms.len;
    if (k_copies < 2 or oligo_coords.len < k_copies * n_asu * 3) return error.InvalidOligomerInput;

    const idx = try extractCaCbIndices(allocator, asu_atoms);
    defer allocator.free(idx.ca);
    defer allocator.free(idx.cb);
    const n_res = idx.ca.len;
    if (n_res < 3) return error.TooFewResidues;

    // Extract Cα coordinates for each copy c in 0..k_copies, centered on copy 0's centroid
    const copy_ca = try allocator.alloc([]Vec3, k_copies);
    defer {
        for (copy_ca) |arr| allocator.free(arr);
        allocator.free(copy_ca);
    }
    for (0..k_copies) |c| {
        copy_ca[c] = try allocator.alloc(Vec3, n_res);
        const base = c * n_asu;
        for (idx.ca, 0..) |ai, r| {
            const o = (base + ai) * 3;
            copy_ca[c][r] = .{ oligo_coords[o], oligo_coords[o + 1], oligo_coords[o + 2] };
        }
    }

    // Center all copies around copy 0's centroid for numerical conditioning
    var c0_mean: Vec3 = .{ 0, 0, 0 };
    for (copy_ca[0]) |p| c0_mean = add3(c0_mean, p);
    c0_mean = mul3(c0_mean, 1.0 / @as(f64, @floatFromInt(n_res)));
    for (0..k_copies) |c| {
        for (copy_ca[c]) |*p| p.* = sub3(p.*, c0_mean);
    }

    // Pick up to 24 evenly spaced Cα anchor points per chain for ultra-fast Gauss-Newton
    const m_sub: usize = @min(n_res, 24);
    const sub_idx = try allocator.alloc(usize, m_sub);
    defer allocator.free(sub_idx);
    for (0..m_sub) |k| {
        sub_idx[k] = (k * n_res + n_res / 2) / m_sub;
        if (sub_idx[k] >= n_res) sub_idx[k] = n_res - 1;
    }

    // Compute contact weight between copy 0 and every other copy c (1..k_copies)
    var pairs: std.ArrayList(InterfacePair) = .empty;
    defer {
        for (pairs.items) |pr| {
            allocator.free(pr.ca_a);
            allocator.free(pr.ca_b);
        }
        pairs.deinit(allocator);
    }

    // Use all pairs (0, c) so every copy c is explained by an op g_c applied to copy 0!
    for (1..k_copies) |c| {
        var contacts: f64 = 0.0;
        for (0..n_res) |i| {
            const pa = copy_ca[0][i];
            for (0..n_res) |j| {
                const d2 = distSq3(pa, copy_ca[c][j]);
                if (d2 < 100.0) contacts += 1.0; // within 10 A
            }
        }
        const w = @max(contacts, 1.0);
        const ca_a = try allocator.alloc(Vec3, m_sub);
        errdefer allocator.free(ca_a);
        const ca_b = try allocator.alloc(Vec3, m_sub);
        errdefer allocator.free(ca_b);
        for (0..m_sub) |k| {
            ca_a[k] = copy_ca[0][sub_idx[k]];
            ca_b[k] = copy_ca[c][sub_idx[k]];
        }
        try pairs.append(allocator, .{ .chain_a = 0, .chain_b = c, .weight = w, .ca_a = ca_a, .ca_b = ca_b });
    }

    const fit_ops = try group.fitOps(allocator);
    defer allocator.free(fit_ops);
    if (fit_ops.len == 0) return error.TrivialSymmetryGroup;

    // Estimate characteristic shell/ring radius from ASU volume and group size |G|
    const G: f64 = @floatFromInt(group.ops.len);
    const asu_rad = std.math.pow(f64, 135.0 * @as(f64, @floatFromInt(n_res)), 1.0 / 3.0);
    const est_radius: f64 = switch (group.kind) {
        .C => |n| @max(asu_rad * @as(f64, @floatFromInt(n)) / (2.0 * std.math.pi), asu_rad * 0.6),
        .D => |n| @max(asu_rad * @as(f64, @floatFromInt(n)) / (2.0 * std.math.pi), asu_rad * 0.7),
        .T, .O, .I => asu_rad * @sqrt(G / 10.0),
        .CK => |T| asu_rad * @sqrt(6.0 * @as(f64, @floatFromInt(T))),
        .H => |hp| blk: {
            const ord = @as(f64, @floatFromInt(@max(hp.order, 1)));
            const mult = ord * (if (hp.dyad) @as(f64, 2.0) else @as(f64, 1.0));
            const area_r = std.math.pow(f64, 135.0 * @as(f64, @floatFromInt(n_res)), 2.0 / 3.0) * mult / @max(2.0 * std.math.pi * @abs(hp.rise), 1.0);
            break :blk std.math.clamp(area_r, asu_rad * 0.4, asu_rad * 6.0);
        },
    };

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    const n_pairs = pairs.items.len;
    const assigned_ops = try allocator.alloc(usize, n_pairs);
    defer allocator.free(assigned_ops);
    const best_assigned = try allocator.alloc(usize, n_pairs);
    defer allocator.free(best_assigned);
    @memset(best_assigned, fit_ops[0]);

    var best_Q: Mat3 = eye3();
    var best_s: Vec3 = if (group.is_ck) .{ 0, 0, est_radius } else .{ est_radius, 0, 0 };
    var best_total_score: f64 = -std.math.inf(f64);
    var best_fit_rmsd: f64 = 999.0;
    var best_clash: f64 = 1.0;

    // Build informed closed-form starts from observed pairs of relative transforms (2-axis exact solver!)
    const PoseCand = struct { Q: Mat3, s: Vec3 };
    var init_poses: std.ArrayList(PoseCand) = .empty;
    defer init_poses.deinit(allocator);

    // Precompute observed (R, t, rotvec, angle) for each pair
    const ObsRel = struct { R: Mat3, t: Vec3, rv: Vec3, ang: f64, axis: Vec3 };
    const obs_rels = try allocator.alloc(ObsRel, n_pairs);
    defer allocator.free(obs_rels);
    for (pairs.items, 0..) |pr, pi| {
        const rt = kabschRt(pr.ca_a, pr.ca_b);
        const rv = matToRotVec(rt.R);
        const ang = norm3(rv);
        obs_rels[pi] = .{ .R = rt.R, .t = rt.t, .rv = rv, .ang = ang, .axis = if (ang > 1e-6) mul3(rv, 1.0 / ang) else .{ 0, 0, 1 } };
    }

    // Precompute group op rotation vectors
    const grp_rv = try allocator.alloc(Vec3, fit_ops.len);
    defer allocator.free(grp_rv);
    const grp_ang = try allocator.alloc(f64, fit_ops.len);
    defer allocator.free(grp_ang);
    const grp_axis = try allocator.alloc(Vec3, fit_ops.len);
    defer allocator.free(grp_axis);
    for (fit_ops, 0..) |g, gi| {
        const rv = matToRotVec(group.ops[g]);
        const ang = norm3(rv);
        grp_rv[gi] = rv;
        grp_ang[gi] = ang;
        grp_axis[gi] = if (ang > 1e-6) mul3(rv, 1.0 / ang) else .{ 0, 0, 1 };
    }

    // 2-axis exact closed-form pose proposals for non-collinear pairs (exact for D_n, T, O, I, and CK!)
    const min_cross: f64 = if (group.is_ck) 0.04 else 0.15;
    if (n_pairs >= 2 and !group.is_cyclic) {
        outer_2ax: for (0..n_pairs) |p0| {
            if (obs_rels[p0].ang < 0.2) continue;
            for (p0 + 1..n_pairs) |p1| {
                if (obs_rels[p1].ang < 0.2) continue;
                const ax0 = obs_rels[p0].axis;
                const ax1 = obs_rels[p1].axis;
                const cr_obs = cross3(ax0, ax1);
                if (norm3(cr_obs) < min_cross) continue; // collinear axes
                const obs_dot = dot3(ax0, ax1);

                // For closed point groups (D, T, O, I), conjugate ops with the same angle are equivalent so
                // 1 representative g0 suffices. For non-transitive Caspar-Klug patches (CK), try all nearest
                // matching g0 ops around the north pole (indices 0..18).
                const is_ck = (group.kind == .CK);
                var g0_cands: [18]usize = undefined;
                var n_g0: usize = 0;
                if (is_ck) {
                    const lim0 = @min(fit_ops.len, 18);
                    for (0..lim0) |gi| {
                        if (@abs(grp_ang[gi] - obs_rels[p0].ang) < 0.55) {
                            g0_cands[n_g0] = gi;
                            n_g0 += 1;
                        }
                    }
                } else {
                    var g0_best: ?usize = null;
                    var g0_err: f64 = 0.55;
                    for (0..fit_ops.len) |gi| {
                        const ad = @abs(grp_ang[gi] - obs_rels[p0].ang);
                        if (ad < g0_err) {
                            g0_err = ad;
                            g0_best = gi;
                        }
                    }
                    if (g0_best) |gb| {
                        g0_cands[0] = gb;
                        n_g0 = 1;
                    }
                }
                if (n_g0 == 0) continue;

                for (g0_cands[0..n_g0]) |gi0| {
                    const g0 = fit_ops[gi0];
                    const gu0 = grp_axis[gi0];

                    // Try every group op g1 matching p1's angle and inter-axis dot product (checking ±sign for pi rotations)
                    const lim1 = if (is_ck) @min(fit_ops.len, 24) else fit_ops.len;
                    for (0..lim1) |gi1| {
                        if (gi1 == gi0) continue;
                        if (@abs(grp_ang[gi1] - obs_rels[p1].ang) > 0.55) continue;
                        const g1 = fit_ops[gi1];
                        const gu1_raw = grp_axis[gi1];
                        const signs0: []const f64 = if (std.math.pi - obs_rels[p0].ang < 0.25) &.{ 1.0, -1.0 } else &.{1.0};
                        const signs1: []const f64 = if (std.math.pi - obs_rels[p1].ang < 0.25) &.{ 1.0, -1.0 } else &.{1.0};
                        for (signs0) |s0| {
                            for (signs1) |s1| {
                                const v0 = mul3(gu0, s0);
                                const v1 = mul3(gu1_raw, s1);
                                const cr_g = cross3(v0, v1);
                                if (norm3(cr_g) < min_cross) continue;
                                if (@abs(dot3(v0, v1) - obs_dot) > 0.45) continue;

                                // Exact frame alignment: [u0, unit(u0 x u1), u0 x unit(u0 x u1)] -> [v0, unit(v0 x v1), v0 x unit(v0 x v1)]
                                const a1 = ax0;
                                const a2 = unit3(cr_obs);
                                const a3 = cross3(a1, a2);
                                const b1 = v0;
                                const b2 = unit3(cr_g);
                                const b3 = cross3(b1, b2);
                                // Q = B @ A^T
                                const A_f = Mat3{
                                    .{ a1[0], a2[0], a3[0] },
                                    .{ a1[1], a2[1], a3[1] },
                                    .{ a1[2], a2[2], a3[2] },
                                };
                                const B_f = Mat3{
                                    .{ b1[0], b2[0], b3[0] },
                                    .{ b1[1], b2[1], b3[1] },
                                    .{ b1[2], b2[2], b3[2] },
                                };
                                const Q = matMul3(B_f, matT3(A_f));

                                // Closed-form full-rank 3x3 normal equations for s across BOTH g0 and g1!
                                const ImR0 = matSub3(eye3(), group.ops[g0]);
                                const ImR1 = matSub3(eye3(), group.ops[g1]);
                                const rhs0 = sub3(group.shifts[g0], matVec3(Q, obs_rels[p0].t));
                                const rhs1 = sub3(group.shifts[g1], matVec3(Q, obs_rels[p1].t));
                                var M3: Mat3 = .{ .{ 1e-4, 0, 0 }, .{ 0, 1e-4, 0 }, .{ 0, 0, 1e-4 } };
                                var b3_v: Vec3 = .{ 0, 0, 0 };
                                for (0..3) |row| {
                                    for (0..3) |col| {
                                        for (0..3) |k| {
                                            M3[row][col] += ImR0[k][row] * ImR0[k][col] + ImR1[k][row] * ImR1[k][col];
                                        }
                                    }
                                    for (0..3) |k| {
                                        b3_v[row] += ImR0[k][row] * rhs0[k] + ImR1[k][row] * rhs1[k];
                                    }
                                }
                                const s = solve3x3(M3, b3_v) orelse continue;
                                try init_poses.append(allocator, .{ .Q = Q, .s = s });
                                if (init_poses.items.len >= 128) break :outer_2ax;
                            }
                        }
                    }
                }
            }
        }
    }

    // 1-axis informed starts (crucial for C_n, H, and 2-chain oligomers)
    for (0..@min(n_pairs * 6, 24)) |idx_1| {
        const pi = idx_1 % n_pairs;
        const obs = obs_rels[pi];
        var best_gi: usize = 0;
        var best_ad: f64 = 999.0;
        for (0..fit_ops.len) |gi| {
            const ad = @abs(grp_ang[gi] - obs.ang);
            if (ad < best_ad) {
                best_ad = ad;
                best_gi = gi;
            }
        }
        const g = fit_ops[best_gi];
        const spin = @as(f64, @floatFromInt(idx_1 / n_pairs)) * (2.0 * std.math.pi / 6.0);
        const Q = if (obs.ang > 0.15 and grp_ang[best_gi] > 0.15)
            alignAxisWithSpin(obs.axis, grp_axis[best_gi], spin)
        else
            randomRotation(rng);
        const rhs = sub3(group.shifts[g], matVec3(Q, obs.t));
        var s = solveRegularized3x3(matSub3(eye3(), group.ops[g]), rhs, 1e-2);
        if (group.is_cyclic) s[2] = 0.0;
        try init_poses.append(allocator, .{ .Q = Q, .s = s });
    }

    // Random global exploration starts
    const total_rand = @max(n_starts, 32);
    for (0..total_rand) |_| {
        const Q = randomRotation(rng);
        const r_mul = 0.5 + 1.4 * rng.float(f64);
        const s: Vec3 = if (group.is_ck) blk: {
            // Caspar-Klug patch(T) lives around the north pole (0, 0, +R)
            const jx = (rng.float(f64) - 0.5) * 0.2 * est_radius;
            const jy = (rng.float(f64) - 0.5) * 0.2 * est_radius;
            break :blk .{ jx, jy, est_radius * r_mul };
        } else if (group.is_cyclic or group.is_helical) blk: {
            const ang = rng.float(f64) * 2.0 * std.math.pi;
            break :blk .{ est_radius * r_mul * @cos(ang), est_radius * r_mul * @sin(ang), 0.0 };
        } else mul3(randomUnitVec(rng), est_radius * r_mul);
        try init_poses.append(allocator, .{ .Q = Q, .s = s });
    }

    const scales = [_]f64{ 40.0, 20.0, 12.0, 8.0, 5.0, 3.0, 2.0 };

    // Pre-subsample CA for fast clash evaluation (up to 64 atoms)
    const m_clash: usize = @min(n_res, 64);
    const clash_ca = try allocator.alloc(Vec3, m_clash);
    defer allocator.free(clash_ca);
    for (0..m_clash) |k| {
        const ri = (k * n_res) / m_clash;
        clash_ca[k] = copy_ca[0][ri];
    }

    for (init_poses.items) |cand| {
        var Q: Mat3 = cand.Q;
        var s: Vec3 = cand.s;

        // Robust Gauss-Newton SE(3) refinement on pose (Q, s): x_sym = Q @ x + s
        for (scales) |scale| {
            const inv_sc2 = 1.0 / (scale * scale);
            var H6: [6][6]f64 = @splat(.{ 0, 0, 0, 0, 0, 0 });
            var g6: [6]f64 = .{ 0, 0, 0, 0, 0, 0 };
            var w_sum: f64 = 0.0;

            for (pairs.items, 0..) |pr, pi| {
                // Find best symmetry operator g in fit_ops minimizing || (R_g (Q a + s) + sh_g) - (Q b + s) ||^2
                var best_g = fit_ops[0];
                var best_mse: f64 = std.math.inf(f64);
                for (fit_ops) |g| {
                    var mse: f64 = 0.0;
                    for (0..m_sub) |k| {
                        const qa = add3(matVec3(Q, pr.ca_a[k]), s);
                        const qb = add3(matVec3(Q, pr.ca_b[k]), s);
                        const pred = group.apply(g, qa);
                        mse += distSq3(pred, qb);
                    }
                    mse /= @as(f64, @floatFromInt(m_sub));
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_g = g;
                    }
                }
                assigned_ops[pi] = best_g;

                const Rg = group.ops[best_g];
                const ImR = matSub3(eye3(), Rg);
                const irls_w = pr.weight / std.math.pow(f64, 1.0 + best_mse * inv_sc2, 2.0);
                const pt_w = irls_w / @as(f64, @floatFromInt(m_sub));
                w_sum += irls_w;

                // Residual r_k = (R_g (Q a_k + s) + sh_g) - (Q b_k + s)
                // Left-perturbation Q <- exp([dw]x) Q, s <- s + ds (rotation about s, so qa_k = Q a_k + s -> qa_k + dw x (Q a_k) + ds):
                // dr_k / d(dw) = R_g [-(Q a_k)x] - [-(Q b_k)x] = ([Q b_k]x - R_g [Q a_k]x)
                // dr_k / d(ds) = R_g - I = -ImR
                for (0..m_sub) |k| {
                    const ra = matVec3(Q, pr.ca_a[k]);
                    const rb = matVec3(Q, pr.ca_b[k]);
                    const qa = add3(ra, s);
                    const qb = add3(rb, s);
                    const res = sub3(group.apply(best_g, qa), qb);

                    // Jacobian columns J[row][0..6]
                    var J: [3][6]f64 = undefined;
                    // Rotation columns: d(R_g (dw x ra) - dw x rb) / d(dw_c) = R_g (e_c x ra) - (e_c x rb)
                    inline for (0..3) |col| {
                        var ec: Vec3 = .{ 0, 0, 0 };
                        ec[col] = 1.0;
                        const col_v = sub3(matVec3(Rg, cross3(ec, ra)), cross3(ec, rb));
                        J[0][col] = col_v[0];
                        J[1][col] = col_v[1];
                        J[2][col] = col_v[2];
                    }
                    // Translation columns: (R_g - I)
                    for (0..3) |row| {
                        for (0..3) |col| {
                            J[row][3 + col] = -ImR[row][col];
                        }
                    }

                    for (0..6) |a_i| {
                        var ga: f64 = 0.0;
                        for (0..3) |row| ga += J[row][a_i] * res[row];
                        g6[a_i] += pt_w * ga;
                        for (a_i..6) |b_i| {
                            var hab: f64 = 0.0;
                            for (0..3) |row| hab += J[row][a_i] * J[row][b_i];
                            H6[a_i][b_i] += pt_w * hab;
                        }
                    }
                }
            }
            for (0..6) |a_i| {
                for (0..a_i) |b_i| H6[a_i][b_i] = H6[b_i][a_i];
            }
            const damp = @max(w_sum, 1.0) * 1e-3;
            H6[0][0] += damp * 100.0;
            H6[1][1] += damp * 100.0;
            H6[2][2] += damp * 100.0;
            H6[3][3] += damp;
            H6[4][4] += damp;
            H6[5][5] += damp;

            const step = solve6x6(H6, .{ -g6[0], -g6[1], -g6[2], -g6[3], -g6[4], -g6[5] }) orelse break;
            const dw = Vec3{
                std.math.clamp(step[0], -0.5, 0.5),
                std.math.clamp(step[1], -0.5, 0.5),
                std.math.clamp(step[2], -0.5, 0.5),
            };
            const ds = Vec3{
                std.math.clamp(step[3], -15.0, 15.0),
                std.math.clamp(step[4], -15.0, 15.0),
                std.math.clamp(step[5], -15.0, 15.0),
            };
            Q = matMul3(rotVecToMat(dw), Q);
            s = add3(s, ds);
            // For pure cyclic / helical about z, keep z-center near 0
            if (group.is_cyclic) s[2] = 0.0;
        }

        // Evaluate final interface fit and full-assembly clash fraction across ALL |G| copies!
        var w_fit_sum: f64 = 0.0;
        var w_tot: f64 = 0.0;
        var mse_sum: f64 = 0.0;
        for (pairs.items, 0..) |pr, pi| {
            var best_g = fit_ops[0];
            var best_mse: f64 = std.math.inf(f64);
            for (fit_ops) |g| {
                var mse: f64 = 0.0;
                for (0..m_sub) |k| {
                    const qa = add3(matVec3(Q, pr.ca_a[k]), s);
                    const qb = add3(matVec3(Q, pr.ca_b[k]), s);
                    mse += distSq3(group.apply(g, qa), qb);
                }
                mse /= @as(f64, @floatFromInt(m_sub));
                if (mse < best_mse) {
                    best_mse = mse;
                    best_g = g;
                }
            }
            assigned_ops[pi] = best_g;
            w_fit_sum += pr.weight / (1.0 + best_mse / 25.0);
            w_tot += pr.weight;
            mse_sum += pr.weight * best_mse;
        }

        // Reject duplicate operator assignments or severe clashes across all G-1 copies
        var dup_penalty: f64 = 0.0;
        for (0..n_pairs) |a_i| {
            for (a_i + 1..n_pairs) |b_i| {
                if (assigned_ops[a_i] == assigned_ops[b_i]) dup_penalty += 0.5;
            }
        }
        const clash = computeQuickClash(group, clash_ca, Q, s);
        const fit_frac = w_fit_sum / @max(w_tot, 1.0);
        var pole_penalty: f64 = 0.0;
        if (group.is_ck) {
            const sn = @max(norm3(s), 1e-6);
            const cos_pole = @abs(s[2]) / sn;
            if (cos_pole < 0.9) pole_penalty = 5.0 * (0.9 - cos_pole);
        }
        const total_score = fit_frac / (1.0 + 4.0 * clash + dup_penalty + pole_penalty);

        if (total_score > best_total_score) {
            best_total_score = total_score;
            best_Q = Q;
            best_s = s;
            best_fit_rmsd = @sqrt(mse_sum / @max(w_tot, 1.0));
            best_clash = clash;
            @memcpy(best_assigned, assigned_ops);
        }
    }

    // Transform copy 0's full all-atom coordinates into the optimal canonical symmetry frame!
    const asu_coords = try allocator.alloc(f32, n_asu * 3);
    errdefer allocator.free(asu_coords);
    for (0..n_asu) |ai| {
        const p = sub3(.{ oligo_coords[ai * 3], oligo_coords[ai * 3 + 1], oligo_coords[ai * 3 + 2] }, c0_mean);
        const q = add3(matVec3(best_Q, p), best_s);
        asu_coords[ai * 3 + 0] = @floatCast(q[0]);
        asu_coords[ai * 3 + 1] = @floatCast(q[1]);
        asu_coords[ai * 3 + 2] = @floatCast(q[2]);
    }

    const crop_ops = try allocator.alloc(u32, k_copies);
    errdefer allocator.free(crop_ops);
    crop_ops[0] = 0;
    for (0..n_pairs) |pi| crop_ops[pi + 1] = @intCast(best_assigned[pi]);

    return .{
        .allocator = allocator,
        .asu_coords = asu_coords,
        .crop_ops = crop_ops,
        .fit_rmsd = @floatCast(best_fit_rmsd),
        .clash_frac = @floatCast(best_clash),
        .score = @floatCast(best_total_score),
    };
}

/// Select `op = 0` plus the `k_copies - 1` closest contacting symmetry operators to `asu_coords`
/// (ensuring distinct operators and prioritizing closest inter-subunit contacts).
pub fn selectContactingNeighbors(
    allocator: Allocator,
    group: *const SymmetryGroup,
    asu_atoms: []const boltz2.AtomRecord,
    asu_coords: []const f32,
    k_copies: usize,
) ![]u32 {
    const G = group.ops.len;
    const K = @min(k_copies, G);
    const out = try allocator.alloc(u32, K);
    errdefer allocator.free(out);
    out[0] = 0;
    if (K <= 1) return out;

    const idx = try extractCaCbIndices(allocator, asu_atoms);
    defer allocator.free(idx.ca);
    defer allocator.free(idx.cb);
    const n_res = idx.cb.len;

    const cb0 = try allocator.alloc(Vec3, n_res);
    defer allocator.free(cb0);
    for (idx.cb, 0..) |ai, r| {
        cb0[r] = .{ asu_coords[ai * 3], asu_coords[ai * 3 + 1], asu_coords[ai * 3 + 2] };
    }

    const Cand = struct { g: u32, contacts: u32, min_d2: f64 };
    var cands = try allocator.alloc(Cand, G - 1);
    defer allocator.free(cands);
    for (1..G) |g| {
        var cnt: u32 = 0;
        var min_d2: f64 = std.math.inf(f64);
        for (cb0) |p0| {
            for (cb0) |pb| {
                const pg = group.apply(g, pb);
                const d2 = distSq3(p0, pg);
                if (d2 < min_d2) min_d2 = d2;
                if (d2 < 100.0) cnt += 1;
            }
        }
        cands[g - 1] = .{ .g = @intCast(g), .contacts = cnt, .min_d2 = min_d2 };
    }

    // Sort by most contacts descending, then closest min distance ascending
    std.mem.sort(Cand, cands, {}, struct {
        fn lessThan(_: void, a: Cand, b: Cand) bool {
            if (a.contacts != b.contacts) return a.contacts > b.contacts;
            return a.min_d2 < b.min_d2;
        }
    }.lessThan);

    for (0..K - 1) |k| out[k + 1] = cands[k].g;
    return out;
}

// ============================================================================
// SymmetryGlue — Step-by-Step Symmetry-Guided Diffusion Projection
// ============================================================================

/// Projects every diffusion `x_0_hat` prediction of a `K`-copy neighborhood crop onto
/// the exact symmetry manifold of `group`, preserving internal stereochemistry while
/// enforcing exact `G`-symmetry across all `K` copies.
pub const SymmetryGlue = struct {
    allocator: Allocator,
    group: *const SymmetryGroup,
    crop_ops: []const u32, // [K] symmetry operator index for each copy in the crop (crop_ops[0] = 0)
    n_asu_atoms: usize, // number of atoms per ASU copy
    guide_asu: []const f32, // [n_asu_atoms * 3] reference ASU coordinates in canonical symmetry frame
    ca_indices: []u32, // Cα indices inside one ASU copy (for fast rigid crop alignment)
    start_sigma: f32 = 15.0, // enforce symmetry once secondary structure has formed (< 15 A)
    stop_sigma: f32 = 0.0,
    blend: f32 = 1.0, // 1.0 = exact projection onto symmetry manifold

    pub fn init(
        allocator: Allocator,
        group: *const SymmetryGroup,
        crop_ops: []const u32,
        asu_atoms: []const boltz2.AtomRecord,
        guide_asu: []const f32,
    ) !SymmetryGlue {
        const idx = try extractCaCbIndices(allocator, asu_atoms);
        allocator.free(idx.cb);
        return .{
            .allocator = allocator,
            .group = group,
            .crop_ops = crop_ops,
            .n_asu_atoms = asu_atoms.len,
            .guide_asu = guide_asu,
            .ca_indices = idx.ca,
        };
    }

    pub fn deinit(self: *SymmetryGlue) void {
        self.allocator.free(self.ca_indices);
        self.* = undefined;
    }

    /// Match each copy c in `coords` (0..K-1) to its nearest symmetry operator in `self.crop_ops`
    /// by first aligning copy 0 onto `self.guide_asu`, eliminating homomer chain-permutation collapse.
    fn matchPermutedOps(self: *const SymmetryGlue, allocator: Allocator, coords: []const f32) ![]u32 {
        const K = self.crop_ops.len;
        const N = self.n_asu_atoms;
        const n_ca = self.ca_indices.len;
        const perm = try allocator.alloc(u32, K);
        errdefer allocator.free(perm);
        perm[0] = self.crop_ops[0];
        if (K <= 1) return perm;

        // 1. Align copy 0 onto guide_asu
        const c0_src = try allocator.alloc(Vec3, n_ca);
        defer allocator.free(c0_src);
        const c0_dst = try allocator.alloc(Vec3, n_ca);
        defer allocator.free(c0_dst);
        var guide_cen: Vec3 = .{ 0, 0, 0 };
        for (self.ca_indices, 0..) |ai, r| {
            const si = ai * 3;
            c0_src[r] = .{ coords[si], coords[si + 1], coords[si + 2] };
            const gp = Vec3{ self.guide_asu[si], self.guide_asu[si + 1], self.guide_asu[si + 2] };
            c0_dst[r] = self.group.apply(self.crop_ops[0], gp);
            guide_cen = add3(guide_cen, gp);
        }
        guide_cen = mul3(guide_cen, 1.0 / @as(f64, @floatFromInt(@max(n_ca, 1))));
        const rt0 = kabschRt(c0_src, c0_dst);

        // 2. Greedily match copies 1..K-1 to closest unused operator in self.crop_ops[1..K]
        const used = try allocator.alloc(bool, K);
        defer allocator.free(used);
        @memset(used, false);
        used[0] = true;

        for (1..K) |c| {
            var cen: Vec3 = .{ 0, 0, 0 };
            const base = c * N;
            for (self.ca_indices) |ai| {
                const si = (base + ai) * 3;
                cen = add3(cen, .{ coords[si], coords[si + 1], coords[si + 2] });
            }
            cen = mul3(cen, 1.0 / @as(f64, @floatFromInt(@max(n_ca, 1))));
            const cen_sym = add3(matVec3(rt0.R, cen), rt0.t);

            var best_p: usize = 1;
            var best_d2: f64 = std.math.inf(f64);
            for (1..K) |p| {
                if (used[p]) continue;
                const tgt = self.group.apply(self.crop_ops[p], guide_cen);
                const d2 = distSq3(cen_sym, tgt);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_p = p;
                }
            }
            used[best_p] = true;
            perm[c] = self.crop_ops[best_p];
        }
        return perm;
    }

    /// Project denoised crop coordinates `coords` (`[K * n_asu_atoms * 3]`) onto the exact
    /// symmetry manifold of `self.group` at noise level `sigma`, keeping `coords` in its
    /// current rigid coordinate frame (so EDM interpolation remains smooth!).
    pub fn project(self: *const SymmetryGlue, coords: []f32, sigma: f32) !void {
        if (sigma > self.start_sigma or sigma < self.stop_sigma) return;
        const K = self.crop_ops.len;
        const N = self.n_asu_atoms;
        if (K < 2 or coords.len < K * N * 3) return;

        // 1. Resolve chain-order permutation, then fit rigid transform (Q, t) -> canonical symmetry guide!
        const perm_ops = try self.matchPermutedOps(self.allocator, coords);
        defer self.allocator.free(perm_ops);

        const n_ca = self.ca_indices.len;
        const src_pts = try self.allocator.alloc(Vec3, K * n_ca);
        defer self.allocator.free(src_pts);
        const dst_pts = try self.allocator.alloc(Vec3, K * n_ca);
        defer self.allocator.free(dst_pts);

        for (0..K) |c| {
            const g = perm_ops[c];
            const base = c * N;
            for (self.ca_indices, 0..) |ai, r| {
                const si = (base + ai) * 3;
                src_pts[c * n_ca + r] = .{ coords[si], coords[si + 1], coords[si + 2] };
                const gp = Vec3{ self.guide_asu[ai * 3], self.guide_asu[ai * 3 + 1], self.guide_asu[ai * 3 + 2] };
                dst_pts[c * n_ca + r] = self.group.apply(g, gp);
            }
        }
        const rt0 = kabschRt(src_pts, dst_pts);
        var Q = rt0.R;
        var t = rt0.t;
        // 2-pass Cauchy IRLS refinement so flexible loops don't skew the symmetry frame
        const weights = try self.allocator.alloc(f64, K * n_ca);
        defer self.allocator.free(weights);
        for (0..2) |_| {
            var w_sum: f64 = 0.0;
            var sc: Vec3 = .{ 0, 0, 0 };
            var dc: Vec3 = .{ 0, 0, 0 };
            for (0..K * n_ca) |idx| {
                const p = add3(matVec3(Q, src_pts[idx]), t);
                const d2 = distSq3(p, dst_pts[idx]);
                const w = 1.0 / (1.0 + d2 * 0.25); // Cauchy scale c = 2.0 Å
                weights[idx] = w;
                w_sum += w;
                sc = add3(sc, mul3(src_pts[idx], w));
                dc = add3(dc, mul3(dst_pts[idx], w));
            }
            if (w_sum < 1e-9) break;
            const inv_w = 1.0 / w_sum;
            sc = mul3(sc, inv_w);
            dc = mul3(dc, inv_w);
            var H: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
            for (0..K * n_ca) |idx| {
                const w = weights[idx];
                const xs = sub3(src_pts[idx], sc);
                const yd = sub3(dst_pts[idx], dc);
                for (0..3) |r_i| {
                    for (0..3) |c_i| H[r_i][c_i] += w * yd[r_i] * xs[c_i];
                }
            }
            Q = rgi.kabschRotation(H);
            t = sub3(dc, matVec3(Q, sc));
        }
        const QT = matT3(Q);

        // 2. Pull all K copies back to the canonical ASU frame and average -> exact symmetrized ASU
        const asu_avg = try self.allocator.alloc(Vec3, N);
        defer self.allocator.free(asu_avg);
        @memset(asu_avg, .{ 0, 0, 0 });

        const inv_K = 1.0 / @as(f64, @floatFromInt(K));
        for (0..K) |c| {
            const g = perm_ops[c];
            const base = c * N;
            for (0..N) |ai| {
                const si = (base + ai) * 3;
                const p_crop = Vec3{ coords[si], coords[si + 1], coords[si + 2] };
                const p_sym = add3(matVec3(Q, p_crop), t);
                const p_asu = self.group.applyInv(g, p_sym);
                asu_avg[ai] = add3(asu_avg[ai], mul3(p_asu, inv_K));
            }
        }

        // 3. Project the symmetrized ASU back through ops[perm_ops[c]] and back into the crop's frame!
        const alpha: f64 = self.blend;
        const one_m_a: f64 = 1.0 - alpha;
        for (0..K) |c| {
            const g = perm_ops[c];
            const base = c * N;
            for (0..N) |ai| {
                const p_sym = self.group.apply(g, asu_avg[ai]);
                const p_back = matVec3(QT, sub3(p_sym, t));
                const si = (base + ai) * 3;
                coords[si + 0] = @floatCast(one_m_a * coords[si + 0] + alpha * p_back[0]);
                coords[si + 1] = @floatCast(one_m_a * coords[si + 1] + alpha * p_back[1]);
                coords[si + 2] = @floatCast(one_m_a * coords[si + 2] + alpha * p_back[2]);
            }
        }
    }

    /// Extract the final symmetrized ASU coordinates in the canonical symmetry frame from
    /// a converged `K`-copy crop `coords`.
    pub fn extractCanonicalAsu(self: *const SymmetryGlue, allocator: Allocator, coords: []const f32) ![]f32 {
        const K = self.crop_ops.len;
        const N = self.n_asu_atoms;
        const perm_ops = try self.matchPermutedOps(allocator, coords);
        defer allocator.free(perm_ops);

        const n_ca = self.ca_indices.len;
        const src_pts = try allocator.alloc(Vec3, K * n_ca);
        defer allocator.free(src_pts);
        const dst_pts = try allocator.alloc(Vec3, K * n_ca);
        defer allocator.free(dst_pts);

        for (0..K) |c| {
            const g = perm_ops[c];
            const base = c * N;
            for (self.ca_indices, 0..) |ai, r| {
                const si = (base + ai) * 3;
                src_pts[c * n_ca + r] = .{ coords[si], coords[si + 1], coords[si + 2] };
                const gp = Vec3{ self.guide_asu[ai * 3], self.guide_asu[ai * 3 + 1], self.guide_asu[ai * 3 + 2] };
                dst_pts[c * n_ca + r] = self.group.apply(g, gp);
            }
        }
        const rt = kabschRt(src_pts, dst_pts);

        const asu_out = try allocator.alloc(f32, N * 3);
        errdefer allocator.free(asu_out);
        @memset(asu_out, 0);
        const inv_K = 1.0 / @as(f64, @floatFromInt(K));
        for (0..N) |ai| {
            var acc: Vec3 = .{ 0, 0, 0 };
            for (0..K) |c| {
                const g = perm_ops[c];
                const si = (c * N + ai) * 3;
                const p_sym = add3(matVec3(rt.R, .{ coords[si], coords[si + 1], coords[si + 2] }), rt.t);
                acc = add3(acc, mul3(self.group.applyInv(g, p_sym), inv_K));
            }
            asu_out[ai * 3 + 0] = @floatCast(acc[0]);
            asu_out[ai * 3 + 1] = @floatCast(acc[1]);
            asu_out[ai * 3 + 2] = @floatCast(acc[2]);
        }
        return asu_out;
    }
};

// ============================================================================
// Whole-Assembly Judge & Metrics (ShellFold `judge.py` equivalent)
// ============================================================================

pub const AssemblyReport = struct {
    n_copies: usize,
    n_total_residues: usize,
    n_total_atoms: usize,
    n_interfaces: usize, // distinct non-identity ops with >= 1 Cβ contact (< 10 A)
    total_contacts: usize, // total Cβ pairs (< 10 A) between ASU and all symmetry copies
    weakest_interface_contacts: usize, // minimum contacts along the spanning tree connecting all G copies (0 = disconnected!)
    connected: bool,
    clash_frac: f32, // fraction of ASU Cα atoms within 3.5 A of another symmetry copy
    radius_mean: f32, // mean distance from origin (or z-axis for C/H) in Angstroms
    radius_std: f32, // shell thickness / radial spread in Angstroms
};

pub fn evaluateAssembly(
    allocator: Allocator,
    group: *const SymmetryGroup,
    asu_atoms: []const boltz2.AtomRecord,
    asu_coords: []const f32,
) !AssemblyReport {
    const G = group.ops.len;
    const idx = try extractCaCbIndices(allocator, asu_atoms);
    defer allocator.free(idx.ca);
    defer allocator.free(idx.cb);
    const n_res = idx.ca.len;

    const ca0 = try allocator.alloc(Vec3, n_res);
    defer allocator.free(ca0);
    const cb0 = try allocator.alloc(Vec3, n_res);
    defer allocator.free(cb0);
    for (0..n_res) |r| {
        const ai = idx.ca[r];
        const bi = idx.cb[r];
        ca0[r] = .{ asu_coords[ai * 3], asu_coords[ai * 3 + 1], asu_coords[ai * 3 + 2] };
        cb0[r] = .{ asu_coords[bi * 3], asu_coords[bi * 3 + 1], asu_coords[bi * 3 + 2] };
    }

    // Shell radius stats (3D distance from origin for T/O/I/D; cylindrical xy-radius for C/H)
    var r_sum: f64 = 0.0;
    var r2_sum: f64 = 0.0;
    for (ca0) |p| {
        const rv = if (group.is_cyclic or group.is_helical)
            @sqrt(p[0] * p[0] + p[1] * p[1])
        else
            norm3(p);
        r_sum += rv;
        r2_sum += rv * rv;
    }
    const r_mean = r_sum / @as(f64, @floatFromInt(@max(n_res, 1)));
    const r_var = @max(0.0, r2_sum / @as(f64, @floatFromInt(@max(n_res, 1))) - r_mean * r_mean);

    // Count inter-copy contacts (< 10 A on Cβ) and clashes (< 3.5 A on Cα) across all g in 1..G
    const op_contacts = try allocator.alloc(usize, G);
    defer allocator.free(op_contacts);
    @memset(op_contacts, 0);

    const clashing = try allocator.alloc(bool, n_res);
    defer allocator.free(clashing);
    @memset(clashing, false);

    var total_contacts: usize = 0;
    var n_interfaces: usize = 0;
    for (1..G) |g| {
        var cnt: usize = 0;
        for (0..n_res) |i| {
            const bi = cb0[i];
            const ai = ca0[i];
            for (0..n_res) |j| {
                const bg = group.apply(g, cb0[j]);
                if (distSq3(bi, bg) < 100.0) cnt += 1;
                if (!clashing[i]) {
                    const ag = group.apply(g, ca0[j]);
                    if (distSq3(ai, ag) < 12.25) clashing[i] = true; // 3.5^2 = 12.25
                }
            }
        }
        op_contacts[g] = cnt;
        total_contacts += cnt;
        if (cnt > 0) n_interfaces += 1;
    }

    var clash_cnt: usize = 0;
    for (clashing) |c| if (c) {
        clash_cnt += 1;
    };

    // Maximum-bottleneck spanning connectivity (exact ShellFold `judge.weakest`!)
    // Sort non-identity ops by contact count descending and add all group-symmetric edges (a, b) where relative[a,b] == g
    const OpEdge = struct { g: usize, cnt: usize };
    var edges = try allocator.alloc(OpEdge, G - 1);
    defer allocator.free(edges);
    for (1..G) |g| edges[g - 1] = .{ .g = g, .cnt = op_contacts[g] };
    std.mem.sort(OpEdge, edges, {}, struct {
        fn lessThan(_: void, a: OpEdge, b: OpEdge) bool {
            return a.cnt > b.cnt;
        }
    }.lessThan);

    const parent = try allocator.alloc(usize, G);
    defer allocator.free(parent);
    for (0..G) |i| parent[i] = i;
    const findRoot = struct {
        fn run(par: []usize, x: usize) usize {
            var v = x;
            while (par[v] != v) {
                par[v] = par[par[v]];
                v = par[v];
            }
            return v;
        }
    }.run;

    var comps: usize = G;
    var weakest_cnt: usize = 0;
    for (edges) |e| {
        if (e.cnt == 0) break;
        for (0..G) |a| {
            for (0..G) |b| {
                if (group.relative[a * G + b] == e.g) {
                    const ra = findRoot(parent, a);
                    const rb = findRoot(parent, b);
                    if (ra != rb) {
                        parent[ra] = rb;
                        comps -= 1;
                    }
                }
            }
        }
        if (comps == 1) {
            weakest_cnt = e.cnt;
            break;
        }
    }

    return .{
        .n_copies = G,
        .n_total_residues = G * n_res,
        .n_total_atoms = G * asu_atoms.len,
        .n_interfaces = n_interfaces,
        .total_contacts = total_contacts,
        .weakest_interface_contacts = weakest_cnt,
        .connected = (comps == 1),
        .clash_frac = @floatCast(@as(f64, @floatFromInt(clash_cnt)) / @as(f64, @floatFromInt(@max(n_res, 1)))),
        .radius_mean = @floatCast(r_mean),
        .radius_std = @floatCast(@sqrt(r_var)),
    };
}

// ============================================================================
// Full-Assembly mmCIF Writer (60+ chains with multi-char mmCIF asym IDs)
// ============================================================================

fn formatChainId(buf: *[8]u8, idx: usize) []const u8 {
    // Standard mmCIF bijective base-26 chain IDs: A..Z, AA..AZ, BA..ZZ, ...
    const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    var tmp: [8]u8 = undefined;
    var len: usize = 0;
    var n = idx + 1;
    while (n > 0) {
        n -= 1;
        tmp[len] = alphabet[n % 26];
        len += 1;
        n /= 26;
    }
    for (0..len) |i| buf[i] = tmp[len - 1 - i];
    return buf[0..len];
}

/// Expand `asu_atoms` + `asu_coords` across all `|G|` symmetry operators of `group`
/// and write the complete macromolecular assembly to an mmCIF file (`path`).
pub fn writeAssemblyCif(
    io: std.Io,
    path: []const u8,
    group: *const SymmetryGroup,
    asu_atoms: []const boltz2.AtomRecord,
    asu_coords: []const f32,
    plddt_opt: ?[]const f32,
) !void {
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var wbuf: [64 * 1024]u8 = undefined;
    var fw = file.writerStreaming(io, &wbuf);
    const w = &fw.interface;

    // Count distinct chains within one ASU
    var asu_chain_ids: [256]u8 = undefined;
    var n_asu_chains: usize = 0;
    for (asu_atoms) |a| {
        var found = false;
        for (asu_chain_ids[0..n_asu_chains]) |cid| {
            if (cid == a.chain_id) {
                found = true;
                break;
            }
        }
        if (!found and n_asu_chains < asu_chain_ids.len) {
            asu_chain_ids[n_asu_chains] = a.chain_id;
            n_asu_chains += 1;
        }
    }

    try w.print(
        \\data_zfold_shellfold
        \\_entry.id zfold_shellfold
        \\_struct.title 'zfold ShellFold++ {s} assembly ({d} copies)'
        \\#
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_alt_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_entity_id
        \\_atom_site.label_seq_id
        \\_atom_site.pdbx_PDB_ins_code
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.occupancy
        \\_atom_site.B_iso_or_equiv
        \\_atom_site.auth_seq_id
        \\_atom_site.auth_asym_id
        \\_atom_site.pdbx_PDB_model_num
        \\
    , .{ group.name, group.ops.len });

    var serial: usize = 1;
    var cid_buf: [8]u8 = undefined;
    for (0..group.ops.len) |g| {
        for (asu_atoms, 0..) |a, ai| {
            const p0 = Vec3{ asu_coords[ai * 3 + 0], asu_coords[ai * 3 + 1], asu_coords[ai * 3 + 2] };
            const pg = group.apply(g, p0);
            var local_c: usize = 0;
            for (asu_chain_ids[0..n_asu_chains], 0..) |cch, ci| {
                if (cch == a.chain_id) {
                    local_c = ci;
                    break;
                }
            }
            const chain_str = formatChainId(&cid_buf, g * n_asu_chains + local_c);
            const rec_type: []const u8 = if (a.is_het) "HETATM" else "ATOM";
            const elem = a.elementSymbol();
            const aname = a.atomName();
            const comp = a.compId();
            const bfac: f32 = if (plddt_opt) |pl| (if (ai < pl.len) pl[ai] else 50.0) else 50.0;
            if (a.is_het) {
                try w.print(
                    "{s} {d} {s} {s} . {s} {s} {d} . ? {d:.3} {d:.3} {d:.3} 1.00 {d:.2} {d} {s} 1\n",
                    .{ rec_type, serial, elem, aname, comp, chain_str, a.entity_id, pg[0], pg[1], pg[2], bfac, a.resseq, chain_str },
                );
            } else {
                try w.print(
                    "{s} {d} {s} {s} . {s} {s} {d} {d} ? {d:.3} {d:.3} {d:.3} 1.00 {d:.2} {d} {s} 1\n",
                    .{ rec_type, serial, elem, aname, comp, chain_str, a.entity_id, a.resseq, pg[0], pg[1], pg[2], bfac, a.resseq, chain_str },
                );
            }
            serial += 1;
        }
    }
    try w.writeAll("#\n");
    try w.flush();
}

/// Caspar-Klug `T`-lattice icosahedral capsid expansion (`60 * T` chains/copies) by placing
/// an upright north-pole monomer (`asu_coords` from `CK(T)` patch fitting) onto all `T`
/// quasi-equivalent positions in the icosahedral ASU and expanding across all `60` ops of `I`.
pub const CasparKlugExpansion = struct {
    allocator: Allocator,
    T: u32,
    h: u32,
    k: u32,
    dextro: bool,
    places: []Mat3, // [T] quasi-equivalent subunit rotations in one icosahedral ASU
    all_ops: []Mat3, // [60 * T] proper rotations (ops_I[g] @ places[p])

    pub fn init(allocator: Allocator, T: u32, dextro: bool) !CasparKlugExpansion {
        const hk_base = latticeHK(T) orelse return error.InvalidCasparKlugT;
        const h: u32 = if (dextro and hk_base.k > 0 and hk_base.k < hk_base.h) hk_base.k else hk_base.h;
        const k: u32 = if (dextro and hk_base.k > 0 and hk_base.k < hk_base.h) hk_base.h else hk_base.k;

        var grp_i = try SymmetryGroup.init(allocator, .I);
        defer grp_i.deinit();

        const places = try buildCasparKlugPlaces(allocator, &grp_i, h, k, T);
        errdefer allocator.free(places);

        const all_ops = try allocator.alloc(Mat3, grp_i.ops.len * places.len);
        errdefer allocator.free(all_ops);
        for (grp_i.ops, 0..) |Ri, g| {
            for (places, 0..) |P, p| {
                all_ops[g * places.len + p] = matMul3(Ri, P);
            }
        }
        return .{
            .allocator = allocator,
            .T = T,
            .h = h,
            .k = k,
            .dextro = dextro,
            .places = places,
            .all_ops = all_ops,
        };
    }

    pub fn deinit(self: *CasparKlugExpansion) void {
        self.allocator.free(self.places);
        self.allocator.free(self.all_ops);
        self.* = undefined;
    }

    /// Ensure the fitted `CK(T)` monomer sits at the north pole (`mean_z > 0`), flipping by
    /// the hexagonal-net dyad if it converged to the south pole (exact `nets.upright`).
    pub fn makeUpright(allocator: Allocator, asu_coords: []const f32) ![]f32 {
        const n = asu_coords.len / 3;
        var mz: f64 = 0.0;
        for (0..n) |i| mz += asu_coords[i * 3 + 2];
        const out = try allocator.dupe(f32, asu_coords);
        if (mz < 0.0) {
            const flip = rotAxisAngle(.{ -0.5, @sqrt(0.75), 0.0 }, std.math.pi);
            for (0..n) |i| {
                const p = matVec3(flip, .{ out[i * 3 + 0], out[i * 3 + 1], out[i * 3 + 2] });
                out[i * 3 + 0] = @floatCast(p[0]);
                out[i * 3 + 1] = @floatCast(p[1]);
                out[i * 3 + 2] = @floatCast(p[2]);
            }
        }
        return out;
    }

    /// Evaluate the full `60 * T`-copy Caspar-Klug capsid (clashes, contacts, radius).
    pub fn evaluate(
        self: *const CasparKlugExpansion,
        allocator: Allocator,
        asu_atoms: []const boltz2.AtomRecord,
        upright_asu: []const f32,
    ) !AssemblyReport {
        const G = self.all_ops.len;
        const idx = try extractCaCbIndices(allocator, asu_atoms);
        defer allocator.free(idx.ca);
        defer allocator.free(idx.cb);
        const n_res = idx.ca.len;

        // Place reference copy at all_ops[0] = I @ places[0]
        const ca0 = try allocator.alloc(Vec3, n_res);
        defer allocator.free(ca0);
        const cb0 = try allocator.alloc(Vec3, n_res);
        defer allocator.free(cb0);
        var r_sum: f64 = 0.0;
        var r2_sum: f64 = 0.0;
        var cen0: Vec3 = .{ 0, 0, 0 };
        for (0..n_res) |r| {
            const ai = idx.ca[r];
            const bi = idx.cb[r];
            const pa = matVec3(self.all_ops[0], .{ upright_asu[ai * 3], upright_asu[ai * 3 + 1], upright_asu[ai * 3 + 2] });
            const pb = matVec3(self.all_ops[0], .{ upright_asu[bi * 3], upright_asu[bi * 3 + 1], upright_asu[bi * 3 + 2] });
            ca0[r] = pa;
            cb0[r] = pb;
            cen0 = add3(cen0, pa);
            const rv = norm3(pa);
            r_sum += rv;
            r2_sum += rv * rv;
        }
        const inv_n = 1.0 / @as(f64, @floatFromInt(@max(n_res, 1)));
        cen0 = mul3(cen0, inv_n);
        const r_mean = r_sum * inv_n;
        const r_var = @max(0.0, r2_sum * inv_n - r_mean * r_mean);

        // Compute monomer bounding radius for fast sphere-culling across 60*T copies!
        var max_r_mon: f64 = 0.0;
        for (ca0) |p| {
            const d = vecDist3(p, cen0);
            if (d > max_r_mon) max_r_mon = d;
        }
        const cull_d2 = (2.0 * max_r_mon + 12.0) * (2.0 * max_r_mon + 12.0);

        const clashing = try allocator.alloc(bool, n_res);
        defer allocator.free(clashing);
        @memset(clashing, false);

        const raw_ca = try allocator.alloc(Vec3, n_res);
        defer allocator.free(raw_ca);
        const raw_cb = try allocator.alloc(Vec3, n_res);
        defer allocator.free(raw_cb);
        var raw_cen: Vec3 = .{ 0, 0, 0 };
        for (0..n_res) |r| {
            const ai = idx.ca[r];
            const bi = idx.cb[r];
            raw_ca[r] = .{ upright_asu[ai * 3], upright_asu[ai * 3 + 1], upright_asu[ai * 3 + 2] };
            raw_cb[r] = .{ upright_asu[bi * 3], upright_asu[bi * 3 + 1], upright_asu[bi * 3 + 2] };
            raw_cen = add3(raw_cen, raw_ca[r]);
        }
        raw_cen = mul3(raw_cen, inv_n);

        var total_contacts: usize = 0;
        var n_interfaces: usize = 0;
        var min_iface_contacts: usize = std.math.maxInt(usize);
        for (1..G) |g| {
            const ceng = matVec3(self.all_ops[g], raw_cen);
            if (distSq3(cen0, ceng) > cull_d2) continue;
            var cnt: usize = 0;
            for (0..n_res) |i| {
                const bi = cb0[i];
                const ai = ca0[i];
                for (0..n_res) |j| {
                    const bg = matVec3(self.all_ops[g], raw_cb[j]);
                    if (distSq3(bi, bg) < 100.0) cnt += 1;
                    if (!clashing[i]) {
                        const ag = matVec3(self.all_ops[g], raw_ca[j]);
                        if (distSq3(ai, ag) < 12.25) clashing[i] = true;
                    }
                }
            }
            if (cnt > 0) {
                n_interfaces += 1;
                total_contacts += cnt;
                if (cnt < min_iface_contacts) min_iface_contacts = cnt;
            }
        }
        var clash_cnt: usize = 0;
        for (clashing) |c| if (c) {
            clash_cnt += 1;
        };
        const connected = (n_interfaces >= 3);
        return .{
            .n_copies = G,
            .n_total_residues = G * n_res,
            .n_total_atoms = G * asu_atoms.len,
            .n_interfaces = n_interfaces,
            .total_contacts = total_contacts,
            .weakest_interface_contacts = if (n_interfaces > 0) min_iface_contacts else 0,
            .connected = connected,
            .clash_frac = @floatCast(@as(f64, @floatFromInt(clash_cnt)) * inv_n),
            .radius_mean = @floatCast(r_mean),
            .radius_std = @floatCast(@sqrt(r_var)),
        };
    }

    /// Write all `60 * T` capsid subunits to an mmCIF file with multi-char chain IDs (`A..Z, AA..ZZ`).
    pub fn writeAssemblyCif(
        self: *const CasparKlugExpansion,
        io: std.Io,
        path: []const u8,
        asu_atoms: []const boltz2.AtomRecord,
        upright_asu: []const f32,
        plddt_opt: ?[]const f32,
    ) !void {
        const file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);
        var wbuf: [64 * 1024]u8 = undefined;
        var fw = file.writerStreaming(io, &wbuf);
        const w = &fw.interface;

        var asu_chain_ids: [256]u8 = undefined;
        var n_asu_chains: usize = 0;
        for (asu_atoms) |a| {
            var found = false;
            for (asu_chain_ids[0..n_asu_chains]) |cid| {
                if (cid == a.chain_id) {
                    found = true;
                    break;
                }
            }
            if (!found and n_asu_chains < asu_chain_ids.len) {
                asu_chain_ids[n_asu_chains] = a.chain_id;
                n_asu_chains += 1;
            }
        }

        const hand_str: []const u8 = if (self.dextro) "dextro" else "laevo";
        try w.print(
            \\data_zfold_shellfold_ck
            \\_entry.id zfold_shellfold_ck
            \\_struct.title 'zfold ShellFold++ Caspar-Klug I T={d} (h={d},k={d},{s}) capsid ({d} copies)'
            \\#
            \\loop_
            \\_atom_site.group_PDB
            \\_atom_site.id
            \\_atom_site.type_symbol
            \\_atom_site.label_atom_id
            \\_atom_site.label_alt_id
            \\_atom_site.label_comp_id
            \\_atom_site.label_asym_id
            \\_atom_site.label_entity_id
            \\_atom_site.label_seq_id
            \\_atom_site.pdbx_PDB_ins_code
            \\_atom_site.Cartn_x
            \\_atom_site.Cartn_y
            \\_atom_site.Cartn_z
            \\_atom_site.occupancy
            \\_atom_site.B_iso_or_equiv
            \\_atom_site.auth_seq_id
            \\_atom_site.auth_asym_id
            \\_atom_site.pdbx_PDB_model_num
            \\
        , .{ self.T, self.h, self.k, hand_str, self.all_ops.len });

        var serial: usize = 1;
        var cid_buf: [8]u8 = undefined;
        for (self.all_ops, 0..) |R, g| {
            for (asu_atoms, 0..) |a, ai| {
                const p0 = Vec3{ upright_asu[ai * 3 + 0], upright_asu[ai * 3 + 1], upright_asu[ai * 3 + 2] };
                const pg = matVec3(R, p0);
                var local_c: usize = 0;
                for (asu_chain_ids[0..n_asu_chains], 0..) |cch, ci| {
                    if (cch == a.chain_id) {
                        local_c = ci;
                        break;
                    }
                }
                const chain_str = formatChainId(&cid_buf, g * n_asu_chains + local_c);
                const rec_type: []const u8 = if (a.is_het) "HETATM" else "ATOM";
                const elem = a.elementSymbol();
                const aname = a.atomName();
                const comp = a.compId();
                const bfac: f32 = if (plddt_opt) |pl| (if (ai < pl.len) pl[ai] else 50.0) else 50.0;
                if (a.is_het) {
                    try w.print(
                        "{s} {d} {s} {s} . {s} {s} {d} . ? {d:.3} {d:.3} {d:.3} 1.00 {d:.2} {d} {s} 1\n",
                        .{ rec_type, serial, elem, aname, comp, chain_str, a.entity_id, pg[0], pg[1], pg[2], bfac, a.resseq, chain_str },
                    );
                } else {
                    try w.print(
                        "{s} {d} {s} {s} . {s} {s} {d} {d} ? {d:.3} {d:.3} {d:.3} 1.00 {d:.2} {d} {s} 1\n",
                        .{ rec_type, serial, elem, aname, comp, chain_str, a.entity_id, a.resseq, pg[0], pg[1], pg[2], bfac, a.resseq, chain_str },
                    );
                }
                serial += 1;
            }
        }
        try w.writeAll("#\n");
        try w.flush();
    }
};

// ============================================================================
// Automatic Point-Group Symmetry Detection (`--symmetry auto`)
// ============================================================================

pub const AutoSymmetryCandidate = struct {
    kind: GroupKind,
    name: [16]u8,
    name_len: u8,
    n_copies: usize,
    fit_rmsd: f32,
    clash_frac: f32,
    connected: bool,
    weakest_contacts: usize,
    total_contacts: usize,
    auto_score: f64,

    pub fn nameSlice(self: *const AutoSymmetryCandidate) []const u8 {
        return self.name[0..self.name_len];
    }
};

pub const AutoSymmetryResult = struct {
    allocator: Allocator,
    best_kind: GroupKind,
    best_fit: FittedAssembly,
    best_report: AssemblyReport,
    candidates: []AutoSymmetryCandidate, // sorted best-first

    pub fn deinit(self: *AutoSymmetryResult) void {
        self.best_fit.deinit();
        self.allocator.free(self.candidates);
        self.* = undefined;
    }
};

/// Automatically screen canonical biological point groups (`C2..C6, D2..D4, T, O, I`)
/// against a predicted `k_copies`-mer oligomer and return the highest-scoring clash-free,
/// connected symmetry group.
pub fn autoDetectSymmetry(
    allocator: Allocator,
    asu_atoms: []const boltz2.AtomRecord,
    oligo_coords: []const f32,
    k_copies: usize,
    seed: u64,
) !AutoSymmetryResult {
    const candidate_kinds = [_]GroupKind{
        .{ .C = 2 },
        .{ .C = 3 },
        .{ .C = 4 },
        .{ .C = 5 },
        .{ .C = 6 },
        .{ .D = 2 },
        .{ .D = 3 },
        .{ .D = 4 },
        .T,
        .O,
        .I,
    };

    var results: std.ArrayList(AutoSymmetryCandidate) = .empty;
    errdefer results.deinit(allocator);

    var best_kind: GroupKind = .{ .C = 2 };
    var best_fit: ?FittedAssembly = null;
    errdefer if (best_fit) |*f| f.deinit();
    var best_rep: AssemblyReport = undefined;
    var best_score: f64 = -std.math.inf(f64);

    for (candidate_kinds, 0..) |kind, ci| {
        var grp = try SymmetryGroup.init(allocator, kind);
        defer grp.deinit();
        const fit_k = @min(k_copies, grp.ops.len);
        if (fit_k < 2) continue;

        var fit = try fitSymmetryFromOligomer(allocator, &grp, asu_atoms, oligo_coords, fit_k, seed +% ci * 97, 64);
        errdefer fit.deinit();
        const rep = try evaluateAssembly(allocator, &grp, asu_atoms, fit.asu_coords);

        const conn_bonus: f64 = if (rep.connected) 2.5 else 0.0;
        const fit_term: f64 = 3.0 * @exp(-@as(f64, fit.fit_rmsd) / 1.5);
        const iface_term: f64 = 0.5 * @min(@as(f64, @floatFromInt(rep.weakest_interface_contacts)) / 20.0, 1.0);
        const size_bonus: f64 = 0.15 * @log(@as(f64, @floatFromInt(grp.ops.len)));
        const trunc_pen: f64 = if (fit_k < k_copies) -1.2 * @as(f64, @floatFromInt(k_copies - fit_k)) else 0.0;
        const score = conn_bonus + fit_term + iface_term + size_bonus + trunc_pen - 5.0 * @as(f64, rep.clash_frac);

        var nb: [16]u8 = @splat(' ');
        const nlen: usize = @min(grp.name.len, nb.len);
        @memcpy(nb[0..nlen], grp.name[0..nlen]);
        try results.append(allocator, .{
            .kind = kind,
            .name = nb,
            .name_len = @intCast(nlen),
            .n_copies = grp.ops.len,
            .fit_rmsd = fit.fit_rmsd,
            .clash_frac = rep.clash_frac,
            .connected = rep.connected,
            .weakest_contacts = rep.weakest_interface_contacts,
            .total_contacts = rep.total_contacts,
            .auto_score = score,
        });

        if (best_fit == null or score > best_score) {
            if (best_fit) |*old| old.deinit();
            best_fit = fit;
            best_kind = kind;
            best_rep = rep;
            best_score = score;
        } else {
            fit.deinit();
        }
    }

    const cands = try results.toOwnedSlice(allocator);
    std.mem.sort(AutoSymmetryCandidate, cands, {}, struct {
        fn lessThan(_: void, a: AutoSymmetryCandidate, b: AutoSymmetryCandidate) bool {
            return a.auto_score > b.auto_score;
        }
    }.lessThan);

    return .{
        .allocator = allocator,
        .best_kind = best_kind,
        .best_fit = best_fit.?,
        .best_report = best_rep,
        .candidates = cands,
    };
}

// ============================================================================
// Caspar-Klug Hexagonal-Net Patch & Geodesic Spherical Subdivision Helpers
// ============================================================================

const Cpx = struct {
    re: f64,
    im: f64,
    fn add(a: Cpx, b: Cpx) Cpx {
        return .{ .re = a.re + b.re, .im = a.im + b.im };
    }
    fn sub(a: Cpx, b: Cpx) Cpx {
        return .{ .re = a.re - b.re, .im = a.im - b.im };
    }
    fn mul(a: Cpx, b: Cpx) Cpx {
        return .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re };
    }
    fn div(a: Cpx, b: Cpx) Cpx {
        const d = b.re * b.re + b.im * b.im;
        return .{ .re = (a.re * b.re + a.im * b.im) / d, .im = (a.im * b.re - a.re * b.im) / d };
    }
    fn scale(a: Cpx, s: f64) Cpx {
        return .{ .re = a.re * s, .im = a.im * s };
    }
    fn abs(a: Cpx) f64 {
        return @sqrt(a.re * a.re + a.im * a.im);
    }
};

fn buildCasparKlugPatchOps(allocator: Allocator, T: u32, ops_list: *std.ArrayList(Mat3)) !void {
    // Exact port of Anthropic ShellFold `groups.patch(T)`
    const W = Cpx{ .re = 0.5, .im = @sqrt(3.0) * 0.5 };
    const HOME = Cpx{ .re = (1.0 + W.re) / 6.0, .im = W.im / 6.0 };
    var Wpow: [6]Cpx = undefined;
    Wpow[0] = .{ .re = 1.0, .im = 0.0 };
    for (1..6) |k| Wpow[k] = Cpx.mul(Wpow[k - 1], W);

    const Move = struct { k: u32, shift: Cpx, dist: f64 };
    var moves: [6 * 7 * 7]Move = undefined;
    var mi: usize = 0;
    for (0..6) |k| {
        var a: i32 = -3;
        while (a <= 3) : (a += 1) {
            var b: i32 = -3;
            while (b <= 3) : (b += 1) {
                const shift = Cpx{
                    .re = @as(f64, @floatFromInt(a)) + @as(f64, @floatFromInt(b)) * W.re,
                    .im = @as(f64, @floatFromInt(b)) * W.im,
                };
                const dest = Cpx.add(Cpx.mul(HOME, Wpow[k]), shift);
                const d = Cpx.abs(Cpx.sub(dest, HOME));
                moves[mi] = .{ .k = @intCast(k), .shift = shift, .dist = d };
                mi += 1;
            }
        }
    }
    std.mem.sort(Move, &moves, {}, struct {
        fn lessThan(_: void, x: Move, y: Move) bool {
            if (@abs(x.dist - y.dist) > 1e-12) return x.dist < y.dist;
            return x.k < y.k;
        }
    }.lessThan);

    const edge = @sqrt(4.0 * std.math.pi / (5.0 * @sqrt(3.0) * @as(f64, @floatFromInt(T))));
    for (moves[0..60]) |mv| {
        const v: Cpx = if (mv.k == 0)
            Cpx.scale(mv.shift, edge)
        else blk: {
            const one_m_wk = Cpx.sub(.{ .re = 1.0, .im = 0.0 }, Wpow[mv.k]);
            break :blk Cpx.scale(Cpx.sub(Cpx.div(mv.shift, one_m_wk), HOME), edge);
        };
        const towards = Vec3{ -v.im, v.re, 0.0 };
        const rv: Vec3 = if (mv.k == 0)
            towards
        else
            matVec3(rotVecToMat(towards), .{ 0.0, 0.0, @as(f64, @floatFromInt(mv.k)) * std.math.pi / 3.0 });
        try ops_list.append(allocator, rotVecToMat(rv));
    }
}

fn buildCasparKlugPlaces(allocator: Allocator, grp_i: *const SymmetryGroup, h: u32, k: u32, T: u32) ![]Mat3 {
    // Exact zero-dependency port of ShellFold `groups.mesh(h, k)` + `groups.places(h, k)`
    var corners_list: std.ArrayList(Vec3) = .empty;
    defer corners_list.deinit(allocator);
    const target_ang = 2.0 * std.math.pi / 5.0;
    for (grp_i.ops) |R| {
        const rv = matToRotVec(R);
        const ang = norm3(rv);
        if (@abs(ang - target_ang) < 1e-4) {
            const u = unit3(rv);
            var dup = false;
            for (corners_list.items) |prev| {
                if (vecDist3(u, prev) < 1e-3) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try corners_list.append(allocator, u);
        }
    }
    if (corners_list.items.len != 12) return error.InvalidIcosahedron;

    const f0 = corners_list.items[0];
    var ring5: [5]Vec3 = undefined;
    var r5n: usize = 0;
    for (corners_list.items[1..]) |v| {
        if (dot3(f0, v) > 0.3) {
            if (r5n < 5) {
                ring5[r5n] = v;
                r5n += 1;
            }
        }
    }
    if (r5n != 5) return error.InvalidIcosahedron;
    var f1 = ring5[0];
    var f2 = ring5[1];
    var best_d: f64 = std.math.inf(f64);
    for (1..5) |j| {
        const d = vecDist3(f1, ring5[j]);
        if (d < best_d) {
            best_d = d;
            f2 = ring5[j];
        }
    }
    if (dot3(f0, cross3(f1, f2)) < 0.0) std.mem.swap(Vec3, &f1, &f2);

    const hf: f64 = @floatFromInt(h);
    const kf: f64 = @floatFromInt(k);
    const Tf: f64 = @floatFromInt(T);
    const lim: i32 = @intCast(h + k);
    var face_pts: std.ArrayList(Vec3) = .empty;
    defer face_pts.deinit(allocator);
    var a_i: i32 = -lim;
    while (a_i <= lim) : (a_i += 1) {
        var b_i: i32 = -lim;
        while (b_i <= lim) : (b_i += 1) {
            const af: f64 = @floatFromInt(a_i);
            const bf: f64 = @floatFromInt(b_i);
            // steps = [a, b] @ inv([[h, k], [-k, h+k]]) = (1/T) * [a*(h+k) + b*k, -a*k + b*h]
            const s0 = (af * (hf + kf) + bf * kf) / Tf;
            const s1 = (-af * kf + bf * hf) / Tf;
            const w0 = 1.0 - s0 - s1;
            if (w0 > -1e-6 and s0 > -1e-6 and s1 > -1e-6) {
                const p = unit3(add3(add3(mul3(f0, w0), mul3(f1, s0)), mul3(f2, s1)));
                try face_pts.append(allocator, p);
            }
        }
    }

    var pts: std.ArrayList(Vec3) = .empty;
    defer pts.deinit(allocator);
    for (grp_i.ops) |R| {
        for (face_pts.items) |fp| {
            const q = unit3(matVec3(R, fp));
            var dup = false;
            for (pts.items) |prev| {
                if (vecDist3(q, prev) < 1e-4) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try pts.append(allocator, q);
        }
    }

    const V = pts.items.len;
    const Tri = struct { a: Vec3, b: Vec3, c: Vec3 };
    var corners3: std.ArrayList(Tri) = .empty;
    defer corners3.deinit(allocator);

    const Nbr = struct { idx: usize, d2: f64 };
    var nbrs = try allocator.alloc(Nbr, V);
    defer allocator.free(nbrs);

    for (0..V) |i| {
        for (0..V) |j| nbrs[j] = .{ .idx = j, .d2 = distSq3(pts.items[i], pts.items[j]) };
        std.mem.sort(Nbr, nbrs, {}, struct {
            fn lessThan(_: void, x: Nbr, y: Nbr) bool {
                return x.d2 < y.d2;
            }
        }.lessThan);
        const k_lim = @min(V, 12);
        for (1..k_lim) |ni| {
            const j = nbrs[ni].idx;
            if (j <= i) continue;
            for (ni + 1..k_lim) |nj| {
                const l = nbrs[nj].idx;
                if (l <= i) continue;
                const pi = pts.items[i];
                const pj = pts.items[j];
                const pl = pts.items[l];
                var nrm = cross3(sub3(pj, pi), sub3(pl, pi));
                const nlen = norm3(nrm);
                if (nlen < 1e-9) continue;
                nrm = mul3(nrm, 1.0 / nlen);
                const va = pi;
                var vb = pj;
                var vc = pl;
                if (dot3(nrm, pi) < 0.0) {
                    nrm = mul3(nrm, -1.0);
                    std.mem.swap(Vec3, &vb, &vc);
                }
                const plane_d = dot3(nrm, va);
                var is_hull = true;
                for (pts.items, 0..) |pm, m| {
                    if (m == i or m == j or m == l) continue;
                    if (dot3(nrm, pm) > plane_d + 1e-6) {
                        is_hull = false;
                        break;
                    }
                }
                if (is_hull) {
                    try corners3.append(allocator, .{ .a = va, .b = vb, .c = vc });
                    try corners3.append(allocator, .{ .a = vb, .b = vc, .c = va });
                    try corners3.append(allocator, .{ .a = vc, .b = va, .c = vb });
                }
            }
        }
    }

    const FrameCand = struct { z: Vec3, mat: Mat3, rank_key: f64 };
    var fcands = try allocator.alloc(FrameCand, corners3.items.len);
    defer allocator.free(fcands);
    const ref_dir = add3(add3(f0, mul3(f1, 0.01)), mul3(f2, 0.003));
    for (corners3.items, 0..) |tri, ci| {
        const z = unit3(add3(add3(mul3(tri.a, 4.0), tri.b), tri.c));
        const y = unit3(cross3(z, sub3(tri.b, tri.a)));
        const x = cross3(y, z);
        const P = Mat3{
            .{ x[0], y[0], z[0] },
            .{ x[1], y[1], z[1] },
            .{ x[2], y[2], z[2] },
        };
        fcands[ci] = .{ .z = z, .mat = P, .rank_key = dot3(z, ref_dir) };
    }
    std.mem.sort(FrameCand, fcands, {}, struct {
        fn lessThan(_: void, a: FrameCand, b: FrameCand) bool {
            return a.rank_key > b.rank_key;
        }
    }.lessThan);

    var chosen_z: std.ArrayList(Vec3) = .empty;
    defer chosen_z.deinit(allocator);
    var chosen_p: std.ArrayList(Mat3) = .empty;
    errdefer chosen_p.deinit(allocator);

    for (fcands) |fc| {
        var in_orbit = false;
        for (chosen_z.items) |cz| {
            for (grp_i.ops) |R| {
                if (dot3(fc.z, matVec3(R, cz)) > 1.0 - 1e-5) {
                    in_orbit = true;
                    break;
                }
            }
            if (in_orbit) break;
        }
        if (!in_orbit) {
            try chosen_z.append(allocator, fc.z);
            try chosen_p.append(allocator, fc.mat);
            if (chosen_p.items.len == T) break;
        }
    }
    if (chosen_p.items.len != T) return error.CasparKlugLatticeMismatch;
    return chosen_p.toOwnedSlice(allocator);
}

// ============================================================================
// Linear Algebra & Group Generation Helpers
// ============================================================================

fn generatePointGroup(allocator: Allocator, list: *std.ArrayList(Mat3), gens: []const Mat3) !void {
    try list.append(allocator, eye3());
    var i: usize = 0;
    while (i < list.items.len) : (i += 1) {
        const cur = list.items[i];
        for (gens) |g| {
            const cand = matMul3(g, cur);
            var exists = false;
            for (list.items) |prev| {
                if (matFrobDist(cand, prev) < 1e-4) {
                    exists = true;
                    break;
                }
            }
            if (!exists) try list.append(allocator, cand);
        }
        if (list.items.len > 128) return error.GroupClosureOverflow;
    }
}

fn computeQuickClash(group: *const SymmetryGroup, ca: []const Vec3, Q: Mat3, s: Vec3) f64 {
    const n = ca.len;
    if (n == 0) return 0.0;
    var pts: [64]Vec3 = undefined;
    const m = @min(n, 64);
    for (0..m) |i| pts[i] = add3(matVec3(Q, ca[i]), s);
    var clashed: [64]bool = @splat(false);
    for (1..group.ops.len) |g| {
        for (0..m) |i| {
            if (clashed[i]) continue;
            for (0..m) |j| {
                const pg = group.apply(g, pts[j]);
                if (distSq3(pts[i], pg) < 12.25) {
                    clashed[i] = true;
                    break;
                }
            }
        }
    }
    var cnt: f64 = 0;
    for (0..m) |i| if (clashed[i]) {
        cnt += 1;
    };
    return cnt / @as(f64, @floatFromInt(m));
}

pub fn kabschRt(src: []const Vec3, dst: []const Vec3) struct { R: Mat3, t: Vec3 } {
    const n = src.len;
    if (n < 3) return .{ .R = eye3(), .t = .{ 0, 0, 0 } };
    const inv_n = 1.0 / @as(f64, @floatFromInt(n));
    var cs: Vec3 = .{ 0, 0, 0 };
    var ct: Vec3 = .{ 0, 0, 0 };
    for (0..n) |i| {
        cs = add3(cs, src[i]);
        ct = add3(ct, dst[i]);
    }
    cs = mul3(cs, inv_n);
    ct = mul3(ct, inv_n);
    var H: Mat3 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..n) |i| {
        const p = sub3(src[i], cs);
        const q = sub3(dst[i], ct);
        for (0..3) |a| {
            for (0..3) |b| H[a][b] += p[a] * q[b];
        }
    }
    const R = rgi.kabschRotation(H);
    const t = sub3(ct, matVec3(R, cs));
    return .{ .R = R, .t = t };
}

fn eye3() Mat3 {
    return .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
}

fn rotZ(ang: f64) Mat3 {
    const c = @cos(ang);
    const s = @sin(ang);
    return .{ .{ c, -s, 0 }, .{ s, c, 0 }, .{ 0, 0, 1 } };
}

fn rotAxisAngle(axis_raw: Vec3, ang: f64) Mat3 {
    const a = unit3(axis_raw);
    const c = @cos(ang);
    const s = @sin(ang);
    const omc = 1.0 - c;
    return .{
        .{ c + a[0] * a[0] * omc, a[0] * a[1] * omc - a[2] * s, a[0] * a[2] * omc + a[1] * s },
        .{ a[1] * a[0] * omc + a[2] * s, c + a[1] * a[1] * omc, a[1] * a[2] * omc - a[0] * s },
        .{ a[2] * a[0] * omc - a[1] * s, a[2] * a[1] * omc + a[0] * s, c + a[2] * a[2] * omc },
    };
}

fn rotVecToMat(v: Vec3) Mat3 {
    const ang = norm3(v);
    if (ang < 1e-12) return eye3();
    return rotAxisAngle(v, ang);
}

fn matToRotVec(R: Mat3) Vec3 {
    const tr = R[0][0] + R[1][1] + R[2][2];
    const cos_a = std.math.clamp((tr - 1.0) * 0.5, -1.0, 1.0);
    const ang = std.math.acos(cos_a);
    if (ang < 1e-8) return .{ 0, 0, 0 };
    if (std.math.pi - ang < 1e-4) {
        // 180-degree rotation: extract axis from symmetric (R + I) / 2
        var best_v: Vec3 = .{ 0, 0, 0 };
        var best_n: f64 = -1.0;
        for (0..3) |col| {
            const v = Vec3{
                R[0][col] + (if (col == 0) @as(f64, 1.0) else 0.0),
                R[1][col] + (if (col == 1) @as(f64, 1.0) else 0.0),
                R[2][col] + (if (col == 2) @as(f64, 1.0) else 0.0),
            };
            const nv = norm3(v);
            if (nv > best_n) {
                best_n = nv;
                best_v = v;
            }
        }
        return mul3(unit3(best_v), ang);
    }
    const denom = 2.0 * @sin(ang);
    return mul3(.{ (R[2][1] - R[1][2]) / denom, (R[0][2] - R[2][0]) / denom, (R[1][0] - R[0][1]) / denom }, ang);
}

fn alignAxisWithSpin(src_u: Vec3, dst_u: Vec3, spin: f64) Mat3 {
    const d = std.math.clamp(dot3(src_u, dst_u), -1.0, 1.0);
    const base: Mat3 = if (d > 0.999999)
        eye3()
    else if (d < -0.999999) blk: {
        const ref: Vec3 = if (@abs(src_u[0]) < 0.8) .{ 1, 0, 0 } else .{ 0, 1, 0 };
        break :blk rotAxisAngle(cross3(src_u, ref), std.math.pi);
    } else rotAxisAngle(cross3(src_u, dst_u), std.math.acos(d));
    return matMul3(rotAxisAngle(dst_u, spin), base);
}

fn randomRotation(rng: std.Random) Mat3 {
    var q: [4]f64 = .{ randn64(rng), randn64(rng), randn64(rng), randn64(rng) };
    const qn = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (qn < 1e-12) return eye3();
    for (&q) |*v| v.* /= qn;
    const w = q[0];
    const x = q[1];
    const y = q[2];
    const z = q[3];
    return .{
        .{ 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w) },
        .{ 2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w) },
        .{ 2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y) },
    };
}

fn randomUnitVec(rng: std.Random) Vec3 {
    return unit3(.{ randn64(rng), randn64(rng), randn64(rng) });
}

fn randn64(rng: std.Random) f64 {
    const r1 = @max(rng.float(f64), 1e-12);
    const r2 = rng.float(f64);
    return @sqrt(-2.0 * @log(r1)) * @cos(2.0 * std.math.pi * r2);
}

fn solveRegularized3x3(A: Mat3, b: Vec3, lam: f64) Vec3 {
    // Solve (A^T A + lam I) x = A^T b
    var M: Mat3 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    var rhs: Vec3 = .{ 0, 0, 0 };
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f64 = if (i == j) lam else 0.0;
            for (0..3) |k| s += A[k][i] * A[k][j];
            M[i][j] = s;
        }
        var r: f64 = 0.0;
        for (0..3) |k| r += A[k][i] * b[k];
        rhs[i] = r;
    }
    return solve3x3(M, rhs) orelse .{ 0, 0, 0 };
}

fn solve3x3(M_in: Mat3, b_in: Vec3) ?Vec3 {
    var A = M_in;
    var b = b_in;
    for (0..3) |col| {
        var piv = col;
        var mx = @abs(A[col][col]);
        for (col + 1..3) |r| {
            if (@abs(A[r][col]) > mx) {
                mx = @abs(A[r][col]);
                piv = r;
            }
        }
        if (mx < 1e-14) return null;
        if (piv != col) {
            std.mem.swap([3]f64, &A[col], &A[piv]);
            std.mem.swap(f64, &b[col], &b[piv]);
        }
        for (col + 1..3) |r| {
            const f = A[r][col] / A[col][col];
            for (col..3) |c| A[r][c] -= f * A[col][c];
            b[r] -= f * b[col];
        }
    }
    var x: Vec3 = .{ 0, 0, 0 };
    var i: usize = 3;
    while (i > 0) {
        i -= 1;
        var s = b[i];
        for (i + 1..3) |c| s -= A[i][c] * x[c];
        x[i] = s / A[i][i];
    }
    return x;
}

fn solve6x6(M_in: [6][6]f64, b_in: [6]f64) ?[6]f64 {
    var A = M_in;
    var b = b_in;
    for (0..6) |col| {
        var piv = col;
        var mx = @abs(A[col][col]);
        for (col + 1..6) |r| {
            if (@abs(A[r][col]) > mx) {
                mx = @abs(A[r][col]);
                piv = r;
            }
        }
        if (mx < 1e-14) return null;
        if (piv != col) {
            std.mem.swap([6]f64, &A[col], &A[piv]);
            std.mem.swap(f64, &b[col], &b[piv]);
        }
        for (col + 1..6) |r| {
            const f = A[r][col] / A[col][col];
            for (col..6) |c| A[r][c] -= f * A[col][c];
            b[r] -= f * b[col];
        }
    }
    var x: [6]f64 = .{ 0, 0, 0, 0, 0, 0 };
    var i: usize = 6;
    while (i > 0) {
        i -= 1;
        var s = b[i];
        for (i + 1..6) |c| s -= A[i][c] * x[c];
        x[i] = s / A[i][i];
    }
    return x;
}

fn matMul3(A: Mat3, B: Mat3) Mat3 {
    var C: Mat3 = undefined;
    for (0..3) |i| {
        for (0..3) |j| {
            C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
        }
    }
    return C;
}

fn matSub3(A: Mat3, B: Mat3) Mat3 {
    var C: Mat3 = undefined;
    for (0..3) |i| {
        for (0..3) |j| C[i][j] = A[i][j] - B[i][j];
    }
    return C;
}

fn matT3(A: Mat3) Mat3 {
    return .{
        .{ A[0][0], A[1][0], A[2][0] },
        .{ A[0][1], A[1][1], A[2][1] },
        .{ A[0][2], A[1][2], A[2][2] },
    };
}

fn matVec3(A: Mat3, v: Vec3) Vec3 {
    return .{
        A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
        A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
        A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
    };
}

fn matFrobDist(A: Mat3, B: Mat3) f64 {
    var s: f64 = 0;
    for (0..3) |i| {
        for (0..3) |j| {
            const d = A[i][j] - B[i][j];
            s += d * d;
        }
    }
    return @sqrt(s);
}

fn add3(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}
fn sub3(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}
fn mul3(a: Vec3, s: f64) Vec3 {
    return .{ a[0] * s, a[1] * s, a[2] * s };
}
fn dot3(a: Vec3, b: Vec3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
fn cross3(a: Vec3, b: Vec3) Vec3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
fn norm3(a: Vec3) f64 {
    return @sqrt(dot3(a, a));
}
fn unit3(a: Vec3) Vec3 {
    const n = norm3(a);
    if (n < 1e-12) return .{ 0, 0, 1 };
    return mul3(a, 1.0 / n);
}
fn distSq3(a: Vec3, b: Vec3) f64 {
    const d = sub3(a, b);
    return dot3(d, d);
}
fn vecDist3(a: Vec3, b: Vec3) f64 {
    return @sqrt(distSq3(a, b));
}

// ============================================================================
// Unit Tests
// ============================================================================

test "SymmetryGroup generates exact closed C, D, T, O, I, and H groups" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { kind: GroupKind, expected_order: usize }{
        .{ .kind = .{ .C = 5 }, .expected_order = 5 },
        .{ .kind = .{ .D = 4 }, .expected_order = 8 },
        .{ .kind = .T, .expected_order = 12 },
        .{ .kind = .O, .expected_order = 24 },
        .{ .kind = .I, .expected_order = 60 },
        .{ .kind = .{ .H = .{ .twist_deg = 22.0, .rise = 1.4, .order = 1, .dyad = false, .steps = 5 } }, .expected_order = 11 },
    };

    for (cases) |tc| {
        var grp = try SymmetryGroup.init(allocator, tc.kind);
        defer grp.deinit();
        try std.testing.expectEqual(tc.expected_order, grp.ops.len);
        // Identity must be at index 0
        try std.testing.expect(matFrobDist(grp.ops[0], eye3()) < 1e-10);
        // Every op must be proper orthogonal (R^T R = I, det = +1)
        for (grp.ops) |R| {
            try std.testing.expect(matFrobDist(matMul3(matT3(R), R), eye3()) < 1e-9);
            const det = R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) -
                R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) +
                R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), det, 1e-9);
        }
        // For point groups, every relative[a][b] must be a valid group element (< G)
        if (!grp.is_helical) {
            for (grp.relative) |rel_g| {
                try std.testing.expect(rel_g < grp.ops.len);
            }
        }
    }
}

test "fitSymmetryFromOligomer recovers exact Octahedral (O) 24-mer pose and SymmetryGlue projects cleanly" {
    const allocator = std.testing.allocator;
    var grp = try SymmetryGroup.init(allocator, .O);
    defer grp.deinit();

    // Create a synthetic 12-residue ASU motif placed at radius ~25 A in canonical O frame
    const n_res: usize = 12;
    var atoms: [n_res]boltz2.AtomRecord = undefined;
    var true_asu: [n_res * 3]f32 = undefined;
    for (0..n_res) |r| {
        const an: [4]u8 = .{ 'C', 'A', ' ', ' ' };
        const cid: [8]u8 = .{ 'A', 'L', 'A', ' ', ' ', ' ', ' ', ' ' };
        atoms[r] = .{
            .is_het = false,
            .element = 6,
            .atom_name = an,
            .atom_name_len = 2,
            .comp_id = cid,
            .comp_id_len = 3,
            .chain_id = 'A',
            .entity_id = 1,
            .resseq = @intCast(r + 1),
        };
        const t = @as(f64, @floatFromInt(r)) * 0.45;
        true_asu[r * 3 + 0] = @floatCast(26.0 + 2.2 * @cos(t));
        true_asu[r * 3 + 1] = @floatCast(10.0 + 2.2 * @sin(t));
        true_asu[r * 3 + 2] = @floatCast(17.0 + 0.8 * @as(f64, @floatFromInt(r)) - 4.0);
    }

    // Pick op 0 + 3 nearest contacting neighbors in O, apply a random rigid transform to create a mock oligomer prediction!
    const nbrs = try selectContactingNeighbors(allocator, &grp, &atoms, &true_asu, 4);
    defer allocator.free(nbrs);

    var prng = std.Random.DefaultPrng.init(123);
    const rng = prng.random();
    const R_rand = randomRotation(rng);
    const t_rand = Vec3{ 42.0, -17.0, 29.0 };

    const oligo = try allocator.alloc(f32, 4 * n_res * 3);
    defer allocator.free(oligo);
    for (0..4) |c| {
        const g = nbrs[c];
        for (0..n_res) |r| {
            const p0 = Vec3{ true_asu[r * 3], true_asu[r * 3 + 1], true_asu[r * 3 + 2] };
            const pg = grp.apply(g, p0);
            const pr = add3(matVec3(R_rand, pg), t_rand);
            const o = (c * n_res + r) * 3;
            oligo[o + 0] = @floatCast(pr[0]);
            oligo[o + 1] = @floatCast(pr[1]);
            oligo[o + 2] = @floatCast(pr[2]);
        }
    }

    var fitted = try fitSymmetryFromOligomer(allocator, &grp, &atoms, oligo, 4, 7, 80);
    defer fitted.deinit();
    try std.testing.expect(fitted.fit_rmsd < 0.1);
    try std.testing.expect(fitted.clash_frac < 0.05);

    // Test SymmetryGlue projection: add 1.5 A asymmetric noise to oligomer, project, verify exact symmetry!
    var glue = try SymmetryGlue.init(allocator, &grp, fitted.crop_ops, &atoms, fitted.asu_coords);
    defer glue.deinit();
    const noisy = try allocator.dupe(f32, oligo);
    defer allocator.free(noisy);
    for (noisy) |*v| v.* += @floatCast(0.8 * randn64(rng));

    try glue.project(noisy, 5.0);
    // After projection, all 4 copies must map back to the exact same ASU (< 1e-4 A spread)
    var fitted_after = try fitSymmetryFromOligomer(allocator, &grp, &atoms, noisy, 4, 7, 40);
    defer fitted_after.deinit();
    try std.testing.expect(fitted_after.fit_rmsd < 0.01);
}

test "Caspar-Klug T=1,3,4,7 quasi-symmetry lattice generates exact 60*T proper rotations & chirality" {
    const allocator = std.testing.allocator;
    try std.testing.expect(latticeHK(2) == null);
    try std.testing.expect(latticeHK(5) == null);
    try std.testing.expect(!isHanded(3));
    try std.testing.expect(!isHanded(4));
    try std.testing.expect(isHanded(7));

    for ([_]u32{ 1, 3, 4, 7 }) |T| {
        var patch = try SymmetryGroup.init(allocator, .{ .CK = T });
        defer patch.deinit();
        try std.testing.expectEqual(@as(usize, 60), patch.ops.len);
        try std.testing.expect(matFrobDist(patch.ops[0], eye3()) < 1e-10);

        var ck = try CasparKlugExpansion.init(allocator, T, false);
        defer ck.deinit();
        try std.testing.expectEqual(@as(usize, T), ck.places.len);
        try std.testing.expectEqual(@as(usize, 60 * T), ck.all_ops.len);
        for (ck.all_ops) |R| {
            try std.testing.expect(matFrobDist(matMul3(matT3(R), R), eye3()) < 1e-9);
            const det = R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) -
                R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) +
                R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), det, 1e-9);
        }
    }

    // Verify T=7 laevo (2,1) and dextro (1,2) produce distinct chiral lattices
    var ck7_l = try CasparKlugExpansion.init(allocator, 7, false);
    defer ck7_l.deinit();
    var ck7_d = try CasparKlugExpansion.init(allocator, 7, true);
    defer ck7_d.deinit();
    try std.testing.expectEqual(@as(u32, 2), ck7_l.h);
    try std.testing.expectEqual(@as(u32, 1), ck7_l.k);
    try std.testing.expectEqual(@as(u32, 1), ck7_d.h);
    try std.testing.expectEqual(@as(u32, 2), ck7_d.k);
    var max_diff: f64 = 0.0;
    for (0..7) |p| {
        const d = matFrobDist(ck7_l.places[p], ck7_d.places[p]);
        if (d > max_diff) max_diff = d;
    }
    try std.testing.expect(max_diff > 0.1);
}

test "autoDetectSymmetry recovers Octahedral (O) from synthetic 4-copy oligomer" {
    const allocator = std.testing.allocator;
    var grp_o = try SymmetryGroup.init(allocator, .O);
    defer grp_o.deinit();

    const n_res: usize = 12;
    var atoms: [n_res]boltz2.AtomRecord = undefined;
    var true_asu: [n_res * 3]f32 = undefined;
    for (0..n_res) |r| {
        const an: [4]u8 = .{ 'C', 'A', ' ', ' ' };
        const cid: [8]u8 = .{ 'A', 'L', 'A', ' ', ' ', ' ', ' ', ' ' };
        atoms[r] = .{
            .is_het = false,
            .element = 6,
            .atom_name = an,
            .atom_name_len = 2,
            .comp_id = cid,
            .comp_id_len = 3,
            .chain_id = 'A',
            .entity_id = 1,
            .resseq = @intCast(r + 1),
        };
        const t = @as(f64, @floatFromInt(r)) * 0.45;
        true_asu[r * 3 + 0] = @floatCast(13.0 + 3.5 * @cos(t));
        true_asu[r * 3 + 1] = @floatCast(6.0 + 3.5 * @sin(t));
        true_asu[r * 3 + 2] = @floatCast(9.0 + 1.1 * @as(f64, @floatFromInt(r)) - 6.0);
    }
    const nbrs = try selectContactingNeighbors(allocator, &grp_o, &atoms, &true_asu, 4);
    defer allocator.free(nbrs);

    var prng = std.Random.DefaultPrng.init(777);
    const rng = prng.random();
    const R_rand = randomRotation(rng);
    const t_rand = Vec3{ -15.0, 33.0, 12.0 };
    const oligo = try allocator.alloc(f32, 4 * n_res * 3);
    defer allocator.free(oligo);
    for (0..4) |c| {
        for (0..n_res) |r| {
            const p0 = Vec3{ true_asu[r * 3], true_asu[r * 3 + 1], true_asu[r * 3 + 2] };
            const pg = grp_o.apply(nbrs[c], p0);
            const pr = add3(matVec3(R_rand, pg), t_rand);
            const o = (c * n_res + r) * 3;
            oligo[o + 0] = @floatCast(pr[0]);
            oligo[o + 1] = @floatCast(pr[1]);
            oligo[o + 2] = @floatCast(pr[2]);
        }
    }

    var auto_res = try autoDetectSymmetry(allocator, &atoms, oligo, 4, 42);
    defer auto_res.deinit();
    try std.testing.expectEqual(GroupKind.O, auto_res.best_kind);
    try std.testing.expect(auto_res.best_fit.fit_rmsd < 0.15);
    try std.testing.expect(auto_res.best_report.connected);
}
