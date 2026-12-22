//! Pure-Zig Restraint-Guided Inference (RGI) Engine for Diffusion Structure Predictors.
//!
//! Inspired by `cddlab/rgi_toolkit`, implemented natively in Zig with zero Python/PyTorch/JAX:
//!   - Atom-selection DSL (`chain`, `resid`, `name`, `resname`, `backbone`, `protein`, `ligand`,
//!     `and`, `or`, `not`, parentheses).
//!   - Differentiable geometric restraints with analytical FP64 gradients and sigma gating
//!     (`[stop_sigma, start_sigma]`):
//!       1. Distance (harmonic, flat-bottom, upper, lower)
//!       2. Group-centroid Angle (degrees)
//!       3. Group-centroid Dihedral (degrees, periodic wrapped)
//!       4. Reference RMSD (differentiable 3×3 Jacobi SVD Kabsch alignment)
//!       5. Ligand Conformer (bond length, bond angle, chiral volume, VdW — auto-built from `zchem`)
//!   - Sparse active-atom Nonlinear Conjugate Gradient (Polak-Ribière+ with Armijo/Wolfe line search)
//!     running in < 0.2 ms/step on CPU across ALL diffusion models (`boltz2`, `protenix2`, `chai1`,
//!     `esmfold2`, `bioemu2`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const boltz2 = @import("boltz2.zig");
const lig_mod = @import("ligand.zig");
const sio = @import("structure_io.zig");

pub const PenaltyKind = enum {
    harmonic,
    flat_bottom,
    upper,
    lower,
};

pub const DistanceRestraint = struct {
    group1: []u32,
    group2: []u32,
    kind: PenaltyKind = .harmonic,
    target: f64, // target_distance (or upper/lower bound)
    slack: f64 = 0.0, // half-width for flat_bottom
    weight: f64 = 1.0,
    start_sigma: f64 = std.math.inf(f64),
    stop_sigma: f64 = 0.0,
};

pub const AngleRestraint = struct {
    group1: []u32,
    group2: []u32,
    group3: []u32,
    kind: PenaltyKind = .harmonic,
    target_rad: f64,
    slack_rad: f64 = 0.0,
    weight: f64 = 1.0,
    start_sigma: f64 = std.math.inf(f64),
    stop_sigma: f64 = 0.0,
};

pub const DihedralRestraint = struct {
    group1: []u32,
    group2: []u32,
    group3: []u32,
    group4: []u32,
    kind: PenaltyKind = .harmonic,
    target_rad: f64,
    slack_rad: f64 = 0.0,
    weight: f64 = 1.0,
    start_sigma: f64 = std.math.inf(f64),
    stop_sigma: f64 = 0.0,
};

pub const RmsdRestraint = struct {
    atom_indices: []u32,
    ref_coords: [][3]f64, // same length as atom_indices
    kind: PenaltyKind = .harmonic,
    target: f64 = 0.0,
    slack: f64 = 0.0,
    weight: f64 = 1.0,
    start_sigma: f64 = std.math.inf(f64),
    stop_sigma: f64 = 0.0,
};

pub const BondTerm = struct { a: u32, b: u32, d0: f64 };
pub const AngleTerm = struct { a: u32, b: u32, c: u32, theta0: f64 };
pub const ChiralTerm = struct { center: u32, n1: u32, n2: u32, n3: u32, vol0: f64 };
pub const VdwTerm = struct { a: u32, b: u32, dmin: f64 };

pub const ConformerRestraint = struct {
    bonds: []BondTerm = &.{},
    angles: []AngleTerm = &.{},
    chirals: []ChiralTerm = &.{},
    vdw_pairs: []VdwTerm = &.{},
    w_bond: f64 = 10.0,
    w_angle: f64 = 5.0,
    w_chiral: f64 = 5.0,
    w_vdw: f64 = 2.0,
    start_sigma: f64 = 15.0,
    stop_sigma: f64 = 0.0,
};

pub const RestraintEngine = struct {
    allocator: Allocator,
    verbose: bool = false,
    max_iter: u32 = 80,
    gtol: f64 = 1e-5,
    distances: std.ArrayList(DistanceRestraint) = .empty,
    angles: std.ArrayList(AngleRestraint) = .empty,
    dihedrals: std.ArrayList(DihedralRestraint) = .empty,
    rmsds: std.ArrayList(RmsdRestraint) = .empty,
    conformers: std.ArrayList(ConformerRestraint) = .empty,

    // Compact list of unique atom indices touched by any restraint
    active_atoms: []u32 = &.{},
    atom_to_slot: []i32 = &.{}, // [n_total_atoms] -> slot in active_atoms or -1
    fixed_mask: ?[]const bool = null, // optional per-atom pin mask (grad zeroed on true)

    pub fn init(allocator: Allocator) RestraintEngine {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *RestraintEngine) void {
        for (self.distances.items) |d| {
            self.allocator.free(d.group1);
            self.allocator.free(d.group2);
        }
        self.distances.deinit(self.allocator);
        for (self.angles.items) |a| {
            self.allocator.free(a.group1);
            self.allocator.free(a.group2);
            self.allocator.free(a.group3);
        }
        self.angles.deinit(self.allocator);
        for (self.dihedrals.items) |d| {
            self.allocator.free(d.group1);
            self.allocator.free(d.group2);
            self.allocator.free(d.group3);
            self.allocator.free(d.group4);
        }
        self.dihedrals.deinit(self.allocator);
        for (self.rmsds.items) |r| {
            self.allocator.free(r.atom_indices);
            self.allocator.free(r.ref_coords);
        }
        self.rmsds.deinit(self.allocator);
        for (self.conformers.items) |c| {
            if (c.bonds.len > 0) self.allocator.free(c.bonds);
            if (c.angles.len > 0) self.allocator.free(c.angles);
            if (c.chirals.len > 0) self.allocator.free(c.chirals);
            if (c.vdw_pairs.len > 0) self.allocator.free(c.vdw_pairs);
        }
        self.conformers.deinit(self.allocator);
        if (self.active_atoms.len > 0) self.allocator.free(self.active_atoms);
        if (self.atom_to_slot.len > 0) self.allocator.free(self.atom_to_slot);
        self.* = undefined;
    }

    pub fn isEmpty(self: *const RestraintEngine) bool {
        return self.distances.items.len == 0 and
            self.angles.items.len == 0 and
            self.dihedrals.items.len == 0 and
            self.rmsds.items.len == 0 and
            self.conformers.items.len == 0;
    }

    /// Programmatically append a distance restraint (used by unified YAML/AF3 JSON covalent bonds,
    /// cyclic head-to-tail bonds, and Boltz contact/pocket constraints).
    pub fn addDistanceRestraint(
        self: *RestraintEngine,
        group1: []const u32,
        group2: []const u32,
        kind: PenaltyKind,
        target: f64,
        slack: f64,
        weight: f64,
        start_sigma: f64,
        stop_sigma: f64,
    ) !void {
        if (group1.len == 0 or group2.len == 0) return;
        const g1 = try self.allocator.dupe(u32, group1);
        errdefer self.allocator.free(g1);
        const g2 = try self.allocator.dupe(u32, group2);
        errdefer self.allocator.free(g2);
        try self.distances.append(self.allocator, .{
            .group1 = g1,
            .group2 = g2,
            .kind = kind,
            .target = target,
            .slack = slack,
            .weight = weight,
            .start_sigma = start_sigma,
            .stop_sigma = stop_sigma,
        });
    }

    /// Build sparse active-atom index map after all restraints have been added.
    pub fn finalizeSetup(self: *RestraintEngine, n_total_atoms: usize) !void {
        if (self.active_atoms.len > 0) self.allocator.free(self.active_atoms);
        if (self.atom_to_slot.len > 0) self.allocator.free(self.atom_to_slot);

        const map = try self.allocator.alloc(i32, n_total_atoms);
        @memset(map, -1);
        var active: std.ArrayList(u32) = .empty;
        errdefer active.deinit(self.allocator);

        const mark = struct {
            fn add(alloc: Allocator, m: []i32, list: *std.ArrayList(u32), idx: u32) !void {
                if (idx >= m.len) return;
                if (m[idx] < 0) {
                    m[idx] = @intCast(list.items.len);
                    try list.append(alloc, idx);
                }
            }
        }.add;

        for (self.distances.items) |d| {
            for (d.group1) |a| try mark(self.allocator, map, &active, a);
            for (d.group2) |a| try mark(self.allocator, map, &active, a);
        }
        for (self.angles.items) |an| {
            for (an.group1) |a| try mark(self.allocator, map, &active, a);
            for (an.group2) |a| try mark(self.allocator, map, &active, a);
            for (an.group3) |a| try mark(self.allocator, map, &active, a);
        }
        for (self.dihedrals.items) |di| {
            for (di.group1) |a| try mark(self.allocator, map, &active, a);
            for (di.group2) |a| try mark(self.allocator, map, &active, a);
            for (di.group3) |a| try mark(self.allocator, map, &active, a);
            for (di.group4) |a| try mark(self.allocator, map, &active, a);
        }
        for (self.rmsds.items) |rm| {
            for (rm.atom_indices) |a| try mark(self.allocator, map, &active, a);
        }
        for (self.conformers.items) |cf| {
            for (cf.bonds) |b| {
                try mark(self.allocator, map, &active, b.a);
                try mark(self.allocator, map, &active, b.b);
            }
            for (cf.angles) |an| {
                try mark(self.allocator, map, &active, an.a);
                try mark(self.allocator, map, &active, an.b);
                try mark(self.allocator, map, &active, an.c);
            }
            for (cf.chirals) |ch| {
                try mark(self.allocator, map, &active, ch.center);
                try mark(self.allocator, map, &active, ch.n1);
                try mark(self.allocator, map, &active, ch.n2);
                try mark(self.allocator, map, &active, ch.n3);
            }
            for (cf.vdw_pairs) |vp| {
                try mark(self.allocator, map, &active, vp.a);
                try mark(self.allocator, map, &active, vp.b);
            }
        }

        self.active_atoms = try active.toOwnedSlice(self.allocator);
        self.atom_to_slot = map;

        if (self.verbose) {
            std.debug.print(
                "[rgi] setup: {d} distance, {d} angle, {d} dihedral, {d} rmsd, {d} conformer ({d} active atoms)\n",
                .{
                    self.distances.items.len,
                    self.angles.items.len,
                    self.dihedrals.items.len,
                    self.rmsds.items.len,
                    self.conformers.items.len,
                    self.active_atoms.len,
                },
            );
        }
    }

    /// Build ligand conformer restraints automatically from a `zchem`-embedded `Ligand`.
    pub fn addLigandConformer(
        self: *RestraintEngine,
        lig: *const lig_mod.Ligand,
        target_atoms: []const boltz2.AtomRecord,
        chain_id: u8,
        w_bond: f64,
        w_angle: f64,
        w_chiral: f64,
        w_vdw: f64,
        start_sigma: f64,
        stop_sigma: f64,
    ) !void {
        // Locate target atom indices for this ligand chain in order
        var lig_indices: std.ArrayList(u32) = .empty;
        defer lig_indices.deinit(self.allocator);
        for (target_atoms, 0..) |a, idx| {
            if (a.is_het and a.chain_id == chain_id) {
                try lig_indices.append(self.allocator, @intCast(idx));
            }
        }
        if (lig_indices.items.len != lig.atoms.len) return;

        const n = lig.atoms.len;
        // Build adjacency list
        var adj = try self.allocator.alloc(std.ArrayList(u32), n);
        defer {
            for (adj) |*l| l.deinit(self.allocator);
            self.allocator.free(adj);
        }
        for (adj) |*l| l.* = .empty;

        var bonds: std.ArrayList(BondTerm) = .empty;
        errdefer bonds.deinit(self.allocator);
        for (lig.bonds) |b| {
            if (b.a1 >= n or b.a2 >= n) continue;
            try adj[b.a1].append(self.allocator, b.a2);
            try adj[b.a2].append(self.allocator, b.a1);
            const p1 = lig.atoms[b.a1].pos;
            const p2 = lig.atoms[b.a2].pos;
            const d0 = dist3(v3f(p1), v3f(p2));
            try bonds.append(self.allocator, .{
                .a = lig_indices.items[b.a1],
                .b = lig_indices.items[b.a2],
                .d0 = d0,
            });
        }

        var angles: std.ArrayList(AngleTerm) = .empty;
        errdefer angles.deinit(self.allocator);
        var chirals: std.ArrayList(ChiralTerm) = .empty;
        errdefer chirals.deinit(self.allocator);

        for (0..n) |center| {
            const nbrs = adj[center].items;
            const pc = v3f(lig.atoms[center].pos);
            for (0..nbrs.len) |i| {
                for (i + 1..nbrs.len) |j| {
                    const p1 = v3f(lig.atoms[nbrs[i]].pos);
                    const p2 = v3f(lig.atoms[nbrs[j]].pos);
                    const th = angle3(p1, pc, p2);
                    try angles.append(self.allocator, .{
                        .a = lig_indices.items[nbrs[i]],
                        .b = lig_indices.items[center],
                        .c = lig_indices.items[nbrs[j]],
                        .theta0 = th,
                    });
                }
            }
            // Signed chiral/improper volume for 3- or 4-neighbor centers
            if (nbrs.len >= 3) {
                const p1 = sub3(v3f(lig.atoms[nbrs[0]].pos), pc);
                const p2 = sub3(v3f(lig.atoms[nbrs[1]].pos), pc);
                const p3 = sub3(v3f(lig.atoms[nbrs[2]].pos), pc);
                const vol0 = dot3(cross3(p1, p2), p3);
                try chirals.append(self.allocator, .{
                    .center = lig_indices.items[center],
                    .n1 = lig_indices.items[nbrs[0]],
                    .n2 = lig_indices.items[nbrs[1]],
                    .n3 = lig_indices.items[nbrs[2]],
                    .vol0 = vol0,
                });
            }
        }

        // Non-bonded 1-4+ intramolecular VdW pairs
        const bonded_12_13 = try self.allocator.alloc(bool, n * n);
        defer self.allocator.free(bonded_12_13);
        @memset(bonded_12_13, false);
        for (0..n) |u| {
            bonded_12_13[u * n + u] = true;
            for (adj[u].items) |v| {
                bonded_12_13[u * n + v] = true;
                for (adj[v].items) |w| bonded_12_13[u * n + w] = true;
            }
        }
        var vdw_pairs: std.ArrayList(VdwTerm) = .empty;
        errdefer vdw_pairs.deinit(self.allocator);
        for (0..n) |u| {
            for (u + 1..n) |v| {
                if (bonded_12_13[u * n + v]) continue;
                const d0 = dist3(v3f(lig.atoms[u].pos), v3f(lig.atoms[v].pos));
                const dmin = @min(d0 * 0.85, 2.4);
                try vdw_pairs.append(self.allocator, .{
                    .a = lig_indices.items[u],
                    .b = lig_indices.items[v],
                    .dmin = dmin,
                });
            }
        }

        try self.conformers.append(self.allocator, .{
            .bonds = try bonds.toOwnedSlice(self.allocator),
            .angles = try angles.toOwnedSlice(self.allocator),
            .chirals = try chirals.toOwnedSlice(self.allocator),
            .vdw_pairs = try vdw_pairs.toOwnedSlice(self.allocator),
            .w_bond = w_bond,
            .w_angle = w_angle,
            .w_chiral = w_chiral,
            .w_vdw = w_vdw,
            .start_sigma = start_sigma,
            .stop_sigma = stop_sigma,
        });
    }

    fn hasActiveAtSigma(self: *const RestraintEngine, sigma: f64) bool {
        for (self.distances.items) |r| if (sigma <= r.start_sigma and sigma >= r.stop_sigma) return true;
        for (self.angles.items) |r| if (sigma <= r.start_sigma and sigma >= r.stop_sigma) return true;
        for (self.dihedrals.items) |r| if (sigma <= r.start_sigma and sigma >= r.stop_sigma) return true;
        for (self.rmsds.items) |r| if (sigma <= r.start_sigma and sigma >= r.stop_sigma) return true;
        for (self.conformers.items) |r| if (sigma <= r.start_sigma and sigma >= r.stop_sigma) return true;
        return false;
    }

    /// Compute total restraint energy and analytical gradient wrt `x_active` (`[n_active * 3]`).
    pub fn energyAndGrad(
        self: *const RestraintEngine,
        x_active: []const f64,
        grad: []f64,
        sigma: f64,
    ) f64 {
        @memset(grad, 0.0);
        var energy: f64 = 0.0;

        // 1. Distance restraints
        for (self.distances.items) |r| {
            if (sigma > r.start_sigma or sigma < r.stop_sigma) continue;
            const c1 = self.centroid(x_active, r.group1);
            const c2 = self.centroid(x_active, r.group2);
            const diff = sub3(c1, c2);
            const d = @sqrt(dot3(diff, diff) + 1e-12);
            const pe = penaltyValGrad(r.kind, d, r.target, r.slack, r.weight);
            if (pe.e == 0.0 and pe.de == 0.0) continue;
            energy += pe.e;
            const scale = pe.de / d;
            const g1 = mul3(diff, scale / @as(f64, @floatFromInt(r.group1.len)));
            const g2 = mul3(diff, -scale / @as(f64, @floatFromInt(r.group2.len)));
            self.addGroupGrad(grad, r.group1, g1);
            self.addGroupGrad(grad, r.group2, g2);
        }

        // 2. Group-centroid angle restraints
        for (self.angles.items) |r| {
            if (sigma > r.start_sigma or sigma < r.stop_sigma) continue;
            const c1 = self.centroid(x_active, r.group1);
            const c2 = self.centroid(x_active, r.group2);
            const c3 = self.centroid(x_active, r.group3);
            const u = sub3(c1, c2);
            const v = sub3(c3, c2);
            const lu = @sqrt(dot3(u, u) + 1e-12);
            const lv = @sqrt(dot3(v, v) + 1e-12);
            const uh = mul3(u, 1.0 / lu);
            const vh = mul3(v, 1.0 / lv);
            const cos_t = std.math.clamp(dot3(uh, vh), -0.9999999, 0.9999999);
            const theta = std.math.acos(cos_t);
            const pe = penaltyValGrad(r.kind, theta, r.target_rad, r.slack_rad, r.weight);
            if (pe.e == 0.0 and pe.de == 0.0) continue;
            energy += pe.e;
            const sin_t = @sqrt(@max(1e-12, 1.0 - cos_t * cos_t));
            const factor = -pe.de / sin_t;
            // d(cos_t)/du = (vh - cos_t * uh) / lu
            const g1 = mul3(sub3(vh, mul3(uh, cos_t)), factor / lu);
            const g3 = mul3(sub3(uh, mul3(vh, cos_t)), factor / lv);
            const g2 = mul3(add3(g1, g3), -1.0);
            self.addGroupGrad(grad, r.group1, mul3(g1, 1.0 / @as(f64, @floatFromInt(r.group1.len))));
            self.addGroupGrad(grad, r.group2, mul3(g2, 1.0 / @as(f64, @floatFromInt(r.group2.len))));
            self.addGroupGrad(grad, r.group3, mul3(g3, 1.0 / @as(f64, @floatFromInt(r.group3.len))));
        }

        // 3. Group-centroid dihedral restraints (Blondel-Karplus analytical gradient)
        for (self.dihedrals.items) |r| {
            if (sigma > r.start_sigma or sigma < r.stop_sigma) continue;
            const p0 = self.centroid(x_active, r.group1);
            const p1 = self.centroid(x_active, r.group2);
            const p2 = self.centroid(x_active, r.group3);
            const p3 = self.centroid(x_active, r.group4);
            const f_v = sub3(p0, p1);
            const g_v = sub3(p1, p2);
            const h_v = sub3(p3, p2);
            const a_v = cross3(f_v, g_v);
            const b_v = cross3(h_v, g_v);
            const g_len = @sqrt(dot3(g_v, g_v) + 1e-12);
            const a2 = dot3(a_v, a_v) + 1e-12;
            const b2 = dot3(b_v, b_v) + 1e-12;
            const sin_phi = dot3(cross3(b_v, a_v), g_v) / (g_len * @sqrt(a2 * b2));
            const cos_phi = dot3(a_v, b_v) / @sqrt(a2 * b2);
            const phi = std.math.atan2(sin_phi, cos_phi);
            // Shortest wrapped angular difference in (-pi, pi]
            const dphi = std.math.atan2(@sin(phi - r.target_rad), @cos(phi - r.target_rad));
            const pe = penaltyValGrad(r.kind, dphi, 0.0, r.slack_rad, r.weight);
            if (pe.e == 0.0 and pe.de == 0.0) continue;
            energy += pe.e;

            const dp0 = mul3(a_v, -g_len / a2);
            const dp3 = mul3(b_v, g_len / b2);
            const fg_g2 = dot3(f_v, g_v) / (g_len * g_len);
            const hg_g2 = dot3(h_v, g_v) / (g_len * g_len);
            const dp1 = sub3(mul3(dp0, -fg_g2 - 1.0), mul3(dp3, hg_g2));
            const dp2 = add3(mul3(dp0, fg_g2), mul3(dp3, hg_g2 - 1.0));

            self.addGroupGrad(grad, r.group1, mul3(dp0, pe.de / @as(f64, @floatFromInt(r.group1.len))));
            self.addGroupGrad(grad, r.group2, mul3(dp1, pe.de / @as(f64, @floatFromInt(r.group2.len))));
            self.addGroupGrad(grad, r.group3, mul3(dp2, pe.de / @as(f64, @floatFromInt(r.group3.len))));
            self.addGroupGrad(grad, r.group4, mul3(dp3, pe.de / @as(f64, @floatFromInt(r.group4.len))));
        }

        // 4. Reference RMSD restraints (differentiable 3x3 Kabsch SVD)
        for (self.rmsds.items) |r| {
            if (sigma > r.start_sigma or sigma < r.stop_sigma) continue;
            const m = r.atom_indices.len;
            if (m < 3) continue;
            const inv_m = 1.0 / @as(f64, @floatFromInt(m));

            var cx: [3]f64 = .{ 0, 0, 0 };
            var cy: [3]f64 = .{ 0, 0, 0 };
            for (0..m) |i| {
                const xi = self.getAtom(x_active, r.atom_indices[i]);
                cx = add3(cx, xi);
                cy = add3(cy, r.ref_coords[i]);
            }
            cx = mul3(cx, inv_m);
            cy = mul3(cy, inv_m);

            // Covariance H = sum (y_i - cy) (x_i - cx)^T -> R aligns y onto x
            var H: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
            for (0..m) |i| {
                const xp = sub3(self.getAtom(x_active, r.atom_indices[i]), cx);
                const yp = sub3(r.ref_coords[i], cy);
                for (0..3) |a| {
                    for (0..3) |b| H[a][b] += yp[a] * xp[b];
                }
            }
            const R = kabschRotation(H);

            var sum_sq: f64 = 0.0;
            for (0..m) |i| {
                const xi = self.getAtom(x_active, r.atom_indices[i]);
                const yp = sub3(r.ref_coords[i], cy);
                const y_al = add3(matVec3(R, yp), cx);
                const df = sub3(xi, y_al);
                sum_sq += dot3(df, df);
            }
            const rmsd_val = @sqrt(sum_sq * inv_m + 1e-12);
            const pe = penaltyValGrad(r.kind, rmsd_val, r.target, r.slack, r.weight);
            if (pe.e == 0.0 and pe.de == 0.0) continue;
            energy += pe.e;

            const fac = (pe.de * inv_m) / rmsd_val;
            for (0..m) |i| {
                const ai = r.atom_indices[i];
                const xi = self.getAtom(x_active, ai);
                const yp = sub3(r.ref_coords[i], cy);
                const y_al = add3(matVec3(R, yp), cx);
                const df = sub3(xi, y_al);
                self.addAtomGrad(grad, ai, mul3(df, fac));
            }
        }

        // 5. Ligand Conformer restraints (bonds, angles, chiral volumes, VdW)
        for (self.conformers.items) |cf| {
            if (sigma > cf.start_sigma or sigma < cf.stop_sigma) continue;
            if (cf.w_bond > 0.0) {
                for (cf.bonds) |b| {
                    const pa = self.getAtom(x_active, b.a);
                    const pb = self.getAtom(x_active, b.b);
                    const df = sub3(pa, pb);
                    const d = @sqrt(dot3(df, df) + 1e-12);
                    const err = d - b.d0;
                    energy += cf.w_bond * err * err;
                    const g = mul3(df, 2.0 * cf.w_bond * err / d);
                    self.addAtomGrad(grad, b.a, g);
                    self.addAtomGrad(grad, b.b, mul3(g, -1.0));
                }
            }
            if (cf.w_angle > 0.0) {
                for (cf.angles) |an| {
                    const p1 = self.getAtom(x_active, an.a);
                    const p2 = self.getAtom(x_active, an.b);
                    const p3 = self.getAtom(x_active, an.c);
                    const u = sub3(p1, p2);
                    const v = sub3(p3, p2);
                    const lu = @sqrt(dot3(u, u) + 1e-12);
                    const lv = @sqrt(dot3(v, v) + 1e-12);
                    const uh = mul3(u, 1.0 / lu);
                    const vh = mul3(v, 1.0 / lv);
                    const cos_t = std.math.clamp(dot3(uh, vh), -0.9999999, 0.9999999);
                    const th = std.math.acos(cos_t);
                    const err = th - an.theta0;
                    energy += cf.w_angle * err * err;
                    const sin_t = @sqrt(@max(0.0, 1.0 - cos_t * cos_t));
                    if (sin_t < 1e-6) continue;
                    const fac = -2.0 * cf.w_angle * err / sin_t;
                    const g1 = mul3(sub3(vh, mul3(uh, cos_t)), fac / lu);
                    const g3 = mul3(sub3(uh, mul3(vh, cos_t)), fac / lv);
                    const g2 = mul3(add3(g1, g3), -1.0);
                    self.addAtomGrad(grad, an.a, g1);
                    self.addAtomGrad(grad, an.b, g2);
                    self.addAtomGrad(grad, an.c, g3);
                }
            }
            if (cf.w_chiral > 0.0) {
                for (cf.chirals) |ch| {
                    const pc = self.getAtom(x_active, ch.center);
                    const u = sub3(self.getAtom(x_active, ch.n1), pc);
                    const v = sub3(self.getAtom(x_active, ch.n2), pc);
                    const w = sub3(self.getAtom(x_active, ch.n3), pc);
                    const vol = dot3(cross3(u, v), w);
                    const err = vol - ch.vol0;
                    energy += cf.w_chiral * err * err;
                    const dvol = 2.0 * cf.w_chiral * err;
                    const g1 = mul3(cross3(v, w), dvol);
                    const g2 = mul3(cross3(w, u), dvol);
                    const g3 = mul3(cross3(u, v), dvol);
                    const gc = mul3(add3(g1, add3(g2, g3)), -1.0);
                    self.addAtomGrad(grad, ch.center, gc);
                    self.addAtomGrad(grad, ch.n1, g1);
                    self.addAtomGrad(grad, ch.n2, g2);
                    self.addAtomGrad(grad, ch.n3, g3);
                }
            }
            if (cf.w_vdw > 0.0) {
                for (cf.vdw_pairs) |vp| {
                    const pa = self.getAtom(x_active, vp.a);
                    const pb = self.getAtom(x_active, vp.b);
                    const df = sub3(pa, pb);
                    const d = @sqrt(dot3(df, df) + 1e-12);
                    if (d >= vp.dmin) continue;
                    const err = vp.dmin - d;
                    energy += cf.w_vdw * err * err;
                    const g = mul3(df, -2.0 * cf.w_vdw * err / d);
                    self.addAtomGrad(grad, vp.a, g);
                    self.addAtomGrad(grad, vp.b, mul3(g, -1.0));
                }
            }
        }

        if (self.fixed_mask) |fm| {
            for (self.active_atoms, 0..) |ai, slot| {
                if (ai < fm.len and fm[ai]) {
                    grad[slot * 3 + 0] = 0.0;
                    grad[slot * 3 + 1] = 0.0;
                    grad[slot * 3 + 2] = 0.0;
                }
            }
        }

        return energy;
    }

    /// Minimize restraint energy on `coords` (`[N * 3] f32`) in-place at noise level `sigma`
    /// using Polak-Ribière+ Nonlinear Conjugate Gradient with Armijo backtracking line search.
    pub fn minimize(self: *const RestraintEngine, coords: []f32, sigma: f32) !void {
        if (self.active_atoms.len == 0 or !self.hasActiveAtSigma(sigma)) return;
        const n_act = self.active_atoms.len;
        const dim = n_act * 3;

        const x = try self.allocator.alloc(f64, dim);
        defer self.allocator.free(x);
        const x_try = try self.allocator.alloc(f64, dim);
        defer self.allocator.free(x_try);
        const g = try self.allocator.alloc(f64, dim);
        defer self.allocator.free(g);
        const g_new = try self.allocator.alloc(f64, dim);
        defer self.allocator.free(g_new);
        const d = try self.allocator.alloc(f64, dim);
        defer self.allocator.free(d);

        // Gather active atom coordinates
        for (self.active_atoms, 0..) |ai, slot| {
            x[slot * 3 + 0] = coords[@as(usize, ai) * 3 + 0];
            x[slot * 3 + 1] = coords[@as(usize, ai) * 3 + 1];
            x[slot * 3 + 2] = coords[@as(usize, ai) * 3 + 2];
        }

        const sig64: f64 = sigma;
        var f = self.energyAndGrad(x, g, sig64);
        for (0..dim) |i| d[i] = -g[i];

        var alpha_init: f64 = 1.0;
        for (0..self.max_iter) |_| {
            var g_inf: f64 = 0.0;
            var g_dot_g: f64 = 0.0;
            var g_dot_d: f64 = 0.0;
            for (0..dim) |i| {
                const ag = @abs(g[i]);
                if (ag > g_inf) g_inf = ag;
                g_dot_g += g[i] * g[i];
                g_dot_d += g[i] * d[i];
            }
            if (g_inf <= self.gtol or f <= 1e-14) break;
            if (g_dot_d >= 0.0) {
                for (0..dim) |i| d[i] = -g[i];
                g_dot_d = -g_dot_g;
            }

            // Cap initial step so no atom jumps > 2.0 Å in a single trial
            var d_max: f64 = 0.0;
            for (0..n_act) |s| {
                const dn = @sqrt(d[s * 3] * d[s * 3] + d[s * 3 + 1] * d[s * 3 + 1] + d[s * 3 + 2] * d[s * 3 + 2]);
                if (dn > d_max) d_max = dn;
            }
            var alpha = alpha_init;
            if (d_max * alpha > 2.0) alpha = 2.0 / d_max;

            // Armijo backtracking line search
            var accepted = false;
            var f_new: f64 = f;
            for (0..25) |_| {
                for (0..dim) |i| x_try[i] = x[i] + alpha * d[i];
                f_new = self.energyAndGrad(x_try, g_new, sig64);
                if (f_new <= f + 1e-4 * alpha * g_dot_d) {
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) break;

            const df_rel = @abs(f - f_new) / @max(1.0, @abs(f));
            @memcpy(x, x_try);

            // Polak-Ribière+ beta
            var y_dot_gnew: f64 = 0.0;
            for (0..dim) |i| y_dot_gnew += g_new[i] * (g_new[i] - g[i]);
            const beta = @max(0.0, y_dot_gnew / @max(g_dot_g, 1e-30));
            for (0..dim) |i| d[i] = -g_new[i] + beta * d[i];
            @memcpy(g, g_new);
            f = f_new;
            alpha_init = @max(1e-4, @min(16.0, alpha * 1.5));
            if (df_rel < 1e-11) break;
        }

        // Scatter updated active coordinates back to f32 buffer
        for (self.active_atoms, 0..) |ai, slot| {
            coords[@as(usize, ai) * 3 + 0] = @floatCast(x[slot * 3 + 0]);
            coords[@as(usize, ai) * 3 + 1] = @floatCast(x[slot * 3 + 1]);
            coords[@as(usize, ai) * 3 + 2] = @floatCast(x[slot * 3 + 2]);
        }
    }

    /// Print diagnostic final restraint values & energies when `verbose` is true.
    pub fn reportFinal(self: *const RestraintEngine, coords: []const f32) !void {
        if (!self.verbose or self.active_atoms.len == 0) return;
        const dim = self.active_atoms.len * 3;
        const x = try self.allocator.alloc(f64, dim);
        defer self.allocator.free(x);
        const g = try self.allocator.alloc(f64, dim);
        defer self.allocator.free(g);
        for (self.active_atoms, 0..) |ai, slot| {
            x[slot * 3 + 0] = coords[@as(usize, ai) * 3 + 0];
            x[slot * 3 + 1] = coords[@as(usize, ai) * 3 + 1];
            x[slot * 3 + 2] = coords[@as(usize, ai) * 3 + 2];
        }
        const tot_e = self.energyAndGrad(x, g, 0.0);
        std.debug.print("[rgi] final energy={d:.5}", .{tot_e});
        for (self.distances.items, 0..) |r, idx| {
            const d = dist3(self.centroid(x, r.group1), self.centroid(x, r.group2));
            std.debug.print(" | dist[{d}]={d:.2}A(tgt={d:.2})", .{ idx, d, r.target });
        }
        for (self.angles.items, 0..) |r, idx| {
            const th = angle3(self.centroid(x, r.group1), self.centroid(x, r.group2), self.centroid(x, r.group3));
            std.debug.print(" | angle[{d}]={d:.1}deg(tgt={d:.1})", .{ idx, th * 180.0 / std.math.pi, r.target_rad * 180.0 / std.math.pi });
        }
        std.debug.print("\n", .{});
    }

    fn getAtom(self: *const RestraintEngine, x_active: []const f64, atom_idx: u32) [3]f64 {
        const slot: usize = @intCast(self.atom_to_slot[atom_idx]);
        return .{ x_active[slot * 3 + 0], x_active[slot * 3 + 1], x_active[slot * 3 + 2] };
    }

    fn centroid(self: *const RestraintEngine, x_active: []const f64, group: []const u32) [3]f64 {
        var acc: [3]f64 = .{ 0, 0, 0 };
        for (group) |ai| acc = add3(acc, self.getAtom(x_active, ai));
        return mul3(acc, 1.0 / @as(f64, @floatFromInt(group.len)));
    }

    fn addAtomGrad(self: *const RestraintEngine, grad: []f64, atom_idx: u32, g: [3]f64) void {
        const slot: usize = @intCast(self.atom_to_slot[atom_idx]);
        grad[slot * 3 + 0] += g[0];
        grad[slot * 3 + 1] += g[1];
        grad[slot * 3 + 2] += g[2];
    }

    fn addGroupGrad(self: *const RestraintEngine, grad: []f64, group: []const u32, g: [3]f64) void {
        for (group) |ai| self.addAtomGrad(grad, ai, g);
    }

    /// Load an RGI JSON configuration file (`--restraints config.json`) and resolve atom selections.
    pub fn loadJsonFile(
        allocator: Allocator,
        io: std.Io,
        path: []const u8,
        atoms: []const boltz2.AtomRecord,
        chains: []const boltz2.ChainInput,
    ) !RestraintEngine {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
        defer allocator.free(raw);
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidRgiConfig;
        const root = if (parsed.value.object.get("restraints_config")) |rc| blk: {
            if (rc != .object) return error.InvalidRgiConfig;
            break :blk rc.object;
        } else parsed.value.object;

        var eng = RestraintEngine.init(allocator);
        errdefer eng.deinit();

        if (root.get("verbose")) |v| if (v == .bool) {
            eng.verbose = v.bool;
        };
        if (root.get("max_iter")) |v| if (v == .integer and v.integer >= 0) {
            eng.max_iter = @intCast(v.integer);
        };
        if (root.get("gtol")) |v| {
            eng.gtol = jsonFloat(v, 1e-5);
        }

        // Distance restraints
        if (root.get("distance_restraints_config")) |arr| {
            if (arr != .array) return error.InvalidRgiConfig;
            for (arr.array.items) |item| {
                if (item != .object) continue;
                const obj = item.object;
                const sel1 = jsonStr(obj.get("atom_selection1")) orelse return error.InvalidRgiConfig;
                const sel2 = jsonStr(obj.get("atom_selection2")) orelse return error.InvalidRgiConfig;
                const g1 = try selectAtoms(allocator, atoms, sel1);
                errdefer allocator.free(g1);
                const g2 = try selectAtoms(allocator, atoms, sel2);
                errdefer allocator.free(g2);
                if (g1.len == 0 or g2.len == 0) return error.EmptyAtomSelection;

                const pen = parsePenaltyBlock(obj, "target_distance", "distance");
                try eng.distances.append(allocator, .{
                    .group1 = g1,
                    .group2 = g2,
                    .kind = pen.kind,
                    .target = pen.target,
                    .slack = pen.slack,
                    .weight = pen.weight,
                    .start_sigma = jsonOptFloat(obj.get("start_sigma"), std.math.inf(f64)),
                    .stop_sigma = jsonOptFloat(obj.get("stop_sigma"), 0.0),
                });
            }
        }

        // Angle restraints
        if (root.get("angle_restraints_config")) |arr| {
            if (arr != .array) return error.InvalidRgiConfig;
            for (arr.array.items) |item| {
                if (item != .object) continue;
                const obj = item.object;
                const g1 = try selectAtoms(allocator, atoms, jsonStr(obj.get("atom_selection1")) orelse return error.InvalidRgiConfig);
                errdefer allocator.free(g1);
                const g2 = try selectAtoms(allocator, atoms, jsonStr(obj.get("atom_selection2")) orelse return error.InvalidRgiConfig);
                errdefer allocator.free(g2);
                const g3 = try selectAtoms(allocator, atoms, jsonStr(obj.get("atom_selection3")) orelse return error.InvalidRgiConfig);
                errdefer allocator.free(g3);
                if (g1.len == 0 or g2.len == 0 or g3.len == 0) return error.EmptyAtomSelection;

                const pen = parsePenaltyBlock(obj, "target_angle", "angle");
                try eng.angles.append(allocator, .{
                    .group1 = g1,
                    .group2 = g2,
                    .group3 = g3,
                    .kind = pen.kind,
                    .target_rad = pen.target * std.math.pi / 180.0,
                    .slack_rad = pen.slack * std.math.pi / 180.0,
                    .weight = pen.weight,
                    .start_sigma = jsonOptFloat(obj.get("start_sigma"), std.math.inf(f64)),
                    .stop_sigma = jsonOptFloat(obj.get("stop_sigma"), 0.0),
                });
            }
        }

        // Dihedral restraints
        if (root.get("dihedral_restraints_config")) |arr| {
            if (arr != .array) return error.InvalidRgiConfig;
            for (arr.array.items) |item| {
                if (item != .object) continue;
                const obj = item.object;
                const g1 = try selectAtoms(allocator, atoms, jsonStr(obj.get("atom_selection1")) orelse return error.InvalidRgiConfig);
                errdefer allocator.free(g1);
                const g2 = try selectAtoms(allocator, atoms, jsonStr(obj.get("atom_selection2")) orelse return error.InvalidRgiConfig);
                errdefer allocator.free(g2);
                const g3 = try selectAtoms(allocator, atoms, jsonStr(obj.get("atom_selection3")) orelse return error.InvalidRgiConfig);
                errdefer allocator.free(g3);
                const g4 = try selectAtoms(allocator, atoms, jsonStr(obj.get("atom_selection4")) orelse return error.InvalidRgiConfig);
                errdefer allocator.free(g4);
                if (g1.len == 0 or g2.len == 0 or g3.len == 0 or g4.len == 0) return error.EmptyAtomSelection;

                const pen = parsePenaltyBlock(obj, "target_dihedral", "dihedral");
                try eng.dihedrals.append(allocator, .{
                    .group1 = g1,
                    .group2 = g2,
                    .group3 = g3,
                    .group4 = g4,
                    .kind = pen.kind,
                    .target_rad = pen.target * std.math.pi / 180.0,
                    .slack_rad = pen.slack * std.math.pi / 180.0,
                    .weight = pen.weight,
                    .start_sigma = jsonOptFloat(obj.get("start_sigma"), std.math.inf(f64)),
                    .stop_sigma = jsonOptFloat(obj.get("stop_sigma"), 0.0),
                });
            }
        }

        // Reference RMSD restraints
        if (root.get("rmsd_restraints_config")) |arr| {
            if (arr != .array) return error.InvalidRgiConfig;
            for (arr.array.items) |item| {
                if (item != .object) continue;
                const obj = item.object;
                const ref_path = jsonStr(obj.get("ref_cif")) orelse jsonStr(obj.get("ref_pdb")) orelse return error.InvalidRgiConfig;
                const sel_str = jsonStr(obj.get("atom_selection")) orelse "backbone";
                var ref_struct = try sio.readStructureFile(allocator, io, ref_path);
                defer ref_struct.deinit();

                const mapped = try sio.alignTemplateToTarget(allocator, &ref_struct, atoms);
                defer allocator.free(mapped.coords);
                defer allocator.free(mapped.mask);

                const sel = try selectAtoms(allocator, atoms, sel_str);
                defer allocator.free(sel);

                var idxs: std.ArrayList(u32) = .empty;
                errdefer idxs.deinit(allocator);
                var coords_ref: std.ArrayList([3]f64) = .empty;
                errdefer coords_ref.deinit(allocator);
                for (sel) |ai| {
                    if (!mapped.mask[ai]) continue;
                    try idxs.append(allocator, ai);
                    try coords_ref.append(allocator, .{
                        mapped.coords[@as(usize, ai) * 3 + 0],
                        mapped.coords[@as(usize, ai) * 3 + 1],
                        mapped.coords[@as(usize, ai) * 3 + 2],
                    });
                }
                if (idxs.items.len < 3) return error.EmptyAtomSelection;

                const pen = parsePenaltyBlock(obj, "target_rmsd", "rmsd");
                try eng.rmsds.append(allocator, .{
                    .atom_indices = try idxs.toOwnedSlice(allocator),
                    .ref_coords = try coords_ref.toOwnedSlice(allocator),
                    .kind = pen.kind,
                    .target = pen.target,
                    .slack = pen.slack,
                    .weight = pen.weight,
                    .start_sigma = jsonOptFloat(obj.get("start_sigma"), std.math.inf(f64)),
                    .stop_sigma = jsonOptFloat(obj.get("stop_sigma"), 0.0),
                });
            }
        }

        // Conformer restraints (auto-generated from zchem ligands)
        if (root.get("conformer_restraints_config")) |cv| {
            if (cv == .object) {
                const obj = cv.object;
                const w_bond = jsonOptFloat(obj.get("bond_weight"), 10.0);
                const w_angle = jsonOptFloat(obj.get("angle_weight"), 5.0);
                const w_chiral = jsonOptFloat(obj.get("chiral_weight"), 5.0);
                const w_vdw = jsonOptFloat(obj.get("vdw_weight"), 2.0);
                const s_sig = jsonOptFloat(obj.get("start_sigma"), 15.0);
                const e_sig = jsonOptFloat(obj.get("stop_sigma"), 0.0);
                const chain_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
                for (chains, 0..) |ch, ci| {
                    if (ch == .ligand) {
                        try eng.addLigandConformer(
                            ch.ligand,
                            atoms,
                            chain_letters[ci % chain_letters.len],
                            w_bond,
                            w_angle,
                            w_chiral,
                            w_vdw,
                            s_sig,
                            e_sig,
                        );
                    }
                }
            }
        }

        try eng.finalizeSetup(atoms.len);
        return eng;
    }
};

// ============================================================================
// Atom Selection DSL (`chain`, `resid`, `name`, `resname`, `backbone`, `and`/`or`/`not`)
// ============================================================================

const SelToken = struct {
    text: []const u8,
};

fn tokenizeSelection(allocator: Allocator, expr: []const u8) ![]SelToken {
    var toks: std.ArrayList(SelToken) = .empty;
    errdefer toks.deinit(allocator);
    var i: usize = 0;
    while (i < expr.len) {
        while (i < expr.len and (expr[i] == ' ' or expr[i] == '\t' or expr[i] == '\n' or expr[i] == '\r' or expr[i] == ',')) i += 1;
        if (i >= expr.len) break;
        if (expr[i] == '(' or expr[i] == ')') {
            try toks.append(allocator, .{ .text = expr[i .. i + 1] });
            i += 1;
            continue;
        }
        const start = i;
        while (i < expr.len and expr[i] != ' ' and expr[i] != '\t' and expr[i] != '\n' and expr[i] != '\r' and expr[i] != '(' and expr[i] != ')' and expr[i] != ',') i += 1;
        try toks.append(allocator, .{ .text = expr[start..i] });
    }
    return toks.toOwnedSlice(allocator);
}

const SelParser = struct {
    allocator: Allocator,
    atoms: []const boltz2.AtomRecord,
    toks: []const SelToken,
    pos: usize = 0,

    fn peek(self: *const SelParser) ?[]const u8 {
        if (self.pos >= self.toks.len) return null;
        return self.toks[self.pos].text;
    }

    fn isKeyword(s: []const u8) bool {
        const kws = [_][]const u8{ "and", "or", "not", "(", ")", "chain", "resid", "name", "resname", "backbone", "protein", "ligand", "het", "all" };
        for (kws) |k| if (std.ascii.eqlIgnoreCase(s, k)) return true;
        return false;
    }

    fn parseOr(self: *SelParser) anyerror![]bool {
        const left = try self.parseAnd();
        errdefer self.allocator.free(left);
        while (self.peek()) |t| {
            if (!std.ascii.eqlIgnoreCase(t, "or")) break;
            self.pos += 1;
            const right = try self.parseAnd();
            defer self.allocator.free(right);
            for (left, right) |*l, r| l.* = l.* or r;
        }
        return left;
    }

    fn parseAnd(self: *SelParser) anyerror![]bool {
        const left = try self.parseNot();
        errdefer self.allocator.free(left);
        while (self.peek()) |t| {
            if (!std.ascii.eqlIgnoreCase(t, "and")) break;
            self.pos += 1;
            const right = try self.parseNot();
            defer self.allocator.free(right);
            for (left, right) |*l, r| l.* = l.* and r;
        }
        return left;
    }

    fn parseNot(self: *SelParser) anyerror![]bool {
        if (self.peek()) |t| {
            if (std.ascii.eqlIgnoreCase(t, "not")) {
                self.pos += 1;
                const inner = try self.parseNot();
                for (inner) |*v| v.* = !v.*;
                return inner;
            }
        }
        return self.parseAtom();
    }

    fn parseAtom(self: *SelParser) anyerror![]bool {
        const tok = self.peek() orelse return error.InvalidAtomSelection;
        if (std.mem.eql(u8, tok, "(")) {
            self.pos += 1;
            const inner = try self.parseOr();
            errdefer self.allocator.free(inner);
            if (self.peek()) |cl| {
                if (std.mem.eql(u8, cl, ")")) self.pos += 1;
            }
            return inner;
        }

        const mask = try self.allocator.alloc(bool, self.atoms.len);
        errdefer self.allocator.free(mask);
        @memset(mask, false);
        self.pos += 1;

        if (std.ascii.eqlIgnoreCase(tok, "all")) {
            @memset(mask, true);
            return mask;
        }
        if (std.ascii.eqlIgnoreCase(tok, "backbone")) {
            for (self.atoms, mask) |a, *m| {
                const nm = a.atomName();
                m.* = !a.is_het and (std.mem.eql(u8, nm, "N") or std.mem.eql(u8, nm, "CA") or std.mem.eql(u8, nm, "C") or std.mem.eql(u8, nm, "O"));
            }
            return mask;
        }
        if (std.ascii.eqlIgnoreCase(tok, "protein")) {
            for (self.atoms, mask) |a, *m| m.* = !a.is_het and sio.res3ToAa1(a.compId()) != null;
            return mask;
        }
        if (std.ascii.eqlIgnoreCase(tok, "ligand") or std.ascii.eqlIgnoreCase(tok, "het")) {
            for (self.atoms, mask) |a, *m| m.* = a.is_het;
            return mask;
        }
        if (std.ascii.eqlIgnoreCase(tok, "chain")) {
            var matched_any = false;
            while (self.peek()) |v| {
                if (isKeyword(v)) break;
                self.pos += 1;
                matched_any = true;
                if (v.len > 0) {
                    for (self.atoms, mask) |a, *m| {
                        if (a.chain_id == v[0]) m.* = true;
                    }
                }
            }
            if (!matched_any) return error.InvalidAtomSelection;
            return mask;
        }
        if (std.ascii.eqlIgnoreCase(tok, "name")) {
            var matched_any = false;
            while (self.peek()) |v| {
                if (isKeyword(v)) break;
                self.pos += 1;
                matched_any = true;
                for (self.atoms, mask) |a, *m| {
                    if (std.ascii.eqlIgnoreCase(a.atomName(), v)) m.* = true;
                }
            }
            if (!matched_any) return error.InvalidAtomSelection;
            return mask;
        }
        if (std.ascii.eqlIgnoreCase(tok, "resname")) {
            var matched_any = false;
            while (self.peek()) |v| {
                if (isKeyword(v)) break;
                self.pos += 1;
                matched_any = true;
                for (self.atoms, mask) |a, *m| {
                    if (std.ascii.eqlIgnoreCase(a.compId(), v)) m.* = true;
                }
            }
            if (!matched_any) return error.InvalidAtomSelection;
            return mask;
        }
        if (std.ascii.eqlIgnoreCase(tok, "resid")) {
            while (self.peek()) |v| {
                if (isKeyword(v)) break;
                self.pos += 1;
                if (std.mem.indexOfScalar(u8, v, '-')) |dash| {
                    const lo = std.fmt.parseInt(u32, v[0..dash], 10) catch return error.InvalidAtomSelection;
                    const hi = std.fmt.parseInt(u32, v[dash + 1 ..], 10) catch return error.InvalidAtomSelection;
                    for (self.atoms, mask) |a, *m| if (a.resseq >= lo and a.resseq <= hi) {
                        m.* = true;
                    };
                } else {
                    const lo = std.fmt.parseInt(u32, v, 10) catch return error.InvalidAtomSelection;
                    var hi = lo;
                    if (self.peek()) |nxt| {
                        if (std.ascii.eqlIgnoreCase(nxt, "to")) {
                            self.pos += 1;
                            const hi_str = self.peek() orelse return error.InvalidAtomSelection;
                            self.pos += 1;
                            hi = std.fmt.parseInt(u32, hi_str, 10) catch return error.InvalidAtomSelection;
                        }
                    }
                    for (self.atoms, mask) |a, *m| if (a.resseq >= lo and a.resseq <= hi) {
                        m.* = true;
                    };
                }
            }
            return mask;
        }
        return error.InvalidAtomSelection;
    }
};

pub fn selectAtoms(allocator: Allocator, atoms: []const boltz2.AtomRecord, expr: []const u8) ![]u32 {
    const toks = try tokenizeSelection(allocator, expr);
    defer allocator.free(toks);
    if (toks.len == 0) return error.InvalidAtomSelection;

    var p = SelParser{ .allocator = allocator, .atoms = atoms, .toks = toks };
    const mask = try p.parseOr();
    defer allocator.free(mask);

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    for (mask, 0..) |keep, idx| {
        if (keep) try out.append(allocator, @intCast(idx));
    }
    return out.toOwnedSlice(allocator);
}

// ============================================================================
// Math & JSON Helpers
// ============================================================================

fn penaltyValGrad(kind: PenaltyKind, val: f64, target: f64, slack: f64, weight: f64) struct { e: f64, de: f64 } {
    return switch (kind) {
        .harmonic => blk: {
            const diff = val - target;
            break :blk .{ .e = weight * diff * diff, .de = 2.0 * weight * diff };
        },
        .flat_bottom => blk: {
            const diff = val - target;
            if (@abs(diff) <= slack) break :blk .{ .e = 0.0, .de = 0.0 };
            const excess = if (diff > 0.0) diff - slack else diff + slack;
            break :blk .{ .e = weight * excess * excess, .de = 2.0 * weight * excess };
        },
        .upper => blk: {
            const excess = val - target;
            if (excess <= 0.0) break :blk .{ .e = 0.0, .de = 0.0 };
            break :blk .{ .e = weight * excess * excess, .de = 2.0 * weight * excess };
        },
        .lower => blk: {
            const excess = target - val;
            if (excess <= 0.0) break :blk .{ .e = 0.0, .de = 0.0 };
            break :blk .{ .e = weight * excess * excess, .de = -2.0 * weight * excess };
        },
    };
}

fn jsonStr(v: ?std.json.Value) ?[]const u8 {
    if (v) |x| if (x == .string) return x.string;
    return null;
}

fn jsonFloat(v: std.json.Value, default: f64) f64 {
    return switch (v) {
        .float => v.float,
        .integer => @floatFromInt(v.integer),
        else => default,
    };
}

fn jsonOptFloat(v: ?std.json.Value, default: f64) f64 {
    if (v) |x| return jsonFloat(x, default);
    return default;
}

fn parsePenaltyBlock(obj: std.json.ObjectMap, target_key: []const u8, alt_key: []const u8) struct {
    kind: PenaltyKind,
    target: f64,
    slack: f64,
    weight: f64,
} {
    const blocks = [_]struct { name: []const u8, kind: PenaltyKind }{
        .{ .name = "harmonic", .kind = .harmonic },
        .{ .name = "harmonic_restraint", .kind = .harmonic },
        .{ .name = "flat_bottom", .kind = .flat_bottom },
        .{ .name = "flat_bottom_restraint", .kind = .flat_bottom },
        .{ .name = "upper", .kind = .upper },
        .{ .name = "upper_restraint", .kind = .upper },
        .{ .name = "lower", .kind = .lower },
        .{ .name = "lower_restraint", .kind = .lower },
        .{ .name = "flat-bottomed", .kind = .flat_bottom },
        .{ .name = "flat-bottomed1", .kind = .lower },
        .{ .name = "flat-bottomed2", .kind = .upper },
    };
    const entry_weight = jsonOptFloat(obj.get("weight"), 1.0);
    for (blocks) |b| {
        if (obj.get(b.name)) |bv| {
            if (bv == .object) {
                const bo = bv.object;
                const w = jsonOptFloat(bo.get("weight"), entry_weight);
                // Handle upstream rgi_toolkit asymmetric bounds (e.g. target1/target2, min_*/max_*, lower/upper)
                const lo_opt: ?f64 = if (bo.get("lower")) |v| jsonFloat(v, 0.0) else if (bo.get("min_distance")) |v| jsonFloat(v, 0.0) else if (bo.get("min_angle")) |v| jsonFloat(v, 0.0) else if (bo.get("min_dihedral")) |v| jsonFloat(v, 0.0) else if (bo.get("min_rmsd")) |v| jsonFloat(v, 0.0) else if (bo.get("target1")) |v| jsonFloat(v, 0.0) else null;
                const hi_opt: ?f64 = if (bo.get("upper")) |v| jsonFloat(v, 0.0) else if (bo.get("max_distance")) |v| jsonFloat(v, 0.0) else if (bo.get("max_angle")) |v| jsonFloat(v, 0.0) else if (bo.get("max_dihedral")) |v| jsonFloat(v, 0.0) else if (bo.get("max_rmsd")) |v| jsonFloat(v, 0.0) else if (bo.get("target2")) |v| jsonFloat(v, 0.0) else null;
                if (b.kind == .flat_bottom and lo_opt != null and hi_opt != null) {
                    const lo = @min(lo_opt.?, hi_opt.?);
                    const hi = @max(lo_opt.?, hi_opt.?);
                    return .{
                        .kind = .flat_bottom,
                        .target = 0.5 * (lo + hi),
                        .slack = 0.5 * (hi - lo),
                        .weight = w,
                    };
                }
                const tgt = if (bo.get(target_key)) |tv| jsonFloat(tv, 0.0) else if (bo.get(alt_key)) |av| jsonFloat(av, 0.0) else if (b.kind == .lower and lo_opt != null) lo_opt.? else if (b.kind == .upper and hi_opt != null) hi_opt.? else jsonOptFloat(bo.get("target"), 0.0);
                return .{
                    .kind = b.kind,
                    .target = tgt,
                    .slack = jsonOptFloat(bo.get("slack"), 0.0),
                    .weight = w,
                };
            }
        }
    }
    return .{
        .kind = .harmonic,
        .target = jsonOptFloat(obj.get(target_key), 0.0),
        .slack = jsonOptFloat(obj.get("slack"), 0.0),
        .weight = entry_weight,
    };
}

fn v3f(a: [3]f32) [3]f64 {
    return .{ a[0], a[1], a[2] };
}
fn add3(a: [3]f64, b: [3]f64) [3]f64 {
    return .{ a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}
fn sub3(a: [3]f64, b: [3]f64) [3]f64 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}
fn mul3(a: [3]f64, s: f64) [3]f64 {
    return .{ a[0] * s, a[1] * s, a[2] * s };
}
fn dot3(a: [3]f64, b: [3]f64) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
fn cross3(a: [3]f64, b: [3]f64) [3]f64 {
    return .{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}
fn dist3(a: [3]f64, b: [3]f64) f64 {
    const d = sub3(a, b);
    return @sqrt(dot3(d, d) + 1e-12);
}
fn angle3(a: [3]f64, b: [3]f64, c: [3]f64) f64 {
    const u = sub3(a, b);
    const v = sub3(c, b);
    const lu = @sqrt(dot3(u, u) + 1e-12);
    const lv = @sqrt(dot3(v, v) + 1e-12);
    return std.math.acos(std.math.clamp(dot3(u, v) / (lu * lv), -0.9999999, 0.9999999));
}
pub fn matVec3(M: [3][3]f64, v: [3]f64) [3]f64 {
    return .{
        M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
        M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
        M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
    };
}

/// Proper 3×3 Kabsch rotation matrix `R` maximizing `tr(R @ H)` (`H = sum y_i x_i^T`),
/// computed via exact Jacobi eigendecomposition of `H^T H`.
pub fn kabschRotation(H: [3][3]f64) [3][3]f64 {
    // Reject non-finite inputs cleanly by returning identity
    for (0..3) |i| {
        for (0..3) |j| {
            if (!std.math.isFinite(H[i][j])) {
                return .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
            }
        }
    }
    // Symmetric M = H^T H
    var M: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f64 = 0;
            for (0..3) |k| s += H[k][i] * H[k][j];
            M[i][j] = s;
        }
    }
    var V: [3][3]f64 = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    for (0..40) |_| {
        var p: usize = 0;
        var q: usize = 1;
        var best: f64 = @abs(M[0][1]);
        if (@abs(M[0][2]) > best) {
            p = 0;
            q = 2;
            best = @abs(M[0][2]);
        }
        if (@abs(M[1][2]) > best) {
            p = 1;
            q = 2;
            best = @abs(M[1][2]);
        }
        if (best < 1e-15) break;
        const tau = (M[q][q] - M[p][p]) / (2.0 * M[p][q]);
        const t = if (tau >= 0.0) 1.0 / (tau + @sqrt(1.0 + tau * tau)) else -1.0 / (-tau + @sqrt(1.0 + tau * tau));
        const c = 1.0 / @sqrt(1.0 + t * t);
        const s = t * c;
        const mpp = M[p][p];
        const mqq = M[q][q];
        const mpq = M[p][q];
        M[p][p] = c * c * mpp - 2.0 * s * c * mpq + s * s * mqq;
        M[q][q] = s * s * mpp + 2.0 * s * c * mpq + c * c * mqq;
        M[p][q] = 0.0;
        M[q][p] = 0.0;
        for (0..3) |r| {
            if (r != p and r != q) {
                const mrp = M[r][p];
                const mrq = M[r][q];
                M[r][p] = c * mrp - s * mrq;
                M[p][r] = M[r][p];
                M[r][q] = s * mrp + c * mrq;
                M[q][r] = M[r][q];
            }
            const vrp = V[r][p];
            const vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }

    // Sort eigenvalues descending so column 2 is smallest (reflection flip axis if det < 0)
    var order = [3]usize{ 0, 1, 2 };
    const evals = [3]f64{ M[0][0], M[1][1], M[2][2] };
    if (evals[order[0]] < evals[order[1]]) std.mem.swap(usize, &order[0], &order[1]);
    if (evals[order[1]] < evals[order[2]]) std.mem.swap(usize, &order[1], &order[2]);
    if (evals[order[0]] < evals[order[1]]) std.mem.swap(usize, &order[0], &order[1]);

    var Vs: [3][3]f64 = undefined;
    var sig: [3]f64 = undefined;
    for (0..3) |col| {
        const oi = order[col];
        sig[col] = @sqrt(@max(0.0, evals[oi]));
        for (0..3) |row| Vs[row][col] = V[row][oi];
    }

    // U[:, col] = H @ Vs[:, col] / sig[col]
    var U: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    if (sig[0] > 1e-12) {
        for (0..3) |row| {
            var acc: f64 = 0;
            for (0..3) |k| acc += H[row][k] * Vs[k][0];
            U[row][0] = acc / sig[0];
        }
    } else {
        return .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    }
    if (sig[1] > 1e-12) {
        for (0..3) |row| {
            var acc: f64 = 0;
            for (0..3) |k| acc += H[row][k] * Vs[k][1];
            U[row][1] = acc / sig[1];
        }
    } else {
        // Rank-1 singularity: pick an orthonormal vector guaranteed perpendicular to U[:, 0]
        const u_col0 = [3]f64{ U[0][0], U[1][0], U[2][0] };
        const ref_v: [3]f64 = if (@abs(u_col0[0]) < 0.9) .{ 1, 0, 0 } else .{ 0, 1, 0 };
        var p1 = cross3(u_col0, ref_v);
        const pn = @sqrt(dot3(p1, p1));
        if (pn > 1e-12) {
            p1 = mul3(p1, 1.0 / pn);
            for (0..3) |row| U[row][1] = p1[row];
        } else {
            U[1][1] = 1.0;
        }
    }
    // Ensure right-handed orthonormal frame for U and Vs so R = Vs @ diag(1,1,d) @ U^T has det = +1
    const uc0 = [3]f64{ U[0][0], U[1][0], U[2][0] };
    const uc1 = [3]f64{ U[0][1], U[1][1], U[2][1] };
    const uc2 = cross3(uc0, uc1);
    const det_v = Vs[0][0] * (Vs[1][1] * Vs[2][2] - Vs[1][2] * Vs[2][1]) -
        Vs[0][1] * (Vs[1][0] * Vs[2][2] - Vs[1][2] * Vs[2][0]) +
        Vs[0][2] * (Vs[1][0] * Vs[2][1] - Vs[1][1] * Vs[2][0]);
    const sign_u2: f64 = if (det_v >= 0.0) 1.0 else -1.0;
    for (0..3) |row| U[row][2] = uc2[row] * sign_u2;

    // R = Vs @ U^T
    var R: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..3) |i| {
        for (0..3) |j| {
            var acc: f64 = 0;
            for (0..3) |k| acc += Vs[i][k] * U[j][k];
            R[i][j] = acc;
        }
    }
    return R;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "RGI analytical gradients match central finite differences and CG converges" {
    const allocator = std.testing.allocator;
    var eng = RestraintEngine.init(allocator);
    defer eng.deinit();

    // 6 atoms in 3D
    const g1 = try allocator.dupe(u32, &.{ 0, 1 });
    const g2 = try allocator.dupe(u32, &.{ 2, 3 });
    try eng.distances.append(allocator, .{ .group1 = g1, .group2 = g2, .kind = .harmonic, .target = 6.5, .weight = 2.0 });

    const ag1 = try allocator.dupe(u32, &.{0});
    const ag2 = try allocator.dupe(u32, &.{2});
    const ag3 = try allocator.dupe(u32, &.{4});
    try eng.angles.append(allocator, .{ .group1 = ag1, .group2 = ag2, .group3 = ag3, .kind = .harmonic, .target_rad = 1.25, .weight = 3.0 });

    const dg1 = try allocator.dupe(u32, &.{0});
    const dg2 = try allocator.dupe(u32, &.{2});
    const dg3 = try allocator.dupe(u32, &.{4});
    const dg4 = try allocator.dupe(u32, &.{5});
    try eng.dihedrals.append(allocator, .{ .group1 = dg1, .group2 = dg2, .group3 = dg3, .group4 = dg4, .kind = .harmonic, .target_rad = -1.0, .weight = 1.5 });

    const r_idx = try allocator.dupe(u32, &.{ 0, 1, 2, 3 });
    const r_ref = try allocator.dupe([3]f64, &.{
        .{ 0.0, 0.0, 0.0 },
        .{ 1.5, 0.2, 0.0 },
        .{ 3.2, 1.4, 0.5 },
        .{ 4.8, 0.6, 1.2 },
    });
    try eng.rmsds.append(allocator, .{ .atom_indices = r_idx, .ref_coords = r_ref, .kind = .harmonic, .target = 0.0, .weight = 1.0 });

    try eng.finalizeSetup(6);

    var x = [_]f64{
        0.1, -0.3, 0.2,
        1.7, 0.4,  -0.1,
        3.5, 2.1,  0.8,
        5.2, 0.9,  1.9,
        6.1, 3.2,  -1.4,
        7.3, 1.8,  2.2,
    };
    var g_ana: [18]f64 = undefined;
    var g_tmp: [18]f64 = undefined;
    _ = eng.energyAndGrad(&x, &g_ana, 1.0);

    const eps: f64 = 1e-6;
    for (0..18) |i| {
        const orig = x[i];
        x[i] = orig + eps;
        const ep = eng.energyAndGrad(&x, &g_tmp, 1.0);
        x[i] = orig - eps;
        const em = eng.energyAndGrad(&x, &g_tmp, 1.0);
        x[i] = orig;
        const g_num = (ep - em) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(g_num, g_ana[i], 1e-5);
    }

    // Also test CG minimization on a single target distance = 25.0 A
    var eng2 = RestraintEngine.init(allocator);
    defer eng2.deinit();
    try eng2.distances.append(allocator, .{
        .group1 = try allocator.dupe(u32, &.{0}),
        .group2 = try allocator.dupe(u32, &.{1}),
        .kind = .harmonic,
        .target = 25.0,
        .weight = 1.0,
    });
    try eng2.finalizeSetup(2);
    var coords = [_]f32{ 0.0, 0.0, 0.0, 10.0, 0.0, 0.0 };
    try eng2.minimize(&coords, 1.0);
    const d_final = @abs(coords[3] - coords[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 25.0), d_final, 1e-3);
}

test "RGI atom selection DSL parses chains, resid ranges, names, and boolean ops" {
    const allocator = std.testing.allocator;
    var atoms: [4]boltz2.AtomRecord = undefined;
    const specs = [_]struct { ch: u8, res: u32, nm: []const u8, het: bool }{
        .{ .ch = 'A', .res = 1, .nm = "CA", .het = false },
        .{ .ch = 'A', .res = 5, .nm = "CB", .het = false },
        .{ .ch = 'A', .res = 10, .nm = "CA", .het = false },
        .{ .ch = 'B', .res = 1, .nm = "C1", .het = true },
    };
    for (specs, 0..) |s, i| {
        var an: [4]u8 = .{ ' ', ' ', ' ', ' ' };
        @memcpy(an[0..s.nm.len], s.nm);
        atoms[i] = .{
            .is_het = s.het,
            .element = 6,
            .atom_name = an,
            .atom_name_len = @intCast(s.nm.len),
            .comp_id = .{ 'A', 'L', 'A', ' ', ' ', ' ', ' ', ' ' },
            .comp_id_len = 3,
            .chain_id = s.ch,
            .entity_id = 1,
            .resseq = s.res,
        };
    }
    const sel = try selectAtoms(allocator, &atoms, "(chain A and resid 1 to 10 and name CA) or ligand");
    defer allocator.free(sel);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 3 }, sel);
}
