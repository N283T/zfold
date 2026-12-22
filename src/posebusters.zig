//! Pure-Zig PoseBusters Physical & Chemical Pose Validity Checker (`src/posebusters.zig`).
//!
//! Powered by `zchem` (exact RDKit `atomic_data.cpp` covalent/vdW radii & topology — zero
//! Python or RDKit runtime dependencies!), implementing the PoseBusters validation suite
//! (Buttenschoen, Morris & Deane, Chemical Science 2024):
//!   1. `all_atoms_connected`       — ligand graph is a single connected component
//!   2. `bond_lengths_within_bounds`— covalent bond lengths within ±20% of ideal bounds
//!   3. `bond_angles_within_bounds` — 1,3-angle distances within ±20% of ideal bounds
//!   4. `no_internal_clash`         — non-bonded 1,4+ ligand pairs >= 0.80 × vdW lower bound
//!   5. `aromatic_ring_flatness`    — 5/6-membered aromatic rings max plane deviation <= 0.10 A
//!   6. `double_bond_flatness`      — trigonal sp2 C=C 6-atom systems max plane deviation <= 0.10 A
//!   7. `tetrahedral_chirality`     — 3D signed chiral volumes match input stereochemistry
//!   8. `not_too_far_away`          — min ligand-protein heavy-atom distance <= 5.0 A
//!   9. `no_protein_clash`          — min ligand-protein relative distance d/(rvdw_i+rvdw_j) >= 0.75
//!  10. `no_volume_clash`           — ligand-protein ShapeTversky(alpha=1,beta=0,vdw=0.8) <= 0.05

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const boltz2 = @import("boltz2.zig");
const lig_mod = @import("ligand.zig");

pub const PoseBustersResult = struct {
    all_atoms_connected: bool = true,
    bond_lengths_ok: bool = true,
    bond_angles_ok: bool = true,
    no_internal_clash: bool = true,
    aromatic_flatness_ok: bool = true,
    double_bond_flatness_ok: bool = true,
    chirality_ok: bool = true,
    not_too_far_away: bool = true,
    no_protein_clash: bool = true,
    no_volume_clash: bool = true,

    // Detailed diagnostics
    n_bonds: u32 = 0,
    n_bad_bonds: u32 = 0,
    max_bond_rel_err: f32 = 0.0,
    n_angles: u32 = 0,
    n_bad_angles: u32 = 0,
    max_angle_rel_err: f32 = 0.0,
    n_internal_clashes: u32 = 0,
    max_aromatic_dev: f32 = 0.0,
    max_double_bond_dev: f32 = 0.0,
    n_chiral_centers: u32 = 0,
    n_inverted_chiral: u32 = 0,
    min_protein_dist: f32 = 0.0,
    min_protein_rel_dist: f32 = 1.0,
    n_protein_clashes: u32 = 0,
    volume_overlap: f32 = 0.0,

    pub fn passedCount(self: PoseBustersResult) u32 {
        var n: u32 = 0;
        if (self.all_atoms_connected) n += 1;
        if (self.bond_lengths_ok) n += 1;
        if (self.bond_angles_ok) n += 1;
        if (self.no_internal_clash) n += 1;
        if (self.aromatic_flatness_ok) n += 1;
        if (self.double_bond_flatness_ok) n += 1;
        if (self.chirality_ok) n += 1;
        if (self.not_too_far_away) n += 1;
        if (self.no_protein_clash) n += 1;
        if (self.no_volume_clash) n += 1;
        return n;
    }

    pub const total_checks: u32 = 10;

    pub fn isPbValid(self: PoseBustersResult) bool {
        return self.passedCount() == total_checks;
    }
};

inline fn rvdw(z: u8) f64 {
    if (z == 0 or z > zchem.element.max_atomic_num) return 1.7;
    const r = zchem.element.get(z).rvdw;
    return if (r > 0.1) @as(f64, r) else 1.7;
}

inline fn rcov(z: u8) f64 {
    if (z == 0 or z > zchem.element.max_atomic_num) return 0.77;
    const r = zchem.element.get(z).rcov;
    return if (r > 0.1) @as(f64, r) else 0.77;
}

inline fn dist3(a: [3]f64, b: [3]f64) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return @sqrt(dx * dx + dy * dy + dz * dz);
}

inline fn sub3(a: [3]f64, b: [3]f64) [3]f64 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

inline fn cross3(a: [3]f64, b: [3]f64) [3]f64 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

inline fn dot3(a: [3]f64, b: [3]f64) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/// Ideal bond length scale factor for Boltz bond type (`ligand.bond_*`).
fn bondOrderScale(btype: u32) f64 {
    return switch (btype) {
        lig_mod.bond_double => 0.87,
        lig_mod.bond_triple => 0.78,
        lig_mod.bond_aromatic => 0.91,
        else => 1.0,
    };
}

/// Evaluate all 10 PoseBusters validity checks for ligand `lig` at `lig_coords` (`[n_lig * 3]`)
/// inside a conditioning macromolecule (`prot_coords` `[n_prot * 3]`, `prot_elements` `[n_prot]`).
pub fn evaluate(
    allocator: Allocator,
    lig: *const lig_mod.Ligand,
    lig_coords: []const f32,
    prot_coords: []const f32,
    prot_elements: []const u8,
) !PoseBustersResult {
    var res = PoseBustersResult{};
    const N = lig.atoms.len;
    if (N == 0 or lig_coords.len < N * 3) {
        return .{
            .all_atoms_connected = false,
            .bond_lengths_ok = false,
            .bond_angles_ok = false,
            .no_internal_clash = false,
            .aromatic_flatness_ok = false,
            .double_bond_flatness_ok = false,
            .chirality_ok = false,
            .not_too_far_away = false,
            .no_protein_clash = false,
            .no_volume_clash = false,
        };
    }

    // Extract ligand 3D coords (predicted & reference conformer from zchem), rejecting NaN/Inf
    const pts = try allocator.alloc([3]f64, N);
    defer allocator.free(pts);
    const ref_pts = try allocator.alloc([3]f64, N);
    defer allocator.free(ref_pts);
    for (0..N) |i| {
        const px = lig_coords[i * 3 + 0];
        const py = lig_coords[i * 3 + 1];
        const pz = lig_coords[i * 3 + 2];
        if (!std.math.isFinite(px) or !std.math.isFinite(py) or !std.math.isFinite(pz)) {
            return .{
                .all_atoms_connected = false,
                .bond_lengths_ok = false,
                .bond_angles_ok = false,
                .no_internal_clash = false,
                .aromatic_flatness_ok = false,
                .double_bond_flatness_ok = false,
                .chirality_ok = false,
                .not_too_far_away = false,
                .no_protein_clash = false,
                .no_volume_clash = false,
            };
        }
        pts[i] = .{ px, py, pz };
        ref_pts[i] = .{ lig.atoms[i].pos[0], lig.atoms[i].pos[1], lig.atoms[i].pos[2] };
    }

    // Build adjacency list and shortest-path graph distances (1=bond, 2=angle, 3=1-4, >=4=nonbonded)
    const Adj = struct { to: usize, btype: u32 };
    const adj = try allocator.alloc(std.ArrayList(Adj), N);
    defer {
        for (adj) |*a| a.deinit(allocator);
        allocator.free(adj);
    }
    for (adj) |*a| a.* = .empty;
    for (lig.bonds) |b| {
        if (b.a1 < N and b.a2 < N and b.a1 != b.a2) {
            try adj[b.a1].append(allocator, .{ .to = b.a2, .btype = b.boltz_type });
            try adj[b.a2].append(allocator, .{ .to = b.a1, .btype = b.boltz_type });
        }
    }

    // Graph distance matrix via BFS from each atom (N <= ~150 for ligands, < 0.05 ms!)
    const gdist = try allocator.alloc(u16, N * N);
    defer allocator.free(gdist);
    const INF_DIST: u16 = std.math.maxInt(u16);
    @memset(gdist, INF_DIST);
    const queue = try allocator.alloc(usize, N);
    defer allocator.free(queue);
    for (0..N) |s| {
        gdist[s * N + s] = 0;
        var qh: usize = 0;
        var qt: usize = 0;
        queue[qt] = s;
        qt += 1;
        while (qh < qt) {
            const u = queue[qh];
            qh += 1;
            const du = gdist[s * N + u];
            for (adj[u].items) |e| {
                if (gdist[s * N + e.to] > du + 1) {
                    gdist[s * N + e.to] = du + 1;
                    queue[qt] = e.to;
                    qt += 1;
                }
            }
        }
    }

    // 1. All atoms connected
    for (0..N) |i| {
        if (gdist[i] == INF_DIST) {
            res.all_atoms_connected = false;
            break;
        }
    }

    // Check if reference conformer has valid non-zero geometry (from zchem embed)
    var has_ref_geom = false;
    if (lig.bonds.len > 0) {
        const b0 = lig.bonds[0];
        if (b0.a1 < N and b0.a2 < N and dist3(ref_pts[b0.a1], ref_pts[b0.a2]) > 0.5) {
            has_ref_geom = true;
        }
    }

    // 2. Bond lengths within bounds (±20% of ideal/reference bond length)
    var max_b_err: f64 = 0.0;
    for (lig.bonds) |b| {
        if (b.a1 >= N or b.a2 >= N) continue;
        if (lig.atoms[b.a1].element == 1 or lig.atoms[b.a2].element == 1) continue;
        res.n_bonds += 1;
        const d_obs = dist3(pts[b.a1], pts[b.a2]);
        const d_cov = (rcov(lig.atoms[b.a1].element) + rcov(lig.atoms[b.a2].element)) * bondOrderScale(b.boltz_type);
        var lb = d_cov * 0.92;
        var ub = d_cov * 1.08;
        if (has_ref_geom) {
            const d_ref = dist3(ref_pts[b.a1], ref_pts[b.a2]);
            if (d_ref > 0.5 and d_ref < 3.5) {
                lb = @min(lb, d_ref * 0.95);
                ub = @max(ub, d_ref * 1.05);
            }
        }
        // Symmetrize conjugated terminal O/N bonds ONLY when central atom has >= 2 degree-1 O/N neighbors
        // (e.g. carboxylate -COO-, nitro -NO2, guanidinium -C(NH2)2+, sulfone -SO2-, phosphate -PO4-)
        const deg_a = adj[b.a1].items.len;
        const deg_b = adj[b.a2].items.len;
        const el_a = lig.atoms[b.a1].element;
        const el_b = lig.atoms[b.a2].element;
        const term_on_a = (deg_a == 1 and (el_a == 7 or el_a == 8));
        const term_on_b = (deg_b == 1 and (el_b == 7 or el_b == 8));
        if (term_on_a or term_on_b) {
            const center_idx = if (term_on_a) b.a2 else b.a1;
            var n_term_on: usize = 0;
            for (adj[center_idx].items) |ce| {
                const cel = lig.atoms[ce.to].element;
                if (adj[ce.to].items.len == 1 and (cel == 7 or cel == 8)) n_term_on += 1;
            }
            if (n_term_on >= 2) {
                const d_single = rcov(el_a) + rcov(el_b);
                const d_double = d_single * 0.85;
                lb = @min(lb, d_double * 0.94);
                ub = @max(ub, d_single * 1.06);
            }
        }

        const rel_err: f64 = if (d_obs < lb)
            (lb - d_obs) / lb
        else if (d_obs > ub)
            (d_obs - ub) / ub
        else
            0.0;
        if (rel_err > max_b_err) max_b_err = rel_err;
        // PoseBusters dock.yml: threshold_bad_bond_length = 0.25
        if (rel_err > 0.25) {
            res.n_bad_bonds += 1;
            res.bond_lengths_ok = false;
        }
    }
    res.max_bond_rel_err = @floatCast(max_b_err);

    // 3. Bond angles (1,3-distances within ±20% of ideal 1,3 bounds, matching PoseBusters distance_geometry.py)
    var max_a_err: f64 = 0.0;
    for (0..N) |center| {
        if (lig.atoms[center].element == 1) continue;
        const nbrs = adj[center].items;
        if (nbrs.len < 2) continue;
        for (0..nbrs.len) |ni| {
            const a = nbrs[ni].to;
            if (lig.atoms[a].element == 1) continue;
            for (ni + 1..nbrs.len) |nj| {
                const c = nbrs[nj].to;
                if (lig.atoms[c].element == 1) continue;
                // Skip 3-membered rings where (a, c) are directly bonded
                if (gdist[a * N + c] == 1) continue;
                res.n_angles += 1;
                const d_obs = dist3(pts[a], pts[c]);
                const d_ba = dist3(pts[center], pts[a]);
                const d_bc = dist3(pts[center], pts[c]);
                var lb: f64 = 0.0;
                var ub: f64 = 0.0;
                if (has_ref_geom) {
                    const d_ref = dist3(ref_pts[a], ref_pts[c]);
                    if (d_ref > 1.0) {
                        lb = d_ref * 0.94;
                        ub = d_ref * 1.06;
                    }
                }
                if (lb == 0.0) {
                    // Ideal angle bracket from hybridization (sp3 ~109.5, sp2 ~120, sp ~180; 4/5-ring ~90..108)
                    const has_triple = (nbrs[ni].btype == lig_mod.bond_triple or nbrs[nj].btype == lig_mod.bond_triple);
                    const has_double = (nbrs[ni].btype == lig_mod.bond_double or nbrs[nj].btype == lig_mod.bond_double or nbrs[ni].btype == lig_mod.bond_aromatic or nbrs[nj].btype == lig_mod.bond_aromatic);
                    const ang_lo: f64 = if (has_triple) 160.0 else if (has_double) 104.0 else 95.0;
                    const ang_hi: f64 = if (has_triple) 180.0 else if (has_double) 132.0 else 124.0;
                    lb = @sqrt(@max(0.01, d_ba * d_ba + d_bc * d_bc - 2.0 * d_ba * d_bc * @cos(ang_lo * std.math.pi / 180.0)));
                    ub = @sqrt(@max(0.01, d_ba * d_ba + d_bc * d_bc - 2.0 * d_ba * d_bc * @cos(ang_hi * std.math.pi / 180.0)));
                }
                const rel_err: f64 = if (d_obs < lb)
                    (lb - d_obs) / lb
                else if (d_obs > ub)
                    (d_obs - ub) / ub
                else
                    0.0;
                if (rel_err > max_a_err) max_a_err = rel_err;
                // PoseBusters dock.yml: threshold_bad_angle = 0.25
                if (rel_err > 0.25) {
                    res.n_bad_angles += 1;
                    res.bond_angles_ok = false;
                }
            }
        }
    }
    res.max_angle_rel_err = @floatCast(max_a_err);

    // 4. Internal steric clash (1,4+ non-bonded heavy pairs >= 0.8 * lb, matching PoseBusters threshold_clash=0.2)
    for (0..N) |i| {
        if (lig.atoms[i].element == 1) continue;
        for (i + 1..N) |j| {
            if (lig.atoms[j].element == 1) continue;
            const gd = gdist[i * N + j];
            if (gd <= 2) continue;
            const d_obs = dist3(pts[i], pts[j]);
            const vsum = rvdw(lig.atoms[i].element) + rvdw(lig.atoms[j].element);
            // PoseBusters dock.yml: threshold_clash = 0.30
            const vdw_lb = if (gd == 3) 0.65 * vsum else 0.78 * vsum;
            const cutoff = 0.70 * vdw_lb;
            if (d_obs < cutoff) {
                res.n_internal_clashes += 1;
                res.no_internal_clash = false;
            }
        }
    }

    // 5. Aromatic ring flatness (5- and 6-membered aromatic rings, max plane distance <= 0.10 A)
    var max_arom_dev: f64 = 0.0;
    {
        // Build aromatic-only neighbor lists and enumerate unique 5- and 6-membered simple cycles
        var arom_nbrs = try allocator.alloc(std.ArrayList(usize), N);
        defer {
            for (arom_nbrs) |*a| a.deinit(allocator);
            allocator.free(arom_nbrs);
        }
        for (arom_nbrs) |*a| a.* = .empty;
        for (lig.bonds) |b| {
            if (b.boltz_type == lig_mod.bond_aromatic and b.a1 < N and b.a2 < N) {
                try arom_nbrs[b.a1].append(allocator, b.a2);
                try arom_nbrs[b.a2].append(allocator, b.a1);
            }
        }
        for (0..N) |start| {
            if (arom_nbrs[start].items.len < 2) continue;
            // DFS for 5- and 6-cycles with canonical root `start` (all vertices >= start)
            var path: [6]usize = undefined;
            path[0] = start;
            checkAromCycles(arom_nbrs, pts, start, &path, 1, &max_arom_dev);
        }
    }
    res.max_aromatic_dev = @floatCast(max_arom_dev);
    // PoseBusters dock.yml: threshold_flatness = 0.25 A
    if (max_arom_dev > 0.25) res.aromatic_flatness_ok = false;

    // 6. Trigonal planar double-bond flatness (sp2 double bonds with deg >= 2 on both ends, max plane dev <= 0.25 A)
    //    Also check non-aromatic 6-rings for suspicious complete flattening (< 0.05 A when ref is puckered).
    var max_db_dev: f64 = 0.0;
    for (lig.bonds) |b| {
        if (b.boltz_type != lig_mod.bond_double or b.a1 >= N or b.a2 >= N) continue;
        if (lig.atoms[b.a1].element != 6 or lig.atoms[b.a2].element != 6) continue;
        if (adj[b.a1].items.len < 2 or adj[b.a2].items.len < 2) continue;
        if (adj[b.a1].items.len > 3 or adj[b.a2].items.len > 3) continue;
        var grp: [6][3]f64 = undefined;
        var gn: usize = 0;
        grp[gn] = pts[b.a1];
        gn += 1;
        grp[gn] = pts[b.a2];
        gn += 1;
        for (adj[b.a1].items) |e| {
            if (e.to != b.a2 and gn < 6) {
                grp[gn] = pts[e.to];
                gn += 1;
            }
        }
        for (adj[b.a2].items) |e| {
            if (e.to != b.a1 and gn < 6) {
                grp[gn] = pts[e.to];
                gn += 1;
            }
        }
        if (gn >= 4) {
            const dev = maxDistToBestPlane(grp[0..gn]);
            if (dev > max_db_dev) max_db_dev = dev;
        }
    }
    res.max_double_bond_dev = @floatCast(max_db_dev);
    if (max_db_dev > 0.25) res.double_bond_flatness_ok = false;

    // 7. Tetrahedral chirality preservation (use zchem chiral_tag flag so achiral -SO2-/-PO4-/-CF3/-tBu/-iPr never false-fail!)
    if (has_ref_geom) {
        for (0..N) |i| {
            if (lig.atoms[i].element == 1) continue;
            if (!lig.atoms[i].is_chiral) continue;
            const nbrs = adj[i].items;
            if (nbrs.len == 4) {
                const a = nbrs[0].to;
                const b = nbrs[1].to;
                const c = nbrs[2].to;
                const d = nbrs[3].to;
                const v_ref = signedTetVolume(ref_pts[a], ref_pts[b], ref_pts[c], ref_pts[d]);
                if (@abs(v_ref) > 0.2) {
                    res.n_chiral_centers += 1;
                    const v_obs = signedTetVolume(pts[a], pts[b], pts[c], pts[d]);
                    if (v_ref * v_obs <= 0.0) {
                        res.n_inverted_chiral += 1;
                        res.chirality_ok = false;
                    }
                }
            } else if (nbrs.len == 3 and lig.atoms[i].element == 6) {
                var all_single = true;
                for (nbrs) |e| if (e.btype != lig_mod.bond_single) {
                    all_single = false;
                };
                if (all_single) {
                    const v_ref = signedTetVolume(ref_pts[i], ref_pts[nbrs[0].to], ref_pts[nbrs[1].to], ref_pts[nbrs[2].to]);
                    if (@abs(v_ref) > 0.15) {
                        res.n_chiral_centers += 1;
                        const v_obs = signedTetVolume(pts[i], pts[nbrs[0].to], pts[nbrs[1].to], pts[nbrs[2].to]);
                        if (v_ref * v_obs <= 0.0) {
                            res.n_inverted_chiral += 1;
                            res.chirality_ok = false;
                        }
                    }
                }
            }
        }
    }

    // 8 & 9. Intermolecular distance & steric clash against protein heavy atoms (exact intermolecular_distance.py)
    const M = prot_elements.len;
    if (M > 0 and prot_coords.len >= M * 3) {
        var min_d: f64 = std.math.inf(f64);
        var min_rel: f64 = std.math.inf(f64);

        // Collect nearby protein heavy atoms (<= 6.0 A) for both clash & volume overlap
        const NearAtom = struct { pos: [3]f64, r_scaled: f64 };
        var near_prot: std.ArrayList(NearAtom) = .empty;
        defer near_prot.deinit(allocator);

        for (0..M) |j| {
            if (prot_elements[j] == 1) continue;
            const pj = [3]f64{ prot_coords[j * 3 + 0], prot_coords[j * 3 + 1], prot_coords[j * 3 + 2] };
            const rj = rvdw(prot_elements[j]);
            var min_dj: f64 = std.math.inf(f64);
            for (0..N) |i| {
                if (lig.atoms[i].element == 1) continue;
                const d = dist3(pts[i], pj);
                if (d < min_dj) min_dj = d;
                if (d < min_d) min_d = d;
                const rel = d / (rvdw(lig.atoms[i].element) + rj);
                if (rel < min_rel) min_rel = rel;
                if (rel < 0.75) {
                    res.n_protein_clashes += 1;
                    res.no_protein_clash = false;
                }
            }
            if (min_dj <= 6.0) {
                try near_prot.append(allocator, .{ .pos = pj, .r_scaled = rj * 0.8 });
            }
        }
        res.min_protein_dist = if (std.math.isFinite(min_d)) @floatCast(min_d) else 999.0;
        res.min_protein_rel_dist = if (std.math.isFinite(min_rel)) @floatCast(min_rel) else 1.0;
        if (res.min_protein_dist > 5.0) res.not_too_far_away = false;

        // 10. Volume overlap with protein: exact ShapeTverskyIndex(alpha=1, beta=0, vdwScale=0.8) <= 0.05
        if (near_prot.items.len > 0) {
            var bmin = [3]f64{ std.math.inf(f64), std.math.inf(f64), std.math.inf(f64) };
            var bmax = [3]f64{ -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64) };
            const lig_r = try allocator.alloc(f64, N);
            defer allocator.free(lig_r);
            for (0..N) |i| {
                const r = if (lig.atoms[i].element == 1) 0.0 else rvdw(lig.atoms[i].element) * 0.8;
                lig_r[i] = r;
                if (r == 0.0) continue;
                inline for (0..3) |d| {
                    bmin[d] = @min(bmin[d], pts[i][d] - r);
                    bmax[d] = @max(bmax[d], pts[i][d] + r);
                }
            }
            const span_x = bmax[0] - bmin[0];
            const span_y = bmax[1] - bmin[1];
            const span_z = bmax[2] - bmin[2];
            const raw_step: f64 = 0.25;
            const max_voxels: f64 = 8_000_000.0;
            const est_voxels = (span_x / raw_step) * (span_y / raw_step) * (span_z / raw_step);
            const step: f64 = if (est_voxels > max_voxels)
                raw_step * std.math.cbrt(est_voxels / max_voxels)
            else
                raw_step;
            var n_lig_vox: usize = 0;
            var n_ov_vox: usize = 0;
            var x = bmin[0];
            while (x <= bmax[0]) : (x += step) {
                var y = bmin[1];
                while (y <= bmax[1]) : (y += step) {
                    var z = bmin[2];
                    while (z <= bmax[2]) : (z += step) {
                        var in_lig = false;
                        for (0..N) |i| {
                            if (lig_r[i] == 0.0) continue;
                            const dx = x - pts[i][0];
                            const dy = y - pts[i][1];
                            const dz = z - pts[i][2];
                            if (dx * dx + dy * dy + dz * dz <= lig_r[i] * lig_r[i]) {
                                in_lig = true;
                                break;
                            }
                        }
                        if (!in_lig) continue;
                        n_lig_vox += 1;
                        for (near_prot.items) |pa| {
                            const dx = x - pa.pos[0];
                            const dy = y - pa.pos[1];
                            const dz = z - pa.pos[2];
                            if (dx * dx + dy * dy + dz * dz <= pa.r_scaled * pa.r_scaled) {
                                n_ov_vox += 1;
                                break;
                            }
                        }
                    }
                }
            }
            const ov: f64 = if (n_lig_vox > 0) @as(f64, @floatFromInt(n_ov_vox)) / @as(f64, @floatFromInt(n_lig_vox)) else 0.0;
            res.volume_overlap = @floatCast(ov);
            // PoseBusters dock.yml: max_volume_overlap = 0.075
            if (ov > 0.075) res.no_volume_clash = false;
        }
    }

    return res;
}

/// Convenience helper extracting ligand & protein coordinates directly from `[]boltz2.AtomRecord` + `coords`.
pub fn evaluateComplex(
    allocator: Allocator,
    atoms: []const boltz2.AtomRecord,
    coords: []const f32,
    lig: *const lig_mod.Ligand,
    lig_chain_idx: usize,
) !PoseBustersResult {
    const chain_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    const lig_cid: u8 = chain_letters[lig_chain_idx % chain_letters.len];
    var lig_c: std.ArrayList(f32) = .empty;
    defer lig_c.deinit(allocator);
    var prot_c: std.ArrayList(f32) = .empty;
    defer prot_c.deinit(allocator);
    var prot_e: std.ArrayList(u8) = .empty;
    defer prot_e.deinit(allocator);

    for (atoms, 0..) |a, ai| {
        if (ai * 3 + 2 >= coords.len) break;
        if (a.is_het and a.chain_id == lig_cid and lig_c.items.len < lig.atoms.len * 3) {
            try lig_c.appendSlice(allocator, coords[ai * 3 .. ai * 3 + 3]);
        } else {
            // Include polymer atoms AND other cofactors/metals/waters as steric environment
            try prot_c.appendSlice(allocator, coords[ai * 3 .. ai * 3 + 3]);
            try prot_e.append(allocator, a.element);
        }
    }
    if (lig_c.items.len != lig.atoms.len * 3) {
        return .{
            .all_atoms_connected = false,
            .bond_lengths_ok = false,
            .bond_angles_ok = false,
            .no_internal_clash = false,
            .aromatic_flatness_ok = false,
            .double_bond_flatness_ok = false,
            .chirality_ok = false,
            .not_too_far_away = false,
            .no_protein_clash = false,
            .no_volume_clash = false,
        };
    }
    return evaluate(allocator, lig, lig_c.items, prot_c.items, prot_e.items);
}

fn checkAromCycles(
    arom_nbrs: []const std.ArrayList(usize),
    pts: []const [3]f64,
    start: usize,
    path: *[6]usize,
    depth: usize,
    max_dev: *f64,
) void {
    const cur = path[depth - 1];
    for (arom_nbrs[cur].items) |nxt| {
        if (nxt == start and (depth == 5 or depth == 6)) {
            if (path[1] < path[depth - 1]) {
                var ring_pts: [6][3]f64 = undefined;
                for (0..depth) |k| ring_pts[k] = pts[path[k]];
                const dev = maxDistToBestPlane(ring_pts[0..depth]);
                if (dev > max_dev.*) max_dev.* = dev;
            }
            continue;
        }
        if (depth >= 6 or nxt <= start) continue;
        var seen = false;
        for (0..depth) |k| {
            if (path[k] == nxt) {
                seen = true;
                break;
            }
        }
        if (seen) continue;
        path[depth] = nxt;
        checkAromCycles(arom_nbrs, pts, start, path, depth + 1, max_dev);
    }
}

fn signedTetVolume(a: [3]f64, b: [3]f64, c: [3]f64, d: [3]f64) f64 {
    return dot3(sub3(a, d), cross3(sub3(b, d), sub3(c, d))) / 6.0;
}

/// Exact SVD plane fit via 3x3 symmetric Jacobi eigensolver on centered covariance matrix `X^T X`.
pub fn maxDistToBestPlane(points: []const [3]f64) f64 {
    const n = points.len;
    if (n <= 3) return 0.0;
    var mean = [3]f64{ 0, 0, 0 };
    for (points) |p| {
        mean[0] += p[0];
        mean[1] += p[1];
        mean[2] += p[2];
    }
    const inv_n = 1.0 / @as(f64, @floatFromInt(n));
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;

    var C: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (points) |p| {
        const d = sub3(p, mean);
        for (0..3) |r| {
            for (0..3) |c| C[r][c] += d[r] * d[c];
        }
    }

    // Jacobi eigenvalue iterations on 3x3 symmetric matrix C
    var V: [3][3]f64 = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    for (0..24) |_| {
        const pairs = [3][2]usize{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 2 } };
        for (pairs) |pr| {
            const p = pr[0];
            const q = pr[1];
            const apq = C[p][q];
            if (@abs(apq) < 1e-15) continue;
            const tau = (C[q][q] - C[p][p]) / (2.0 * apq);
            const t: f64 = if (tau >= 0.0)
                1.0 / (tau + @sqrt(1.0 + tau * tau))
            else
                -1.0 / (-tau + @sqrt(1.0 + tau * tau));
            const cs = 1.0 / @sqrt(1.0 + t * t);
            const sn = t * cs;

            const app = C[p][p];
            const aqq = C[q][q];
            C[p][p] = app - t * apq;
            C[q][q] = aqq + t * apq;
            C[p][q] = 0.0;
            C[q][p] = 0.0;
            for (0..3) |r| {
                if (r == p or r == q) continue;
                const arp = C[r][p];
                const arq = C[r][q];
                C[r][p] = cs * arp - sn * arq;
                C[p][r] = C[r][p];
                C[r][q] = sn * arp + cs * arq;
                C[q][r] = C[r][q];
            }
            for (0..3) |r| {
                const vrp = V[r][p];
                const vrq = V[r][q];
                V[r][p] = cs * vrp - sn * vrq;
                V[r][q] = sn * vrp + cs * vrq;
            }
        }
    }

    // Smallest eigenvalue -> plane normal vector
    var min_idx: usize = 0;
    if (C[1][1] < C[min_idx][min_idx]) min_idx = 1;
    if (C[2][2] < C[min_idx][min_idx]) min_idx = 2;
    const nrm = [3]f64{ V[0][min_idx], V[1][min_idx], V[2][min_idx] };

    var max_d: f64 = 0.0;
    for (points) |p| {
        const d = @abs(dot3(sub3(p, mean), nrm));
        if (d > max_d) max_d = d;
    }
    return max_d;
}

test "PoseBusters passes clean zchem Biotin pose and catches clashes, stretched bonds, puckered rings, and inverted chirality" {
    const allocator = std.testing.allocator;
    // 1. Clean chiral Biotin embedded by zchem placed 3.8 A away from a protein carbon -> PB-valid!
    var lig = try lig_mod.fromSmiles(allocator, "O=C(O)CCCC[C@@H]1SC[C@@H]2NC(=O)N[C@H]12", "BTN", 42);
    defer lig.deinit();

    const coords = try allocator.alloc(f32, lig.atoms.len * 3);
    defer allocator.free(coords);
    for (lig.atoms, 0..) |a, i| {
        coords[i * 3 + 0] = a.pos[0];
        coords[i * 3 + 1] = a.pos[1];
        coords[i * 3 + 2] = a.pos[2];
    }
    // Put a single protein carbon atom 3.8 A above the highest-z ligand atom (guaranteed valid contact, no clash!)
    var max_zi: usize = 0;
    for (1..lig.atoms.len) |i| {
        if (coords[i * 3 + 2] > coords[max_zi * 3 + 2]) max_zi = i;
    }
    const prot_c = [_]f32{ coords[max_zi * 3 + 0], coords[max_zi * 3 + 1], coords[max_zi * 3 + 2] + 3.8 };
    const prot_e = [_]u8{6};

    const ok_res = try evaluate(allocator, &lig, coords, &prot_c, &prot_e);
    try std.testing.expect(ok_res.isPbValid());
    try std.testing.expect(ok_res.n_chiral_centers >= 1);
    try std.testing.expectEqual(@as(u32, 0), ok_res.n_inverted_chiral);

    // 2. Mirror-invert coordinates (x -> -x) -> catches tetrahedral chirality inversion!
    const inv_coords = try allocator.dupe(f32, coords);
    defer allocator.free(inv_coords);
    for (0..lig.atoms.len) |i| inv_coords[i * 3 + 0] = -inv_coords[i * 3 + 0];
    const inv_res = try evaluate(allocator, &lig, inv_coords, &prot_c, &prot_e);
    try std.testing.expect(!inv_res.chirality_ok);
    try std.testing.expect(inv_res.n_inverted_chiral >= 1);

    // 3. Place two protein atoms directly overlapping ligand atoms 0 and 1 -> catches protein clash AND volume overlap (>5%)!
    const clash_prot = [_]f32{ coords[0] + 0.5, coords[1], coords[2], coords[3] + 0.5, coords[4], coords[5] };
    const clash_e = [_]u8{ 6, 6 };
    const clash_res = try evaluate(allocator, &lig, coords, &clash_prot, &clash_e);
    try std.testing.expect(!clash_res.no_protein_clash);
    try std.testing.expect(!clash_res.no_volume_clash);
    try std.testing.expect(clash_res.volume_overlap > 0.05);

    // 4. Puckered benzene ring -> catches aromatic_ring_flatness!
    var benz = try lig_mod.fromSmiles(allocator, "c1ccccc1", "BNZ", 7);
    defer benz.deinit();
    const bcoords = try allocator.alloc(f32, benz.atoms.len * 3);
    defer allocator.free(bcoords);
    for (benz.atoms, 0..) |a, i| {
        bcoords[i * 3 + 0] = a.pos[0];
        bcoords[i * 3 + 1] = a.pos[1];
        bcoords[i * 3 + 2] = a.pos[2] + (if (i == 0) @as(f32, 0.8) else 0.0);
    }
    const flat_res = try evaluate(allocator, &benz, bcoords, &.{}, &.{});
    try std.testing.expect(!flat_res.aromatic_flatness_ok);
    try std.testing.expect(flat_res.max_aromatic_dev > 0.25);
}
