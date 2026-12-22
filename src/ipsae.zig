//! Pure-Zig implementation of Dunbrack Lab's ipSAE (v4, 2026) and companion
//! protein-protein / protein-nucleic interface quality metrics:
//!   - `ipSAE` (`ipsae_d0res_max`, primary score — per-residue `d0` on PAE < cutoff)
//!   - `ipSAE_d0dom` (domain-level `d0` from interface residues with PAE < cutoff)
//!   - `ipSAE_d0chn` (chain-pair `d0` from total residues in both chains)
//!   - `ipTM_d0chn` (inter-chain pTM without PAE cutoff)
//!   - `pDockQ` (Bryant et al. 2022, 8.0 A Cβ cutoff)
//!   - `pDockQ2` (Zhu et al. 2023, 8.0 A Cβ cutoff + PAE pTM with d0 = 10)
//!   - `LIS` (Local Interaction Score, Kim et al. 2024: mean((12 - PAE)/12) for PAE < 12)
//!
//! Reference: DunbrackLab/IPSAE (`ipsae.py`, version 4, Jan 2026).

const std = @import("std");
const Allocator = std.mem.Allocator;
const boltz2 = @import("boltz2.zig");

pub const default_pae_cutoff: f32 = 10.0;
pub const default_dist_cutoff: f32 = 15.0;

pub const ChainPairMetrics = struct {
    chain_a: u32,
    chain_b: u32,
    ipsae: f32, // ipsae_d0res_max (primary Dunbrack ipSAE score)
    ipsae_ab: f32, // directional A->B ipSAE (d0res)
    ipsae_ba: f32, // directional B->A ipSAE (d0res)
    nres1: u32, // residue count of chain A
    nres2: u32, // residue count of chain B
    ipsae_d0dom: f32, // ipsae_d0dom_max
    ipsae_d0chn: f32, // ipsae_d0chn_max
    iptm_d0chn: f32, // iptm_d0chn_max
    pdockq: f32, // max(pDockQ[a][b], pDockQ[b][a])
    pdockq2: f32, // max(pDockQ2[a][b], pDockQ2[b][a])
    lis: f32, // 0.5 * (LIS[a][b] + LIS[b][a]) (and max tracked)
    lis_max: f32,
    n0chn: u32,
    n0dom: u32,
    n0res: u32,
    d0res: f32,
    valid_pairs: u32,
    dist_valid_pairs: u32,
};

pub const IpsaeResult = struct {
    allocator: Allocator,
    /// Global maximum across all distinct polymer chain pairs (0 if single chain).
    ipsae: f32 = 0.0,
    ipsae_d0dom: f32 = 0.0,
    ipsae_d0chn: f32 = 0.0,
    iptm_d0chn: f32 = 0.0,
    pdockq: f32 = 0.0,
    pdockq2: f32 = 0.0,
    lis: f32 = 0.0,
    pairs: []ChainPairMetrics = &.{},

    pub fn deinit(self: *IpsaeResult) void {
        if (self.pairs.len > 0) self.allocator.free(self.pairs);
        self.* = undefined;
    }
};

/// Exact Dunbrack `calc_d0(L, pair_type)` (Yang & Skolnick 2004).
pub inline fn calcD0(L_u: usize, is_nucleic_pair: bool) f64 {
    const min_val: f64 = if (is_nucleic_pair) 2.0 else 1.0;
    if (L_u > 27) {
        const L: f64 = @floatFromInt(L_u);
        const d0 = 1.24 * std.math.cbrt(L - 15.0) - 1.8;
        return @max(min_val, d0);
    }
    return @max(min_val, 1.0);
}

/// Exact Dunbrack `calc_d0_array(L, pair_type)` (v4, Jan 3 2026: min_value = 1.00).
pub inline fn calcD0Res(L_u: usize, is_nucleic_pair: bool) f64 {
    const min_val: f64 = if (is_nucleic_pair) 2.0 else 1.0;
    const L: f64 = @floatFromInt(@max(L_u, 26));
    return @max(min_val, 1.24 * std.math.cbrt(L - 15.0) - 1.8);
}

inline fn ptmFunc(x: f64, d0: f64) f64 {
    const r = x / d0;
    return 1.0 / (1.0 + r * r);
}

/// Compute exact Dunbrack Lab ipSAE, pDockQ, pDockQ2, and LIS from:
/// - `pae`: `[T * T]` row-major expected PAE matrix in Angstroms (`pae[i * T + j]`)
/// - `cb_coords`: `[T]` Cβ (or Cα for GLY, C3' for nucleic) coordinates in Angstroms
/// - `plddt`: `[T]` per-token pLDDT in `[0, 100]`
/// - `chain_ids`: `[T]` chain/asym identifier for each token
/// - `is_polymer`: `[T]` true for polymer tokens (protein/DNA/RNA); false for ligand/nonpolymer tokens
/// - `is_nucleic`: `[T]` true for DNA/RNA tokens (uses `d0 >= 2.0` per `ipsae.py`)
pub fn compute(
    allocator: Allocator,
    pae: []const f32,
    cb_coords: []const [3]f32,
    plddt: []const f32,
    chain_ids: []const u32,
    is_polymer: []const bool,
    is_nucleic: []const bool,
    pae_cutoff: f32,
    dist_cutoff: f32,
) !IpsaeResult {
    const T = chain_ids.len;
    if (T == 0 or pae.len < T * T or cb_coords.len < T or plddt.len < T or is_polymer.len < T or is_nucleic.len < T) {
        return .{ .allocator = allocator };
    }

    // Auto-scale [0, 1] pLDDT to [0, 100] when all finite values lie in [0, 1.05]
    var max_pl: f32 = 0.0;
    for (plddt[0..T]) |v| {
        if (std.math.isFinite(v) and v > max_pl) max_pl = v;
    }
    const auto_pl_scale: f64 = if (max_pl > 0.0 and max_pl <= 1.05) 100.0 else 1.0;

    // Collect polymer token indices (exact `ipsae.py`: skip ligand/nonpolymer tokens)
    var poly_idx: std.ArrayList(usize) = .empty;
    defer poly_idx.deinit(allocator);
    for (0..T) |i| {
        if (is_polymer[i]) try poly_idx.append(allocator, i);
    }
    const N = poly_idx.items.len;
    if (N < 2) return .{ .allocator = allocator };

    // Identify unique polymer chains in order of first appearance
    var uniq_chains: std.ArrayList(u32) = .empty;
    defer uniq_chains.deinit(allocator);
    var chain_is_nuc: std.ArrayList(bool) = .empty;
    defer chain_is_nuc.deinit(allocator);

    for (poly_idx.items) |ti| {
        const cid = chain_ids[ti];
        var found: ?usize = null;
        for (uniq_chains.items, 0..) |uc, ui| {
            if (uc == cid) {
                found = ui;
                break;
            }
        }
        if (found) |ui| {
            if (is_nucleic[ti]) chain_is_nuc.items[ui] = true;
        } else {
            try uniq_chains.append(allocator, cid);
            try chain_is_nuc.append(allocator, is_nucleic[ti]);
        }
    }

    const C = uniq_chains.items.len;
    if (C < 2) return .{ .allocator = allocator };

    // Gather compact polymer-only arrays [N] and chain membership [N] -> 0..C-1
    const c_of = try allocator.alloc(u32, N);
    defer allocator.free(c_of);
    const chain_len = try allocator.alloc(usize, C);
    defer allocator.free(chain_len);
    @memset(chain_len, 0);

    for (poly_idx.items, 0..) |ti, i| {
        const cid = chain_ids[ti];
        for (uniq_chains.items, 0..) |uc, ui| {
            if (uc == cid) {
                c_of[i] = @intCast(ui);
                chain_len[ui] += 1;
                break;
            }
        }
    }

    const dist_cut_sq: f64 = @as(f64, dist_cutoff) * @as(f64, dist_cutoff);
    const pdockq_cut_sq: f64 = 64.0; // 8.0^2

    var pairs_out: std.ArrayList(ChainPairMetrics) = .empty;
    errdefer pairs_out.deinit(allocator);

    const seen_i = try allocator.alloc(bool, N);
    defer allocator.free(seen_i);
    const seen_j = try allocator.alloc(bool, N);
    defer allocator.free(seen_j);
    const pdq_seen = try allocator.alloc(bool, N);
    defer allocator.free(pdq_seen);

    const DirStats = struct {
        iptm_d0chn: f64 = 0.0,
        ipsae_d0chn: f64 = 0.0,
        ipsae_d0dom: f64 = 0.0,
        ipsae_d0res: f64 = 0.0,
        n0dom: u32 = 0,
        n0res: u32 = 0,
        d0res: f64 = 1.0,
        pdockq: f64 = 0.0,
        pdockq2: f64 = 0.0,
        lis: f64 = 0.0,
        valid_pairs: u32 = 0,
        dist_valid_pairs: u32 = 0,
    };

    const computeDir = struct {
        fn run(
            ca: usize,
            cb: usize,
            is_nuc_pair: bool,
            pidx: []const usize,
            cof: []const u32,
            clen: []const usize,
            pae_m: []const f32,
            T_full: usize,
            coords: []const [3]f32,
            pl: []const f32,
            pae_cut: f32,
            d_cut_sq: f64,
            pdq_cut_sq: f64,
            auto_pl_scale_p: f64,
            s_i: []bool,
            s_j: []bool,
            s_pdq: []bool,
        ) DirStats {
            const N_p = pidx.len;
            var out: DirStats = .{};

            const n0_chn = clen[ca] + clen[cb];
            const d0_chn = calcD0(n0_chn, is_nuc_pair);

            @memset(s_i, false);
            @memset(s_j, false);
            @memset(s_pdq, false);

            var pdq_pairs: usize = 0;
            var pdq2_sum: f64 = 0.0;
            var lis_sum: f64 = 0.0;
            var lis_cnt: usize = 0;

            var max_iptm_chn: f64 = 0.0;
            var max_ipsae_chn: f64 = 0.0;

            // Pass 1: pDockQ, pDockQ2, LIS, ipTM_d0chn, ipSAE_d0chn, and n0dom unique interface sets
            for (0..N_p) |i| {
                if (cof[i] != ca) continue;
                const ti = pidx[i];
                const ci = coords[ti];
                const row_base = ti * T_full;

                var sum_ptm_all: f64 = 0.0;
                var cnt_all: usize = 0;
                var sum_ptm_cut: f64 = 0.0;
                var cnt_cut: usize = 0;

                for (0..N_p) |j| {
                    if (cof[j] != cb) continue;
                    const tj = pidx[j];
                    const pval: f64 = pae_m[row_base + tj];
                    if (!std.math.isFinite(pval)) continue;

                    // LIS (< 12 A)
                    if (pval < 12.0) {
                        lis_sum += (12.0 - pval) / 12.0;
                        lis_cnt += 1;
                    }

                    // Distance for pDockQ / pDockQ2 / dist_valid_pairs
                    const cj = coords[tj];
                    const dx = @as(f64, ci[0]) - @as(f64, cj[0]);
                    const dy = @as(f64, ci[1]) - @as(f64, cj[1]);
                    const dz = @as(f64, ci[2]) - @as(f64, cj[2]);
                    const d2 = dx * dx + dy * dy + dz * dz;

                    if (d2 <= pdq_cut_sq) {
                        pdq_pairs += 1;
                        s_pdq[i] = true;
                        s_pdq[j] = true;
                        pdq2_sum += ptmFunc(pval, 10.0);
                    }

                    const tm_chn = ptmFunc(pval, d0_chn);
                    sum_ptm_all += tm_chn;
                    cnt_all += 1;

                    if (pval < pae_cut) {
                        sum_ptm_cut += tm_chn;
                        cnt_cut += 1;
                        out.valid_pairs += 1;
                        s_i[i] = true;
                        s_j[j] = true;
                        if (d2 < d_cut_sq) out.dist_valid_pairs += 1;
                    }
                }

                if (cnt_all > 0) {
                    const v = sum_ptm_all / @as(f64, @floatFromInt(cnt_all));
                    if (v > max_iptm_chn) max_iptm_chn = v;
                }
                if (cnt_cut > 0) {
                    const v = sum_ptm_cut / @as(f64, @floatFromInt(cnt_cut));
                    if (v > max_ipsae_chn) max_ipsae_chn = v;
                }
            }

            out.iptm_d0chn = max_iptm_chn;
            out.ipsae_d0chn = max_ipsae_chn;
            out.lis = if (lis_cnt > 0) lis_sum / @as(f64, @floatFromInt(lis_cnt)) else 0.0;

            if (pdq_pairs > 0) {
                var pl_sum: f64 = 0.0;
                var pl_cnt: usize = 0;
                for (0..N_p) |k| {
                    if (s_pdq[k]) {
                        pl_sum += @as(f64, pl[pidx[k]]) * auto_pl_scale_p;
                        pl_cnt += 1;
                    }
                }
                const mean_pl = pl_sum / @as(f64, @floatFromInt(@max(pl_cnt, 1)));
                const x1 = mean_pl * @log10(@as(f64, @floatFromInt(pdq_pairs)));
                out.pdockq = 0.724 / (1.0 + @exp(-0.052 * (x1 - 152.611))) + 0.018;

                const mean_ptm = pdq2_sum / @as(f64, @floatFromInt(pdq_pairs));
                const x2 = mean_pl * mean_ptm;
                out.pdockq2 = 1.31 / (1.0 + @exp(-0.075 * (x2 - 84.733))) + 0.005;
            }

            // Pass 2: n0dom, ipSAE_d0dom, and ipSAE (d0res)
            var n_dom1: usize = 0;
            var n_dom2: usize = 0;
            for (0..N_p) |k| {
                if (s_i[k]) n_dom1 += 1;
                if (s_j[k]) n_dom2 += 1;
            }
            const n0_dom = n_dom1 + n_dom2;
            const d0_dom = calcD0(n0_dom, is_nuc_pair);
            out.n0dom = @intCast(n0_dom);

            var max_ipsae_dom: f64 = 0.0;
            var max_ipsae_res: f64 = 0.0;
            var best_n0res: usize = 0;
            var best_d0res: f64 = calcD0Res(0, is_nuc_pair);

            for (0..N_p) |i| {
                if (cof[i] != ca) continue;
                const ti = pidx[i];
                const row_base = ti * T_full;

                var n0_res_i: usize = 0;
                var sum_dom: f64 = 0.0;
                for (0..N_p) |j| {
                    if (cof[j] != cb) continue;
                    const pval: f64 = pae_m[row_base + pidx[j]];
                    if (!std.math.isFinite(pval)) continue;
                    if (pval < pae_cut) {
                        n0_res_i += 1;
                        sum_dom += ptmFunc(pval, d0_dom);
                    }
                }
                if (n0_res_i == 0) continue;

                const v_dom = sum_dom / @as(f64, @floatFromInt(n0_res_i));
                if (v_dom > max_ipsae_dom) max_ipsae_dom = v_dom;

                const d0_res_i = calcD0Res(n0_res_i, is_nuc_pair);
                var sum_res: f64 = 0.0;
                for (0..N_p) |j| {
                    if (cof[j] != cb) continue;
                    const pval: f64 = pae_m[row_base + pidx[j]];
                    if (!std.math.isFinite(pval)) continue;
                    if (pval < pae_cut) {
                        sum_res += ptmFunc(pval, d0_res_i);
                    }
                }
                const v_res = sum_res / @as(f64, @floatFromInt(n0_res_i));
                if (v_res > max_ipsae_res) {
                    max_ipsae_res = v_res;
                    best_n0res = n0_res_i;
                    best_d0res = d0_res_i;
                }
            }

            out.ipsae_d0dom = max_ipsae_dom;
            out.ipsae_d0res = max_ipsae_res;
            out.n0res = @intCast(best_n0res);
            out.d0res = best_d0res;
            return out;
        }
    }.run;

    var res = IpsaeResult{ .allocator = allocator };
    for (0..C) |a| {
        for (a + 1..C) |b| {
            const is_nuc_pair = chain_is_nuc.items[a] or chain_is_nuc.items[b];
            const ab = computeDir(a, b, is_nuc_pair, poly_idx.items, c_of, chain_len, pae, T, cb_coords, plddt, pae_cutoff, dist_cut_sq, pdockq_cut_sq, auto_pl_scale, seen_i, seen_j, pdq_seen);
            const ba = computeDir(b, a, is_nuc_pair, poly_idx.items, c_of, chain_len, pae, T, cb_coords, plddt, pae_cutoff, dist_cut_sq, pdockq_cut_sq, auto_pl_scale, seen_i, seen_j, pdq_seen);

            const ab_wins = ab.ipsae_d0res >= ba.ipsae_d0res;
            const pm = ChainPairMetrics{
                .chain_a = uniq_chains.items[a],
                .chain_b = uniq_chains.items[b],
                .ipsae = @floatCast(@max(ab.ipsae_d0res, ba.ipsae_d0res)),
                .ipsae_ab = @floatCast(ab.ipsae_d0res),
                .ipsae_ba = @floatCast(ba.ipsae_d0res),
                .nres1 = @intCast(chain_len[a]),
                .nres2 = @intCast(chain_len[b]),
                .ipsae_d0dom = @floatCast(@max(ab.ipsae_d0dom, ba.ipsae_d0dom)),
                .ipsae_d0chn = @floatCast(@max(ab.ipsae_d0chn, ba.ipsae_d0chn)),
                .iptm_d0chn = @floatCast(@max(ab.iptm_d0chn, ba.iptm_d0chn)),
                .pdockq = @floatCast(@max(ab.pdockq, ba.pdockq)),
                .pdockq2 = @floatCast(@max(ab.pdockq2, ba.pdockq2)),
                .lis = @floatCast(0.5 * (ab.lis + ba.lis)),
                .lis_max = @floatCast(@max(ab.lis, ba.lis)),
                .n0chn = @intCast(chain_len[a] + chain_len[b]),
                .n0dom = if (ab.ipsae_d0dom >= ba.ipsae_d0dom) ab.n0dom else ba.n0dom,
                .n0res = if (ab_wins) ab.n0res else ba.n0res,
                .d0res = @floatCast(if (ab_wins) ab.d0res else ba.d0res),
                .valid_pairs = ab.valid_pairs + ba.valid_pairs,
                .dist_valid_pairs = ab.dist_valid_pairs + ba.dist_valid_pairs,
            };
            try pairs_out.append(allocator, pm);

            if (pm.ipsae > res.ipsae) res.ipsae = pm.ipsae;
            if (pm.ipsae_d0dom > res.ipsae_d0dom) res.ipsae_d0dom = pm.ipsae_d0dom;
            if (pm.ipsae_d0chn > res.ipsae_d0chn) res.ipsae_d0chn = pm.ipsae_d0chn;
            if (pm.iptm_d0chn > res.iptm_d0chn) res.iptm_d0chn = pm.iptm_d0chn;
            if (pm.pdockq > res.pdockq) res.pdockq = pm.pdockq;
            if (pm.pdockq2 > res.pdockq2) res.pdockq2 = pm.pdockq2;
            if (pm.lis > res.lis) res.lis = pm.lis;
        }
    }

    res.pairs = try pairs_out.toOwnedSlice(allocator);
    return res;
}

fn isNucleicCompId(comp: []const u8) bool {
    return std.mem.eql(u8, comp, "DA") or std.mem.eql(u8, comp, "DC") or
        std.mem.eql(u8, comp, "DG") or std.mem.eql(u8, comp, "DT") or
        std.mem.eql(u8, comp, "A") or std.mem.eql(u8, comp, "C") or
        std.mem.eql(u8, comp, "G") or std.mem.eql(u8, comp, "U");
}

/// Convenience helper computing ipSAE/pDockQ/pDockQ2/LIS directly from atom records,
/// per-token representative atom indices (Cβ / GLY-Cα / C3'), predicted coords, and per-atom pLDDT.
pub fn computeFromAtoms(
    allocator: Allocator,
    pae: []const f32,
    atoms: []const boltz2.AtomRecord,
    rep_atom_idx: []const u32,
    coords: []const f32,
    plddt_atom: []const f32,
    plddt_scale: f32,
    asym_id: []const u32,
) !IpsaeResult {
    const T = asym_id.len;
    if (T < 2 or pae.len < T * T) return .{ .allocator = allocator };
    const cb_coords = try allocator.alloc([3]f32, T);
    defer allocator.free(cb_coords);
    const plddt_tok = try allocator.alloc(f32, T);
    defer allocator.free(plddt_tok);
    const is_poly = try allocator.alloc(bool, T);
    defer allocator.free(is_poly);
    const is_nuc = try allocator.alloc(bool, T);
    defer allocator.free(is_nuc);

    for (0..T) |i| {
        var ai: usize = rep_atom_idx[i];
        if (ai >= atoms.len) return error.IndexOutOfBounds;
        // Per DunbrackLab/IPSAE: use C3' as representative atom for nucleic acid residues
        const is_n = (!atoms[ai].is_het) and isNucleicCompId(atoms[ai].compId());
        if (is_n) {
            const target_res = atoms[ai].resseq;
            const target_ch = atoms[ai].chain_id;
            var j = ai;
            while (j > 0 and atoms[j - 1].chain_id == target_ch and atoms[j - 1].resseq == target_res) : (j -= 1) {}
            while (j < atoms.len and atoms[j].chain_id == target_ch and atoms[j].resseq == target_res) : (j += 1) {
                if (std.mem.eql(u8, atoms[j].atomName(), "C3'")) {
                    ai = j;
                    break;
                }
            }
        }
        cb_coords[i] = .{ coords[ai * 3 + 0], coords[ai * 3 + 1], coords[ai * 3 + 2] };
        plddt_tok[i] = plddt_atom[ai] * plddt_scale;
        is_poly[i] = !atoms[ai].is_het;
        is_nuc[i] = is_n;
    }
    return compute(allocator, pae, cb_coords, plddt_tok, asym_id, is_poly, is_nuc, default_pae_cutoff, default_dist_cutoff);
}

test "ipSAE matches exact DunbrackLab/IPSAE formulas on synthetic dimer" {
    const allocator = std.testing.allocator;
    // 2 chains of 40 residues each; first 20 residues of chain 0 and chain 1 form a tight interface
    // with PAE = 2.0 A and Cβ distance = 6.0 A; remaining residues have PAE = 25.0 A and far distance.
    const T: usize = 80;
    var pae: [T * T]f32 = undefined;
    var coords: [T][3]f32 = undefined;
    var plddt: [T]f32 = undefined;
    var cids: [T]u32 = undefined;
    var is_poly: [T]bool = undefined;
    var is_nuc: [T]bool = undefined;

    for (0..T) |i| {
        cids[i] = if (i < 40) 0 else 1;
        is_poly[i] = true;
        is_nuc[i] = false;
        plddt[i] = 90.0;
        const local = i % 40;
        if (local < 20) {
            coords[i] = .{ @floatFromInt(local), if (i < 40) 0.0 else 6.0, 0.0 };
        } else {
            coords[i] = .{ 100.0 + @as(f32, @floatFromInt(local)), if (i < 40) 0.0 else 50.0, 0.0 };
        }
    }
    for (0..T) |i| {
        for (0..T) |j| {
            const li = i % 40;
            const lj = j % 40;
            pae[i * T + j] = if (cids[i] == cids[j]) 1.0 else if (li < 20 and lj < 20) 2.0 else 25.0;
        }
    }

    var res = try compute(allocator, &pae, &coords, &plddt, &cids, &is_poly, &is_nuc, 10.0, 15.0);
    defer res.deinit();

    // Hand-computed exact Dunbrack values:
    // n0res = 20 -> L = max(26, 20) = 26 -> d0_res = max(1.0, 1.24*cbrt(11)-1.8) = 0.9577 -> clamped to 1.0!
    // Wait: ptm(2.0, 1.0) = 1 / (1 + 4) = 0.20!
    const exp_d0res = calcD0Res(20, false);
    const exp_ipsae = ptmFunc(2.0, exp_d0res);
    // n0dom = 20 + 20 = 40 -> d0_dom = 1.24 * cbrt(25) - 1.8 = 1.82578 -> ptm(2.0, d0_dom)
    const exp_d0dom = calcD0(40, false);
    const exp_ipsae_dom = ptmFunc(2.0, exp_d0dom);
    // LIS: all 20*20 = 400 pairs have PAE=2.0 < 12.0 -> (12 - 2)/12 = 0.833333
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(exp_ipsae)), res.ipsae, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(exp_ipsae_dom)), res.ipsae_d0dom, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0 / 12.0), res.lis, 1e-5);
    try std.testing.expect(res.pdockq > 0.5);
    try std.testing.expect(res.pdockq2 > 0.5);
    try std.testing.expectEqual(@as(usize, 1), res.pairs.len);
    try std.testing.expectEqual(@as(u32, 40), res.pairs[0].n0dom);
    try std.testing.expectEqual(@as(u32, 20), res.pairs[0].n0res);
}
