//! Multi-Model Cross-Execution & Structural Consensus Ranking Engine (`--model af3,boltz2,...`).
//!
//! Runs the exact same unified input specification across multiple independent folding models,
//! extracts canonical backbone representative coordinates (`CA` for proteins, `C1'` for DNA/RNA),
//! computes the full all-vs-all pairwise Kabsch RMSD and Zhang–Skolnick TM-score matrix in pure
//! Zig, and ranks models by a composite self-confidence + inter-model structural consensus score.

const std = @import("std");
const Allocator = std.mem.Allocator;
const boltz2 = @import("boltz2.zig");

pub const ModelOutcome = struct {
    model_name: []const u8,
    structure_path: []const u8 = "",
    ok: bool = true,
    err_msg: []const u8 = "",
    n_chains: u32 = 0,
    n_atoms: u32 = 0,
    mean_plddt: f32 = 0.0,
    ptm: f32 = 0.0,
    iptm: f32 = 0.0,
    ipsae: f32 = 0.0,
    pdockq2: f32 = 0.0,
    lis: f32 = 0.0,
    has_pb: bool = false,
    pb_valid: bool = false,
    pb_passed: u32 = 0,
    has_affinity: bool = false,
    affinity_pred_value: f32 = 0.0,
    affinity_prob_binary: f32 = 0.0,
    ic50_uM: f64 = 0.0,
    delta_g_kcal_mol: f64 = 0.0,
    elapsed_s: f64 = 0.0,

    // Extracted representative backbone coordinates (CA / C1') for structural consensus
    rep_coords: [][3]f64 = &.{},

    // Populated by `computeConsensus`
    consensus_tm: f64 = 0.0,
    consensus_rmsd: f64 = 0.0,
    self_score: f64 = 0.0,
    consensus_score: f64 = 0.0,

    pub fn deinit(self: *ModelOutcome, allocator: Allocator) void {
        if (self.rep_coords.len > 0) allocator.free(self.rep_coords);
        if (self.structure_path.len > 0) allocator.free(self.structure_path);
        if (self.err_msg.len > 0) allocator.free(self.err_msg);
        self.* = undefined;
    }
};

/// Extract canonical polymer backbone representative points (`CA` for protein, `C1'` for DNA/RNA)
/// from flat `(AtomRecord[], coords[N*3])` arrays.
pub fn extractRepCoords(
    allocator: Allocator,
    atoms: []const boltz2.AtomRecord,
    coords: []const f32,
) ![][3]f64 {
    var pts: std.ArrayList([3]f64) = .empty;
    errdefer pts.deinit(allocator);
    for (atoms, 0..) |a, i| {
        if (a.is_het) continue;
        const nm = a.atomName();
        if (std.mem.eql(u8, nm, "CA") or std.mem.eql(u8, nm, "C1'")) {
            try pts.append(allocator, .{
                @floatCast(coords[i * 3 + 0]),
                @floatCast(coords[i * 3 + 1]),
                @floatCast(coords[i * 3 + 2]),
            });
        }
    }
    return pts.toOwnedSlice(allocator);
}

// ============================================================================
// Pure-Zig 3x3 Jacobi SVD Kabsch Superposition & Zhang–Skolnick TM-score
// ============================================================================

fn mat3Mul(a: [3][3]f64, b: [3][3]f64) [3][3]f64 {
    var c: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..3) |i| {
        for (0..3) |j| {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    return c;
}

fn mat3Det(m: [3][3]f64) f64 {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
        m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
        m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

/// Jacobi eigendecomposition of symmetric 3x3 matrix `A` -> eigenvalues `d`, eigenvectors as columns of `V`.
fn jacobiSym3(a_in: [3][3]f64) struct { d: [3]f64, v: [3][3]f64 } {
    var a = a_in;
    var v: [3][3]f64 = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    for (0..40) |_| {
        // Pick largest off-diagonal
        var p: usize = 0;
        var q: usize = 1;
        var best = @abs(a[0][1]);
        if (@abs(a[0][2]) > best) {
            best = @abs(a[0][2]);
            p = 0;
            q = 2;
        }
        if (@abs(a[1][2]) > best) {
            best = @abs(a[1][2]);
            p = 1;
            q = 2;
        }
        if (best < 1e-14) break;

        const diff = a[q][q] - a[p][p];
        const t = if (@abs(a[p][q]) < 1e-30 * @abs(diff))
            a[p][q] / diff
        else blk: {
            const phi = diff / (2.0 * a[p][q]);
            const t_val = 1.0 / (@abs(phi) + @sqrt(phi * phi + 1.0));
            break :blk if (phi < 0.0) -t_val else t_val;
        };
        const c = 1.0 / @sqrt(1.0 + t * t);
        const s = t * c;
        const tau = s / (1.0 + c);

        const apq = a[p][q];
        a[p][p] -= t * apq;
        a[q][q] += t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for (0..3) |r| {
            if (r == p or r == q) continue;
            const arp = a[r][p];
            const arq = a[r][q];
            a[r][p] = arp - s * (arq + tau * arp);
            a[p][r] = a[r][p];
            a[r][q] = arq + s * (arp - tau * arq);
            a[q][r] = a[r][q];
        }
        for (0..3) |r| {
            const vrp = v[r][p];
            const vrq = v[r][q];
            v[r][p] = vrp - s * (vrq + tau * vrp);
            v[r][q] = vrq + s * (vrp - tau * vrq);
        }
    }
    return .{ .d = .{ a[0][0], a[1][1], a[2][2] }, .v = v };
}

/// Weighted Kabsch superposition finding proper rotation `R` (`det(R) = +1`) and centroids `mu_p`, `mu_q`
/// minimizing `sum_i w_i || R (P_i - mu_p) - (Q_i - mu_q) ||^2`.
fn weightedKabsch(
    p: []const [3]f64,
    q: []const [3]f64,
    weights: ?[]const f64,
) struct { rot: [3][3]f64, mu_p: [3]f64, mu_q: [3]f64 } {
    const n = @min(p.len, q.len);
    if (n == 0) {
        return .{
            .rot = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
            .mu_p = .{ 0, 0, 0 },
            .mu_q = .{ 0, 0, 0 },
        };
    }

    var wsum: f64 = 0.0;
    var mu_p: [3]f64 = .{ 0, 0, 0 };
    var mu_q: [3]f64 = .{ 0, 0, 0 };
    for (0..n) |i| {
        const w = if (weights) |ws| ws[i] else 1.0;
        wsum += w;
        for (0..3) |k| {
            mu_p[k] += w * p[i][k];
            mu_q[k] += w * q[i][k];
        }
    }
    if (wsum <= 1e-12) {
        return .{
            .rot = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
            .mu_p = .{ 0, 0, 0 },
            .mu_q = .{ 0, 0, 0 },
        };
    }
    for (0..3) |k| {
        mu_p[k] /= wsum;
        mu_q[k] /= wsum;
    }

    // Cross-covariance H = sum_i w_i * (q_i - mu_q) * (p_i - mu_p)^T (so R aligns p -> q)
    var h: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..n) |i| {
        const w = if (weights) |ws| ws[i] else 1.0;
        const dp = [3]f64{ p[i][0] - mu_p[0], p[i][1] - mu_p[1], p[i][2] - mu_p[2] };
        const dq = [3]f64{ q[i][0] - mu_q[0], q[i][1] - mu_q[1], q[i][2] - mu_q[2] };
        for (0..3) |r| {
            for (0..3) |c| h[r][c] += w * dq[r] * dp[c];
        }
    }

    // Compute SVD H = U S V^T via eigendecomposition of H^T H = V S^2 V^T
    var hth: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..3) |r| {
        for (0..3) |c| {
            hth[r][c] = h[0][r] * h[0][c] + h[1][r] * h[1][c] + h[2][r] * h[2][c];
        }
    }
    const eig = jacobiSym3(hth);

    // Sort eigenvalues descending
    var ord = [3]usize{ 0, 1, 2 };
    if (eig.d[ord[1]] > eig.d[ord[0]]) std.mem.swap(usize, &ord[0], &ord[1]);
    if (eig.d[ord[2]] > eig.d[ord[1]]) std.mem.swap(usize, &ord[1], &ord[2]);
    if (eig.d[ord[1]] > eig.d[ord[0]]) std.mem.swap(usize, &ord[0], &ord[1]);

    var v_mat: [3][3]f64 = undefined;
    var s_vals: [3]f64 = undefined;
    for (0..3) |col| {
        const idx = ord[col];
        s_vals[col] = @sqrt(@max(eig.d[idx], 0.0));
        for (0..3) |r| v_mat[r][col] = eig.v[r][idx];
    }
    // Ensure right-handed V
    if (mat3Det(v_mat) < 0.0) {
        for (0..3) |r| v_mat[r][2] = -v_mat[r][2];
    }

    // U[:, col] = H * V[:, col] / s[col] for col = 0, 1; U[:, 2] = U[:, 0] x U[:, 1] (proper rotation!)
    var u_mat: [3][3]f64 = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    for (0..2) |col| {
        if (s_vals[col] > 1e-10) {
            var vec: [3]f64 = .{ 0, 0, 0 };
            for (0..3) |r| {
                vec[r] = h[r][0] * v_mat[0][col] + h[r][1] * v_mat[1][col] + h[r][2] * v_mat[2][col];
            }
            const norm = @sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]);
            if (norm > 1e-12) {
                for (0..3) |r| u_mat[r][col] = vec[r] / norm;
            }
        }
    }
    // Gram-Schmidt orthogonalize u1 against u0
    const dot01 = u_mat[0][0] * u_mat[0][1] + u_mat[1][0] * u_mat[1][1] + u_mat[2][0] * u_mat[2][1];
    for (0..3) |r| u_mat[r][1] -= dot01 * u_mat[r][0];
    const n1 = @sqrt(u_mat[0][1] * u_mat[0][1] + u_mat[1][1] * u_mat[1][1] + u_mat[2][1] * u_mat[2][1]);
    if (n1 > 1e-12) {
        for (0..3) |r| u_mat[r][1] /= n1;
    } else {
        // Fallback orthogonal vector
        const ref: [3]f64 = if (@abs(u_mat[0][0]) < 0.9) .{ 1, 0, 0 } else .{ 0, 1, 0 };
        const cr = [3]f64{
            u_mat[1][0] * ref[2] - u_mat[2][0] * ref[1],
            u_mat[2][0] * ref[0] - u_mat[0][0] * ref[2],
            u_mat[0][0] * ref[1] - u_mat[1][0] * ref[0],
        };
        const cn = @sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
        for (0..3) |r| u_mat[r][1] = cr[r] / cn;
    }
    // u2 = u0 x u1 (guarantees det(U) = +1 and det(U V^T) = +1!)
    u_mat[0][2] = u_mat[1][0] * u_mat[2][1] - u_mat[2][0] * u_mat[1][1];
    u_mat[1][2] = u_mat[2][0] * u_mat[0][1] - u_mat[0][0] * u_mat[2][1];
    u_mat[2][2] = u_mat[0][0] * u_mat[1][1] - u_mat[1][0] * u_mat[0][1];

    var vt: [3][3]f64 = undefined;
    for (0..3) |r| {
        for (0..3) |c| vt[r][c] = v_mat[c][r];
    }
    return .{ .rot = mat3Mul(u_mat, vt), .mu_p = mu_p, .mu_q = mu_q };
}

pub const PairComparison = struct {
    rmsd: f64,
    tm_score: f64,
};

/// Compute Kabsch Cα RMSD and iteratively refined Zhang–Skolnick TM-score between two equal-length
/// representative coordinate arrays.
pub fn compareCoords(allocator: Allocator, p: []const [3]f64, q: []const [3]f64) !PairComparison {
    const n = @min(p.len, q.len);
    if (n == 0) return .{ .rmsd = 0.0, .tm_score = 0.0 };

    const nf: f64 = @floatFromInt(n);
    const d0: f64 = if (n > 15) @max(0.5, 1.24 * std.math.cbrt(nf - 15.0) - 1.8) else 0.5;
    const inv_d0_sq: f64 = 1.0 / (d0 * d0);

    // 1. Unweighted Kabsch -> exact RMSD + initial TM-score
    const fit0 = weightedKabsch(p[0..n], q[0..n], null);
    var sum_sq: f64 = 0.0;
    var best_tm: f64 = 0.0;
    const weights = try allocator.alloc(f64, n);
    defer allocator.free(weights);

    for (0..n) |i| {
        const dp = [3]f64{ p[i][0] - fit0.mu_p[0], p[i][1] - fit0.mu_p[1], p[i][2] - fit0.mu_p[2] };
        const rx = fit0.rot[0][0] * dp[0] + fit0.rot[0][1] * dp[1] + fit0.rot[0][2] * dp[2] + fit0.mu_q[0];
        const ry = fit0.rot[1][0] * dp[0] + fit0.rot[1][1] * dp[1] + fit0.rot[1][2] * dp[2] + fit0.mu_q[1];
        const rz = fit0.rot[2][0] * dp[0] + fit0.rot[2][1] * dp[1] + fit0.rot[2][2] * dp[2] + fit0.mu_q[2];
        const dx = rx - q[i][0];
        const dy = ry - q[i][1];
        const dz = rz - q[i][2];
        const d2 = dx * dx + dy * dy + dz * dz;
        sum_sq += d2;
        const w = 1.0 / (1.0 + d2 * inv_d0_sq);
        best_tm += w;
        weights[i] = w * w;
    }
    const rmsd = @sqrt(sum_sq / nf);
    best_tm /= nf;

    // 2. 4 iterations of TM-weighted Kabsch refinement (robust to flexible termini/loops!)
    for (0..4) |_| {
        const fit = weightedKabsch(p[0..n], q[0..n], weights);
        var tm: f64 = 0.0;
        for (0..n) |i| {
            const dp = [3]f64{ p[i][0] - fit.mu_p[0], p[i][1] - fit.mu_p[1], p[i][2] - fit.mu_p[2] };
            const rx = fit.rot[0][0] * dp[0] + fit.rot[0][1] * dp[1] + fit.rot[0][2] * dp[2] + fit.mu_q[0];
            const ry = fit.rot[1][0] * dp[0] + fit.rot[1][1] * dp[1] + fit.rot[1][2] * dp[2] + fit.mu_q[1];
            const rz = fit.rot[2][0] * dp[0] + fit.rot[2][1] * dp[1] + fit.rot[2][2] * dp[2] + fit.mu_q[2];
            const dx = rx - q[i][0];
            const dy = ry - q[i][1];
            const dz = rz - q[i][2];
            const d2 = dx * dx + dy * dy + dz * dz;
            const w = 1.0 / (1.0 + d2 * inv_d0_sq);
            tm += w;
            weights[i] = w * w;
        }
        tm /= nf;
        if (tm > best_tm) best_tm = tm;
    }

    return .{ .rmsd = rmsd, .tm_score = best_tm };
}

pub const ConsensusReport = struct {
    allocator: Allocator,
    n_models: usize,
    rmsd_mat: []f64, // [M * M]
    tm_mat: []f64, // [M * M]
    order: []usize, // indices into `outcomes` sorted descending by `consensus_score`

    pub fn deinit(self: *ConsensusReport) void {
        self.allocator.free(self.rmsd_mat);
        self.allocator.free(self.tm_mat);
        self.allocator.free(self.order);
        self.* = undefined;
    }
};

/// Compute the pairwise RMSD/TM-score matrices, per-model consensus metrics, and composite ranking.
pub fn computeConsensus(allocator: Allocator, outcomes: []ModelOutcome) !ConsensusReport {
    const M = outcomes.len;
    const rmsd_mat = try allocator.alloc(f64, M * M);
    errdefer allocator.free(rmsd_mat);
    const tm_mat = try allocator.alloc(f64, M * M);
    errdefer allocator.free(tm_mat);
    const order = try allocator.alloc(usize, M);
    errdefer allocator.free(order);

    @memset(rmsd_mat, 0.0);
    @memset(tm_mat, 0.0);
    for (0..M) |i| {
        order[i] = i;
        if (outcomes[i].ok) tm_mat[i * M + i] = 1.0;
    }

    for (0..M) |i| {
        if (!outcomes[i].ok or outcomes[i].rep_coords.len == 0) continue;
        for (i + 1..M) |j| {
            if (!outcomes[j].ok or outcomes[j].rep_coords.len == 0) continue;
            const cmp = try compareCoords(allocator, outcomes[i].rep_coords, outcomes[j].rep_coords);
            rmsd_mat[i * M + j] = cmp.rmsd;
            rmsd_mat[j * M + i] = cmp.rmsd;
            tm_mat[i * M + j] = cmp.tm_score;
            tm_mat[j * M + i] = cmp.tm_score;
        }
    }

    for (outcomes, 0..) |*o, i| {
        if (!o.ok) {
            o.self_score = -1.0;
            o.consensus_score = -1.0;
            continue;
        }
        const self_sc: f64 = if (o.n_chains > 1 and (o.iptm > 0.0 or o.ptm > 0.0))
            0.8 * @as(f64, o.iptm) + 0.2 * @as(f64, o.ptm)
        else if (o.ptm > 0.0)
            @as(f64, o.ptm)
        else
            @as(f64, o.mean_plddt) / 100.0;
        o.self_score = self_sc;

        var peer_cnt: usize = 0;
        var tm_sum: f64 = 0.0;
        var rmsd_sum: f64 = 0.0;
        for (0..M) |j| {
            if (i == j or !outcomes[j].ok or outcomes[j].rep_coords.len == 0 or o.rep_coords.len == 0) continue;
            peer_cnt += 1;
            tm_sum += tm_mat[i * M + j];
            rmsd_sum += rmsd_mat[i * M + j];
        }
        if (peer_cnt > 0) {
            o.consensus_tm = tm_sum / @as(f64, @floatFromInt(peer_cnt));
            o.consensus_rmsd = rmsd_sum / @as(f64, @floatFromInt(peer_cnt));
            o.consensus_score = 0.55 * self_sc + 0.45 * o.consensus_tm;
        } else {
            o.consensus_tm = 1.0;
            o.consensus_rmsd = 0.0;
            o.consensus_score = self_sc;
        }
        if (o.has_pb and !o.pb_valid) {
            o.consensus_score -= 0.05;
        }
    }

    const SortCtx = struct {
        outs: []const ModelOutcome,
        pub fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            return ctx.outs[a].consensus_score > ctx.outs[b].consensus_score;
        }
    };
    std.mem.sort(usize, order, SortCtx{ .outs = outcomes }, SortCtx.lessThan);

    return .{
        .allocator = allocator,
        .n_models = M,
        .rmsd_mat = rmsd_mat,
        .tm_mat = tm_mat,
        .order = order,
    };
}

pub fn writeRankingCsv(io: std.Io, path: []const u8, outcomes: []const ModelOutcome, rep: *const ConsensusReport) !void {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    var buf: [16 * 1024]u8 = undefined;
    var fw = f.writerStreaming(io, &buf);
    const w = &fw.interface;
    try w.writeAll("rank,model,ok,consensus_score,consensus_tm,consensus_rmsd,self_score,mean_plddt,ptm,iptm,ipsae,pdockq2,lis,pb_passed,affinity_val,affinity_prob,ic50_uM,delta_g_kcal_mol,elapsed_s,structure_path\n");
    for (rep.order, 0..) |idx, rank| {
        const o = outcomes[idx];
        try w.print(
            "{d},{s},{any},{d:.5},{d:.5},{d:.4},{d:.5},{d:.2},{d:.5},{d:.5},{d:.5},{d:.5},{d:.5},{d},{d:.5},{d:.5},{d:.5},{d:.3},{d:.3},{s}\n",
            .{
                rank + 1,
                o.model_name,
                o.ok,
                o.consensus_score,
                o.consensus_tm,
                o.consensus_rmsd,
                o.self_score,
                o.mean_plddt,
                o.ptm,
                o.iptm,
                o.ipsae,
                o.pdockq2,
                o.lis,
                o.pb_passed,
                o.affinity_pred_value,
                o.affinity_prob_binary,
                o.ic50_uM,
                o.delta_g_kcal_mol,
                o.elapsed_s,
                o.structure_path,
            },
        );
    }
    try w.flush();
}

pub fn writeSummaryJson(
    io: std.Io,
    path: []const u8,
    outcomes: []const ModelOutcome,
    rep: *const ConsensusReport,
    total_s: f64,
) !void {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    var buf: [32 * 1024]u8 = undefined;
    var fw = f.writerStreaming(io, &buf);
    const w = &fw.interface;
    const M = outcomes.len;

    try w.print("{{\n  \"mode\": \"multi_model_consensus\",\n  \"n_models\": {d},\n  \"elapsed_s\": {d:.3},\n  \"ranking\": [\n", .{ M, total_s });
    for (rep.order, 0..) |idx, rank| {
        const o = outcomes[idx];
        const comma: []const u8 = if (rank + 1 < M) "," else "";
        try w.print(
            "    {{\"rank\": {d}, \"model\": \"{s}\", \"ok\": {any}, \"consensus_score\": {d:.5}, \"consensus_tm\": {d:.5}, \"consensus_rmsd\": {d:.4}, \"self_score\": {d:.5}, \"mean_plddt\": {d:.2}, \"ptm\": {d:.5}, \"iptm\": {d:.5}, \"ipsae\": {d:.5}, \"pdockq2\": {d:.5}, \"lis\": {d:.5}, \"pb_valid\": {any}, \"pb_passed\": {d}, \"has_affinity\": {any}, \"affinity_pred_value\": {d:.5}, \"affinity_prob_binary\": {d:.5}, \"delta_g_kcal_mol\": {d:.3}, \"elapsed_s\": {d:.3}, \"structure_path\": \"{s}\"}}{s}\n",
            .{
                rank + 1,
                o.model_name,
                o.ok,
                o.consensus_score,
                o.consensus_tm,
                o.consensus_rmsd,
                o.self_score,
                o.mean_plddt,
                o.ptm,
                o.iptm,
                o.ipsae,
                o.pdockq2,
                o.lis,
                o.pb_valid,
                o.pb_passed,
                o.has_affinity,
                o.affinity_pred_value,
                o.affinity_prob_binary,
                o.delta_g_kcal_mol,
                o.elapsed_s,
                o.structure_path,
                comma,
            },
        );
    }
    try w.writeAll("  ],\n  \"pairwise_tm_score\": {\n");
    for (0..M) |i| {
        try w.print("    \"{s}\": [", .{outcomes[i].model_name});
        for (0..M) |j| {
            const c: []const u8 = if (j + 1 < M) ", " else "";
            try w.print("{d:.4}{s}", .{ rep.tm_mat[i * M + j], c });
        }
        const lc: []const u8 = if (i + 1 < M) "," else "";
        try w.print("]{s}\n", .{lc});
    }
    try w.writeAll("  },\n  \"pairwise_rmsd_A\": {\n");
    for (0..M) |i| {
        try w.print("    \"{s}\": [", .{outcomes[i].model_name});
        for (0..M) |j| {
            const c: []const u8 = if (j + 1 < M) ", " else "";
            try w.print("{d:.3}{s}", .{ rep.rmsd_mat[i * M + j], c });
        }
        const lc: []const u8 = if (i + 1 < M) "," else "";
        try w.print("]{s}\n", .{lc});
    }
    try w.writeAll("  }\n}\n");
    try w.flush();
}

pub fn printSummaryTable(outcomes: []const ModelOutcome, rep: *const ConsensusReport) void {
    const M = outcomes.len;
    std.debug.print("\n[ensemble] Multi-Model Consensus Ranking ({d} models):\n", .{M});
    std.debug.print("  Rank | Model       | ConsScore | ConsTM | ConsRMSD | pLDDT |  pTM   |  ipTM  | ipSAE  | Time\n", .{});
    std.debug.print("  -----+-------------+-----------+--------+----------+-------+--------+--------+--------+-------\n", .{});
    for (rep.order, 0..) |idx, rank| {
        const o = outcomes[idx];
        if (!o.ok) {
            std.debug.print("   #{d: >2} | {s: <11} | FAILED ({s})\n", .{ rank + 1, o.model_name, o.err_msg });
            continue;
        }
        std.debug.print(
            "   #{d: >2} | {s: <11} |  {d:.4}   | {d:.4} | {d: >6.2} A | {d: >5.1} | {d:.4} | {d:.4} | {d:.4} | {d: >4.2}s\n",
            .{ rank + 1, o.model_name, o.consensus_score, o.consensus_tm, o.consensus_rmsd, o.mean_plddt, o.ptm, o.iptm, o.ipsae, o.elapsed_s },
        );
    }

    if (M >= 2) {
        std.debug.print("\n[ensemble] Pairwise TM-score (upper) / Cα RMSD Å (lower):\n", .{});
        std.debug.print("  {s: <11}", .{""});
        for (outcomes) |o| std.debug.print(" {s: >9}", .{o.model_name});
        std.debug.print("\n", .{});
        for (0..M) |i| {
            std.debug.print("  {s: <11}", .{outcomes[i].model_name});
            for (0..M) |j| {
                if (i == j) {
                    std.debug.print("       ---", .{});
                } else if (j > i) {
                    std.debug.print("    {d:.4}", .{rep.tm_mat[i * M + j]});
                } else {
                    std.debug.print("  {d: >6.2}A", .{rep.rmsd_mat[i * M + j]});
                }
            }
            std.debug.print("\n", .{});
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

test "Kabsch RMSD and TM-score are SE(3) invariant and consensus ranks tight cluster first" {
    const alloc = std.testing.allocator;
    // Generate a 24-residue alpha-helix
    var helix: [24][3]f64 = undefined;
    for (0..24) |i| {
        const theta = @as(f64, @floatFromInt(i)) * 1.745329; // 100 deg
        helix[i] = .{ 2.3 * @cos(theta), 2.3 * @sin(theta), @as(f64, @floatFromInt(i)) * 1.5 };
    }
    // Apply an arbitrary proper 3D rotation + translation to model B
    var rot_helix: [24][3]f64 = undefined;
    const c = @cos(1.1);
    const s = @sin(1.1);
    for (0..24) |i| {
        const x = helix[i][0];
        const y = helix[i][1];
        const z = helix[i][2];
        rot_helix[i] = .{ c * x - s * z + 15.0, y - 7.3, s * x + c * z + 4.2 };
    }
    // Outlier model C (extended straight line)
    var line: [24][3]f64 = undefined;
    for (0..24) |i| line[i] = .{ @as(f64, @floatFromInt(i)) * 3.8, 0.0, 0.0 };

    const cmp_ab = try compareCoords(alloc, &helix, &rot_helix);
    try std.testing.expect(cmp_ab.rmsd < 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), cmp_ab.tm_score, 1e-6);

    const cmp_ac = try compareCoords(alloc, &helix, &line);
    try std.testing.expect(cmp_ac.rmsd > 5.0);
    try std.testing.expect(cmp_ac.tm_score < 0.5);

    var outs = [_]ModelOutcome{
        .{ .model_name = "af3", .ptm = 0.85, .mean_plddt = 90.0, .rep_coords = try alloc.dupe([3]f64, &helix) },
        .{ .model_name = "boltz2", .ptm = 0.84, .mean_plddt = 89.0, .rep_coords = try alloc.dupe([3]f64, &rot_helix) },
        .{ .model_name = "outlier", .ptm = 0.88, .mean_plddt = 92.0, .rep_coords = try alloc.dupe([3]f64, &line) },
    };
    defer for (&outs) |*o| alloc.free(o.rep_coords);

    var rep = try computeConsensus(alloc, &outs);
    defer rep.deinit();
    // Despite slightly higher self pTM, the outlier must lose to the agreeing cluster!
    try std.testing.expectEqualStrings("af3", outs[rep.order[0]].model_name);
    try std.testing.expectEqualStrings("outlier", outs[rep.order[2]].model_name);
}
