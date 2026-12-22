//! Standard 20 amino acid heavy-atom reference conformer templates
//! extracted from SimpleFold2 (atomworks CCD ideal coordinates).

pub const AtomTemplate = struct {
    name: []const u8,
    element: u8,
    charge: f32,
    ref_pos: [3]f32, // raw Angstrom (divide by ref_scale = 5.0 for model input)
};

pub const ResidueTemplate = struct {
    code1: u8,
    code3: [3]u8,
    restype_idx: u8,
    esmc_id: u32,
    e1_id: u32,
    rep_atom_local: u8,
    atoms: []const AtomTemplate,
};

const atoms_ALA = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ -9.660000205e-01, 4.930000007e-01, 1.500000000e+00 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 2.569999993e-01, 4.180000126e-01, 6.919999719e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -9.399999678e-02, 1.700000092e-02, -7.160000205e-01 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ -1.055999994e+00, -6.819999814e-01, -9.229999781e-01 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ 1.203999996e+00, -6.200000048e-01, 1.296000004e+00 } },
};
const atoms_CYS = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.585000038e+00, 4.830000103e-01, -8.100000024e-02 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 1.410000026e-01, 4.499999881e-01, 1.860000044e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -9.499999881e-02, 6.000000052e-03, 1.605999947e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 6.850000024e-01, -7.419999838e-01, 2.142999887e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ -5.329999924e-01, -5.299999714e-01, -7.739999890e-01 } },
    .{ .name = "SG", .element = 16, .charge = 0.0, .ref_pos = .{ -2.469999939e-01, 4.000000190e-03, -2.483999968e+00 } },
};
const atoms_ASP = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ -3.170000017e-01, 1.687999964e+00, 6.599999964e-02 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ -4.699999988e-01, 2.860000134e-01, -3.440000117e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -1.868000031e+00, -1.800000072e-01, -2.899999917e-02 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ -2.533999920e+00, 4.149999917e-01, 7.860000134e-01 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ 5.389999747e-01, -5.799999833e-01, 4.129999876e-01 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ 1.937999964e+00, -1.949999928e-01, 4.000000190e-03 } },
    .{ .name = "OD1", .element = 8, .charge = 0.0, .ref_pos = .{ 2.108999968e+00, 6.809999943e-01, -8.100000024e-01 } },
    .{ .name = "OD2", .element = 8, .charge = 0.0, .ref_pos = .{ 2.992000103e+00, -8.259999752e-01, 5.429999828e-01 } },
};
const atoms_GLU = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.199000001e+00, 1.866999984e+00, -1.169999987e-01 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 1.138000011e+00, 5.149999857e-01, 4.530000091e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ 2.364000082e+00, -2.599999905e-01, 4.100000113e-02 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 3.009999990e+00, 9.600000083e-02, -9.160000086e-01 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ -1.129999980e-01, -2.000000030e-01, -6.199999899e-02 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ -1.360000014e+00, 5.170000196e-01, 4.609999955e-01 } },
    .{ .name = "CD", .element = 6, .charge = 0.0, .ref_pos = .{ -2.592999935e+00, -1.870000064e-01, -4.600000009e-02 } },
    .{ .name = "OE1", .element = 8, .charge = 0.0, .ref_pos = .{ -2.484999895e+00, -1.161000013e+00, -7.530000210e-01 } },
    .{ .name = "OE2", .element = 8, .charge = 0.0, .ref_pos = .{ -3.811000109e+00, 2.689999938e-01, 2.870000005e-01 } },
};
const atoms_PHE = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.317000031e+00, 9.620000124e-01, 1.014000058e+00 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ -1.999999955e-02, 4.259999990e-01, 1.299999952e+00 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -1.089999974e-01, 4.699999839e-02, 2.756000042e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 8.790000081e-01, -3.170000017e-01, 3.345999956e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ -2.700000107e-01, -8.090000153e-01, 4.339999855e-01 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ -1.809999943e-01, -4.300000072e-01, -1.019999981e+00 } },
    .{ .name = "CD1", .element = 6, .charge = 0.0, .ref_pos = .{ 1.031000018e+00, -4.979999959e-01, -1.679999948e+00 } },
    .{ .name = "CD2", .element = 6, .charge = 0.0, .ref_pos = .{ -1.314000010e+00, -1.799999923e-02, -1.697999954e+00 } },
    .{ .name = "CE1", .element = 6, .charge = 0.0, .ref_pos = .{ 1.111999989e+00, -1.500000060e-01, -3.015000105e+00 } },
    .{ .name = "CE2", .element = 6, .charge = 0.0, .ref_pos = .{ -1.230999947e+00, 3.330000043e-01, -3.032000065e+00 } },
    .{ .name = "CZ", .element = 6, .charge = 0.0, .ref_pos = .{ -1.799999923e-02, 2.649999857e-01, -3.690999985e+00 } },
};
const atoms_GLY = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.930999994e+00, 9.000000358e-02, -3.400000185e-02 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 7.609999776e-01, -7.990000248e-01, -8.000000380e-03 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -4.979999959e-01, 2.899999917e-02, -4.999999888e-03 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ -4.289999902e-01, 1.235000014e+00, -2.300000004e-02 } },
};
const atoms_HIS = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ -3.999999911e-02, -1.210000038e+00, 5.299999937e-02 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 1.172000051e+00, -1.708999991e+00, 6.520000100e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ 1.082999945e+00, -3.207000017e+00, 9.049999714e-01 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 3.999999911e-02, -3.769999981e+00, 1.222000003e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ 1.483999968e+00, -9.750000238e-01, 1.962000012e+00 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ 2.940000057e+00, -1.059999943e+00, 2.352999926e+00 } },
    .{ .name = "ND1", .element = 7, .charge = 1.0, .ref_pos = .{ 3.380000114e+00, -2.075000048e+00, 3.128999949e+00 } },
    .{ .name = "CD2", .element = 6, .charge = 0.0, .ref_pos = .{ 3.960000038e+00, -2.509999871e-01, 2.046000004e+00 } },
    .{ .name = "CE1", .element = 6, .charge = 0.0, .ref_pos = .{ 4.692999840e+00, -1.907999992e+00, 3.316999912e+00 } },
    .{ .name = "NE2", .element = 7, .charge = 0.0, .ref_pos = .{ 5.058000088e+00, -8.009999990e-01, 2.661999941e+00 } },
};
const atoms_ILE = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ -1.944000006e+00, 3.350000083e-01, -3.429999948e-01 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ -4.869999886e-01, 5.189999938e-01, -3.689999878e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ 6.599999964e-02, -3.200000152e-02, -1.656999946e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ -4.839999974e-01, -9.580000043e-01, -2.203000069e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ 1.400000006e-01, -2.189999968e-01, 8.140000105e-01 } },
    .{ .name = "CG1", .element = 6, .charge = 0.0, .ref_pos = .{ -4.210000038e-01, 3.409999907e-01, 2.121999979e+00 } },
    .{ .name = "CG2", .element = 6, .charge = 0.0, .ref_pos = .{ 1.657999992e+00, -2.700000070e-02, 7.879999876e-01 } },
    .{ .name = "CD1", .element = 6, .charge = 0.0, .ref_pos = .{ 2.060000002e-01, -3.970000148e-01, 3.305000067e+00 } },
};
const atoms_LYS = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.422000051e+00, 1.796000004e+00, 1.979999989e-01 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 1.394000053e+00, 3.549999893e-01, 4.839999974e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ 2.657000065e+00, -2.840000093e-01, -3.200000152e-02 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 3.315999985e+00, 2.750000060e-01, -8.759999871e-01 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ 1.840000004e-01, -2.779999971e-01, -2.060000002e-01 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ -1.101999998e+00, 2.820000052e-01, 4.070000052e-01 } },
    .{ .name = "CD", .element = 6, .charge = 0.0, .ref_pos = .{ -2.312999964e+00, -3.510000110e-01, -2.829999924e-01 } },
    .{ .name = "CE", .element = 6, .charge = 0.0, .ref_pos = .{ -3.598000050e+00, 2.080000043e-01, 3.289999962e-01 } },
    .{ .name = "NZ", .element = 7, .charge = 1.0, .ref_pos = .{ -4.761000156e+00, -4.000000060e-01, -3.319999874e-01 } },
};
const atoms_LEU = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ -1.661000013e+00, 6.269999743e-01, -4.059999883e-01 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ -2.049999982e-01, 4.410000145e-01, -4.670000076e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ 1.800000072e-01, -5.499999970e-02, -1.835999966e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ -5.910000205e-01, -7.310000062e-01, -2.473999977e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ 2.210000008e-01, -5.830000043e-01, 5.849999785e-01 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ -1.700000018e-01, -7.900000364e-02, 1.975999951e+00 } },
    .{ .name = "CD1", .element = 6, .charge = 0.0, .ref_pos = .{ 2.560000122e-01, -1.103999972e+00, 3.029000044e+00 } },
    .{ .name = "CD2", .element = 6, .charge = 0.0, .ref_pos = .{ 5.260000229e-01, 1.253999949e+00, 2.250000000e+00 } },
};
const atoms_MET = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ -1.815999985e+00, 1.420000046e-01, -1.166000009e+00 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ -3.919999897e-01, 4.990000129e-01, -1.213999987e+00 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ 2.060000002e-01, 2.000000095e-03, -2.503999949e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ -2.360000014e-01, -9.890000224e-01, -3.032999992e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ 3.339999914e-01, -1.449999958e-01, -3.200000152e-02 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ -2.730000019e-01, 3.589999974e-01, 1.276999950e+00 } },
    .{ .name = "SD", .element = 16, .charge = 0.0, .ref_pos = .{ 5.889999866e-01, -4.050000012e-01, 2.677999973e+00 } },
    .{ .name = "CE", .element = 6, .charge = 0.0, .ref_pos = .{ -3.140000105e-01, 3.529999852e-01, 4.056000233e+00 } },
};
const atoms_ASN = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ -2.930000126e-01, 1.685999990e+00, 9.399999678e-02 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ -4.480000138e-01, 2.919999957e-01, -3.400000036e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -1.845999956e+00, -1.790000051e-01, -3.099999949e-02 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ -2.509999990e+00, 4.020000100e-01, 7.940000296e-01 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ 5.619999766e-01, -5.879999995e-01, 4.009999931e-01 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ 1.960000038e+00, -1.969999969e-01, -2.000000095e-03 } },
    .{ .name = "OD1", .element = 8, .charge = 0.0, .ref_pos = .{ 2.131999969e+00, 6.970000267e-01, -8.040000200e-01 } },
    .{ .name = "ND2", .element = 7, .charge = 0.0, .ref_pos = .{ 3.019000053e+00, -8.410000205e-01, 5.270000100e-01 } },
};
const atoms_PRO = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ -8.159999847e-01, 1.108000040e+00, 2.540000081e-01 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 1.000000047e-03, -1.070000008e-01, 5.090000033e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ 1.407999992e+00, 9.099999815e-02, 4.999999888e-03 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 1.649999976e+00, 9.800000191e-01, -7.770000100e-01 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ -7.030000091e-01, -1.226999998e+00, -2.860000134e-01 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ -2.163000107e+00, -7.530000210e-01, -4.390000105e-01 } },
    .{ .name = "CD", .element = 6, .charge = 0.0, .ref_pos = .{ -2.217999935e+00, 6.140000224e-01, 2.759999931e-01 } },
};
const atoms_GLN = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.858000040e+00, -1.480000019e-01, 1.125000000e+00 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 5.170000196e-01, 4.510000050e-01, 1.111999989e+00 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -2.360000014e-01, 2.199999988e-02, 2.344000101e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ -4.999999888e-03, -1.049000025e+00, 2.851000071e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ -2.360000014e-01, -1.300000027e-02, -1.350000054e-01 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ 5.289999843e-01, 4.210000038e-01, -1.384999990e+00 } },
    .{ .name = "CD", .element = 6, .charge = 0.0, .ref_pos = .{ -2.129999995e-01, -3.599999845e-02, -2.614000082e+00 } },
    .{ .name = "OE1", .element = 8, .charge = 0.0, .ref_pos = .{ -1.251999974e+00, -6.499999762e-01, -2.500000000e+00 } },
    .{ .name = "NE2", .element = 7, .charge = 0.0, .ref_pos = .{ 2.770000100e-01, 2.360000014e-01, -3.838999987e+00 } },
};
const atoms_ARG = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ -4.690000117e-01, 1.110000014e+00, -9.929999709e-01 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 4.000000190e-03, 2.293999910e+00, -1.707999945e+00 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -9.070000052e-01, 2.520999908e+00, -2.901000023e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ -1.827000022e+00, 1.789000034e+00, -3.242000103e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ 1.475000024e+00, 2.150000095e+00, -2.127000093e+00 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ 1.745000005e+00, 1.016999960e+00, -3.130000114e+00 } },
    .{ .name = "CD", .element = 6, .charge = 0.0, .ref_pos = .{ 3.210000038e+00, 9.539999962e-01, -3.556999922e+00 } },
    .{ .name = "NE", .element = 7, .charge = 0.0, .ref_pos = .{ 4.071000099e+00, 7.260000110e-01, -2.421000004e+00 } },
    .{ .name = "CZ", .element = 6, .charge = 0.0, .ref_pos = .{ 5.468999863e+00, 6.240000129e-01, -2.528000116e+00 } },
    .{ .name = "NH1", .element = 7, .charge = 0.0, .ref_pos = .{ 6.258999825e+00, 4.040000141e-01, -1.404999971e+00 } },
    .{ .name = "NH2", .element = 7, .charge = 1.0, .ref_pos = .{ 6.078000069e+00, 7.440000176e-01, -3.773000002e+00 } },
};
const atoms_SER = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.524999976e+00, 4.930000007e-01, -6.079999804e-01 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 1.000000015e-01, 4.690000117e-01, -2.520000041e-01 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -5.299999937e-02, 4.000000190e-03, 1.172999978e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 7.509999871e-01, -7.599999905e-01, 1.649000049e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ -6.420000196e-01, -4.889999926e-01, -1.184000015e+00 } },
    .{ .name = "OG", .element = 8, .charge = 0.0, .ref_pos = .{ -4.959999919e-01, -4.899999872e-02, -2.535000086e+00 } },
};
const atoms_THR = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.542999983e+00, -7.020000219e-01, 4.300000072e-01 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 1.220000014e-01, -7.059999704e-01, 5.600000173e-02 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -3.799999878e-02, -9.000000358e-02, -1.309000015e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 7.319999933e-01, 7.609999776e-01, -1.682999969e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ -6.750000119e-01, 1.040000021e-01, 1.078999996e+00 } },
    .{ .name = "OG1", .element = 8, .charge = 0.0, .ref_pos = .{ -1.930000037e-01, 1.447999954e+00, 1.103000045e+00 } },
    .{ .name = "CG2", .element = 6, .charge = 0.0, .ref_pos = .{ -5.109999776e-01, -5.210000277e-01, 2.466000080e+00 } },
};
const atoms_VAL = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.564000010e+00, -6.420000196e-01, 4.539999962e-01 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ 1.449999958e-01, -6.980000138e-01, 7.900000364e-02 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -3.700000048e-02, -9.300000221e-02, -1.287999988e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 7.030000091e-01, 7.839999795e-01, -1.664000034e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ -6.819999814e-01, 8.600000292e-02, 1.098000050e+00 } },
    .{ .name = "CG1", .element = 6, .charge = 0.0, .ref_pos = .{ -4.970000088e-01, -5.279999971e-01, 2.486999989e+00 } },
    .{ .name = "CG2", .element = 6, .charge = 0.0, .ref_pos = .{ -2.179999948e-01, 1.542999983e+00, 1.118999958e+00 } },
};
const atoms_TRP = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.277999997e+00, 1.121000051e+00, 2.059000015e+00 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ -8.000000380e-03, 4.169999957e-01, 1.970000029e+00 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -4.900000095e-01, 7.599999756e-02, 3.357000113e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 3.079999983e-01, -1.299999952e-01, 4.239999771e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ 1.679999977e-01, -8.679999709e-01, 1.161000013e+00 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ 6.499999762e-01, -5.260000229e-01, -2.249999940e-01 } },
    .{ .name = "CD1", .element = 6, .charge = 0.0, .ref_pos = .{ 1.927999973e+00, -4.180000126e-01, -6.219999790e-01 } },
    .{ .name = "CD2", .element = 6, .charge = 0.0, .ref_pos = .{ -1.860000044e-01, -2.560000122e-01, -1.396000028e+00 } },
    .{ .name = "NE1", .element = 7, .charge = 0.0, .ref_pos = .{ 1.978000045e+00, -9.499999881e-02, -1.950999975e+00 } },
    .{ .name = "CE2", .element = 6, .charge = 0.0, .ref_pos = .{ 7.009999752e-01, 1.400000043e-02, -2.453999996e+00 } },
    .{ .name = "CE3", .element = 6, .charge = 0.0, .ref_pos = .{ -1.564000010e+00, -2.099999934e-01, -1.615000010e+00 } },
    .{ .name = "CZ2", .element = 6, .charge = 0.0, .ref_pos = .{ 1.899999976e-01, 3.140000105e-01, -3.711999893e+00 } },
    .{ .name = "CZ3", .element = 6, .charge = 0.0, .ref_pos = .{ -2.043999910e+00, 8.600000292e-02, -2.858999968e+00 } },
    .{ .name = "CH2", .element = 6, .charge = 0.0, .ref_pos = .{ -1.172999978e+00, 3.479999900e-01, -3.907000065e+00 } },
};
const atoms_TYR = [_]AtomTemplate{
    .{ .name = "N", .element = 7, .charge = 0.0, .ref_pos = .{ 1.320000052e+00, 9.520000219e-01, 1.427999973e+00 } },
    .{ .name = "CA", .element = 6, .charge = 0.0, .ref_pos = .{ -1.799999923e-02, 4.289999902e-01, 1.733999968e+00 } },
    .{ .name = "C", .element = 6, .charge = 0.0, .ref_pos = .{ -1.030000001e-01, 9.399999678e-02, 3.200999975e+00 } },
    .{ .name = "O", .element = 8, .charge = 0.0, .ref_pos = .{ 8.859999776e-01, -2.540000081e-01, 3.799000025e+00 } },
    .{ .name = "CB", .element = 6, .charge = 0.0, .ref_pos = .{ -2.739999890e-01, -8.309999704e-01, 9.070000052e-01 } },
    .{ .name = "CG", .element = 6, .charge = 0.0, .ref_pos = .{ -1.889999956e-01, -4.959999919e-01, -5.590000153e-01 } },
    .{ .name = "CD1", .element = 6, .charge = 0.0, .ref_pos = .{ 1.021999955e+00, -5.889999866e-01, -1.218999982e+00 } },
    .{ .name = "CD2", .element = 6, .charge = 0.0, .ref_pos = .{ -1.324000001e+00, -1.019999981e-01, -1.243999958e+00 } },
    .{ .name = "CE1", .element = 6, .charge = 0.0, .ref_pos = .{ 1.103000045e+00, -2.820000052e-01, -2.562999964e+00 } },
    .{ .name = "CE2", .element = 6, .charge = 0.0, .ref_pos = .{ -1.246999979e+00, 2.099999934e-01, -2.586999893e+00 } },
    .{ .name = "CZ", .element = 6, .charge = 0.0, .ref_pos = .{ -3.200000152e-02, 1.180000007e-01, -3.252000093e+00 } },
    .{ .name = "OH", .element = 8, .charge = 0.0, .ref_pos = .{ 4.399999976e-02, 4.199999869e-01, -4.573999882e+00 } },
};

pub const standard_aas = [_]ResidueTemplate{
    .{ .code1 = 'A', .code3 = "ALA".*, .restype_idx = 0, .esmc_id = 5, .e1_id = 8, .rep_atom_local = 4, .atoms = &atoms_ALA },
    .{ .code1 = 'C', .code3 = "CYS".*, .restype_idx = 4, .esmc_id = 23, .e1_id = 10, .rep_atom_local = 4, .atoms = &atoms_CYS },
    .{ .code1 = 'D', .code3 = "ASP".*, .restype_idx = 3, .esmc_id = 13, .e1_id = 11, .rep_atom_local = 4, .atoms = &atoms_ASP },
    .{ .code1 = 'E', .code3 = "GLU".*, .restype_idx = 6, .esmc_id = 9, .e1_id = 12, .rep_atom_local = 4, .atoms = &atoms_GLU },
    .{ .code1 = 'F', .code3 = "PHE".*, .restype_idx = 13, .esmc_id = 18, .e1_id = 13, .rep_atom_local = 4, .atoms = &atoms_PHE },
    .{ .code1 = 'G', .code3 = "GLY".*, .restype_idx = 7, .esmc_id = 6, .e1_id = 14, .rep_atom_local = 1, .atoms = &atoms_GLY },
    .{ .code1 = 'H', .code3 = "HIS".*, .restype_idx = 8, .esmc_id = 21, .e1_id = 15, .rep_atom_local = 4, .atoms = &atoms_HIS },
    .{ .code1 = 'I', .code3 = "ILE".*, .restype_idx = 9, .esmc_id = 12, .e1_id = 16, .rep_atom_local = 4, .atoms = &atoms_ILE },
    .{ .code1 = 'K', .code3 = "LYS".*, .restype_idx = 11, .esmc_id = 15, .e1_id = 18, .rep_atom_local = 4, .atoms = &atoms_LYS },
    .{ .code1 = 'L', .code3 = "LEU".*, .restype_idx = 10, .esmc_id = 4, .e1_id = 19, .rep_atom_local = 4, .atoms = &atoms_LEU },
    .{ .code1 = 'M', .code3 = "MET".*, .restype_idx = 12, .esmc_id = 20, .e1_id = 20, .rep_atom_local = 4, .atoms = &atoms_MET },
    .{ .code1 = 'N', .code3 = "ASN".*, .restype_idx = 2, .esmc_id = 17, .e1_id = 21, .rep_atom_local = 4, .atoms = &atoms_ASN },
    .{ .code1 = 'P', .code3 = "PRO".*, .restype_idx = 14, .esmc_id = 14, .e1_id = 23, .rep_atom_local = 4, .atoms = &atoms_PRO },
    .{ .code1 = 'Q', .code3 = "GLN".*, .restype_idx = 5, .esmc_id = 16, .e1_id = 24, .rep_atom_local = 4, .atoms = &atoms_GLN },
    .{ .code1 = 'R', .code3 = "ARG".*, .restype_idx = 1, .esmc_id = 10, .e1_id = 25, .rep_atom_local = 4, .atoms = &atoms_ARG },
    .{ .code1 = 'S', .code3 = "SER".*, .restype_idx = 15, .esmc_id = 8, .e1_id = 26, .rep_atom_local = 4, .atoms = &atoms_SER },
    .{ .code1 = 'T', .code3 = "THR".*, .restype_idx = 16, .esmc_id = 11, .e1_id = 27, .rep_atom_local = 4, .atoms = &atoms_THR },
    .{ .code1 = 'V', .code3 = "VAL".*, .restype_idx = 19, .esmc_id = 7, .e1_id = 29, .rep_atom_local = 4, .atoms = &atoms_VAL },
    .{ .code1 = 'W', .code3 = "TRP".*, .restype_idx = 17, .esmc_id = 22, .e1_id = 30, .rep_atom_local = 4, .atoms = &atoms_TRP },
    .{ .code1 = 'Y', .code3 = "TYR".*, .restype_idx = 18, .esmc_id = 19, .e1_id = 32, .rep_atom_local = 4, .atoms = &atoms_TYR },
};

pub fn lookup(code1: u8) ?*const ResidueTemplate {
    const upper = if (code1 >= 'a' and code1 <= 'z') code1 - 32 else code1;
    for (&standard_aas) |*aa| {
        if (aa.code1 == upper) return aa;
    }
    return null;
}

/// Lookup canonical amino acid template, falling back to ALA backbone for ambiguous/unknown letters (`X`, `B`, `Z`, `U`, `O`, `J`).
pub fn lookupOrUnk(code1: u8) ?*const ResidueTemplate {
    if (lookup(code1)) |t| return t;
    const upper = if (code1 >= 'a' and code1 <= 'z') code1 - 32 else code1;
    return switch (upper) {
        'X', 'B', 'Z', 'U', 'O', 'J' => lookup('A'),
        else => null,
    };
}
