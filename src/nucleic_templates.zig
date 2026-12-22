// Ideal CCD heavy-atom reference templates for canonical RNA (A, G, C, U)
// and DNA (DA, DG, DC, DT) nucleotides in Boltz-2 / AF3 canonical atom order.
// Coordinates are centered on the heavy-atom centroid, matching Boltz-2's
// featurizer ref_pos convention.

pub const NucleicAtom = struct {
    name: []const u8,
    element: u8,
    charge: f32,
    pos: [3]f32,
};

pub const NucleicTemplate = struct {
    comp_id: []const u8,
    token_id: u32,
    mol_type: u32, // 1 = DNA, 2 = RNA
    center_idx: u32,
    disto_idx: u32,
    frame_idx: [3]u32, // (C1', C3', C4')
    atoms: []const NucleicAtom,
};

pub const atoms_A = [_]NucleicAtom{
    .{ .name = "P", .element = 15, .charge = 0.0, .pos = .{ 1.156636, -0.190773, -5.448818 } },
    .{ .name = "OP1", .element = 8, .charge = 0.0, .pos = .{ 1.765636, 1.136227, -5.213818 } },
    .{ .name = "OP2", .element = 8, .charge = 0.0, .pos = .{ -0.050364, -0.048773, -6.503818 } },
    .{ .name = "O5'", .element = 8, .charge = 0.0, .pos = .{ 0.588636, -0.773773, -4.059818 } },
    .{ .name = "C5'", .element = 6, .charge = 0.0, .pos = .{ -0.387364, 0.155227, -3.588818 } },
    .{ .name = "C4'", .element = 6, .charge = 0.0, .pos = .{ -0.968364, -0.340773, -2.263818 } },
    .{ .name = "O4'", .element = 8, .charge = 0.0, .pos = .{ 0.068636, -0.436773, -1.263818 } },
    .{ .name = "C3'", .element = 6, .charge = 0.0, .pos = .{ -1.972364, 0.685227, -1.694818 } },
    .{ .name = "O3'", .element = 8, .charge = 0.0, .pos = .{ -3.312364, 0.306227, -2.012818 } },
    .{ .name = "C2'", .element = 6, .charge = 0.0, .pos = .{ -1.741364, 0.630227, -0.167818 } },
    .{ .name = "O2'", .element = 8, .charge = 0.0, .pos = .{ -2.932364, 0.217227, 0.505182 } },
    .{ .name = "C1'", .element = 6, .charge = 0.0, .pos = .{ -0.622364, -0.420773, 0.003182 } },
    .{ .name = "N9", .element = 7, .charge = 0.0, .pos = .{ 0.290636, -0.024773, 1.077182 } },
    .{ .name = "C8", .element = 6, .charge = 0.0, .pos = .{ 1.397636, 0.759227, 0.946182 } },
    .{ .name = "N7", .element = 7, .charge = 0.0, .pos = .{ 1.975636, 0.909227, 2.102182 } },
    .{ .name = "C5", .element = 6, .charge = 0.0, .pos = .{ 1.275636, 0.238227, 3.047182 } },
    .{ .name = "C6", .element = 6, .charge = 0.0, .pos = .{ 1.422636, 0.037227, 4.430182 } },
    .{ .name = "N6", .element = 7, .charge = 0.0, .pos = .{ 2.476636, 0.610227, 5.120182 } },
    .{ .name = "N1", .element = 7, .charge = 0.0, .pos = .{ 0.523636, -0.709773, 5.061182 } },
    .{ .name = "C2", .element = 6, .charge = 0.0, .pos = .{ -0.484364, -1.259773, 4.410182 } },
    .{ .name = "N3", .element = 7, .charge = 0.0, .pos = .{ -0.659364, -1.104773, 3.115182 } },
    .{ .name = "C4", .element = 6, .charge = 0.0, .pos = .{ 0.188636, -0.373773, 2.400182 } },
};
pub const template_A = NucleicTemplate{
    .comp_id = "A",
    .token_id = 23,
    .mol_type = 2,
    .center_idx = 11,
    .disto_idx = 21,
    .frame_idx = .{ 11, 7, 5 },
    .atoms = &atoms_A,
};

pub const atoms_G = [_]NucleicAtom{
    .{ .name = "P", .element = 15, .charge = 0.0, .pos = .{ -1.009783, -0.360130, 5.697478 } },
    .{ .name = "OP1", .element = 8, .charge = 0.0, .pos = .{ -1.696783, 0.938870, 5.533478 } },
    .{ .name = "OP2", .element = 8, .charge = 0.0, .pos = .{ 0.226217, -0.188130, 6.714478 } },
    .{ .name = "O5'", .element = 8, .charge = 0.0, .pos = .{ -0.463783, -0.863130, 4.269478 } },
    .{ .name = "C5'", .element = 6, .charge = 0.0, .pos = .{ 0.443217, 0.133870, 3.798478 } },
    .{ .name = "C4'", .element = 6, .charge = 0.0, .pos = .{ 1.001217, -0.283130, 2.437478 } },
    .{ .name = "O4'", .element = 8, .charge = 0.0, .pos = .{ -0.065783, -0.401130, 1.471478 } },
    .{ .name = "C3'", .element = 6, .charge = 0.0, .pos = .{ 1.926217, 0.814870, 1.871478 } },
    .{ .name = "O3'", .element = 8, .charge = 0.0, .pos = .{ 3.296217, 0.498870, 2.128478 } },
    .{ .name = "C2'", .element = 6, .charge = 0.0, .pos = .{ 1.642217, 0.800870, 0.351478 } },
    .{ .name = "O2'", .element = 8, .charge = 0.0, .pos = .{ 2.828217, 0.476870, -0.376522 } },
    .{ .name = "C1'", .element = 6, .charge = 0.0, .pos = .{ 0.576217, -0.303130, 0.182478 } },
    .{ .name = "N9", .element = 7, .charge = 0.0, .pos = .{ -0.395783, 0.078870, -0.844522 } },
    .{ .name = "C8", .element = 6, .charge = 0.0, .pos = .{ -1.538783, 0.796870, -0.644522 } },
    .{ .name = "N7", .element = 7, .charge = 0.0, .pos = .{ -2.164783, 0.953870, -1.774522 } },
    .{ .name = "C5", .element = 6, .charge = 0.0, .pos = .{ -1.462783, 0.347870, -2.763522 } },
    .{ .name = "C6", .element = 6, .charge = 0.0, .pos = .{ -1.654783, 0.195870, -4.156522 } },
    .{ .name = "O6", .element = 8, .charge = 0.0, .pos = .{ -2.632783, 0.671870, -4.707522 } },
    .{ .name = "N1", .element = 7, .charge = 0.0, .pos = .{ -0.724783, -0.484130, -4.861522 } },
    .{ .name = "C2", .element = 6, .charge = 0.0, .pos = .{ 0.360217, -1.017130, -4.233522 } },
    .{ .name = "N2", .element = 7, .charge = 0.0, .pos = .{ 1.285217, -1.709130, -4.974522 } },
    .{ .name = "N3", .element = 7, .charge = 0.0, .pos = .{ 0.550217, -0.883130, -2.940522 } },
    .{ .name = "C4", .element = 6, .charge = 0.0, .pos = .{ -0.324783, -0.217130, -2.178522 } },
};
pub const template_G = NucleicTemplate{
    .comp_id = "G",
    .token_id = 24,
    .mol_type = 2,
    .center_idx = 11,
    .disto_idx = 22,
    .frame_idx = .{ 11, 7, 5 },
    .atoms = &atoms_G,
};

pub const atoms_C = [_]NucleicAtom{
    .{ .name = "P", .element = 15, .charge = 0.0, .pos = .{ 1.200750, -0.079400, -4.673400 } },
    .{ .name = "OP1", .element = 8, .charge = 0.0, .pos = .{ 1.843750, 1.196600, -4.291400 } },
    .{ .name = "OP2", .element = 8, .charge = 0.0, .pos = .{ 0.035750, 0.205600, -5.747400 } },
    .{ .name = "O5'", .element = 8, .charge = 0.0, .pos = .{ 0.566750, -0.773400, -3.366400 } },
    .{ .name = "C5'", .element = 6, .charge = 0.0, .pos = .{ -0.394250, 0.140600, -2.838400 } },
    .{ .name = "C4'", .element = 6, .charge = 0.0, .pos = .{ -1.037250, -0.459400, -1.587400 } },
    .{ .name = "O4'", .element = 8, .charge = 0.0, .pos = .{ -0.038250, -0.688400, -0.569400 } },
    .{ .name = "C3'", .element = 6, .charge = 0.0, .pos = .{ -2.026250, 0.542600, -0.952400 } },
    .{ .name = "O3'", .element = 8, .charge = 0.0, .pos = .{ -3.366250, 0.242600, -1.348400 } },
    .{ .name = "C2'", .element = 6, .charge = 0.0, .pos = .{ -1.849250, 0.332600, 0.569600 } },
    .{ .name = "O2'", .element = 8, .charge = 0.0, .pos = .{ -3.076250, -0.099400, 1.160600 } },
    .{ .name = "C1'", .element = 6, .charge = 0.0, .pos = .{ -0.772250, -0.769400, 0.671600 } },
    .{ .name = "N1", .element = 7, .charge = 0.0, .pos = .{ 0.115750, -0.510400, 1.807600 } },
    .{ .name = "C2", .element = 6, .charge = 0.0, .pos = .{ 0.803750, 0.642600, 1.868600 } },
    .{ .name = "O2", .element = 8, .charge = 0.0, .pos = .{ 0.680750, 1.463600, 0.974600 } },
    .{ .name = "N3", .element = 7, .charge = 0.0, .pos = .{ 1.618750, 0.904600, 2.889600 } },
    .{ .name = "C4", .element = 6, .charge = 0.0, .pos = .{ 1.771750, 0.029600, 3.874600 } },
    .{ .name = "N4", .element = 7, .charge = 0.0, .pos = .{ 2.615750, 0.309600, 4.923600 } },
    .{ .name = "C5", .element = 6, .charge = 0.0, .pos = .{ 1.067750, -1.191400, 3.837600 } },
    .{ .name = "C6", .element = 6, .charge = 0.0, .pos = .{ 0.238750, -1.439400, 2.796600 } },
};
pub const template_C = NucleicTemplate{
    .comp_id = "C",
    .token_id = 25,
    .mol_type = 2,
    .center_idx = 11,
    .disto_idx = 13,
    .frame_idx = .{ 11, 7, 5 },
    .atoms = &atoms_C,
};

pub const atoms_U = [_]NucleicAtom{
    .{ .name = "P", .element = 15, .charge = 0.0, .pos = .{ -1.182950, 0.083600, -4.675000 } },
    .{ .name = "OP1", .element = 8, .charge = 0.0, .pos = .{ -1.831950, -1.191400, -4.298000 } },
    .{ .name = "OP2", .element = 8, .charge = 0.0, .pos = .{ -0.014950, -0.204400, -5.745000 } },
    .{ .name = "O5'", .element = 8, .charge = 0.0, .pos = .{ -0.551950, 0.772600, -3.364000 } },
    .{ .name = "C5'", .element = 6, .charge = 0.0, .pos = .{ 0.404050, -0.145400, -2.834000 } },
    .{ .name = "C4'", .element = 6, .charge = 0.0, .pos = .{ 1.044050, 0.451600, -1.580000 } },
    .{ .name = "O4'", .element = 8, .charge = 0.0, .pos = .{ 0.041050, 0.681600, -0.564000 } },
    .{ .name = "C3'", .element = 6, .charge = 0.0, .pos = .{ 2.028050, -0.551400, -0.939000 } },
    .{ .name = "O3'", .element = 8, .charge = 0.0, .pos = .{ 3.371050, -0.251400, -1.324000 } },
    .{ .name = "C2'", .element = 6, .charge = 0.0, .pos = .{ 1.842050, -0.346400, 0.580000 } },
    .{ .name = "O2'", .element = 8, .charge = 0.0, .pos = .{ 3.066050, 0.082600, 1.181000 } },
    .{ .name = "C1'", .element = 6, .charge = 0.0, .pos = .{ 0.769050, 0.759600, 0.681000 } },
    .{ .name = "N1", .element = 7, .charge = 0.0, .pos = .{ -0.124950, 0.500600, 1.813000 } },
    .{ .name = "C2", .element = 6, .charge = 0.0, .pos = .{ -0.842950, -0.634400, 1.848000 } },
    .{ .name = "O2", .element = 8, .charge = 0.0, .pos = .{ -0.739950, -1.437400, 0.942000 } },
    .{ .name = "N3", .element = 7, .charge = 0.0, .pos = .{ -1.667950, -0.899400, 2.879000 } },
    .{ .name = "C4", .element = 6, .charge = 0.0, .pos = .{ -1.793950, -0.018400, 3.892000 } },
    .{ .name = "O4", .element = 8, .charge = 0.0, .pos = .{ -2.543950, -0.255400, 4.822000 } },
    .{ .name = "C5", .element = 6, .charge = 0.0, .pos = .{ -1.046950, 1.182600, 3.864000 } },
    .{ .name = "C6", .element = 6, .charge = 0.0, .pos = .{ -0.222950, 1.420600, 2.821000 } },
};
pub const template_U = NucleicTemplate{
    .comp_id = "U",
    .token_id = 26,
    .mol_type = 2,
    .center_idx = 11,
    .disto_idx = 13,
    .frame_idx = .{ 11, 7, 5 },
    .atoms = &atoms_U,
};

pub const atoms_DA = [_]NucleicAtom{
    .{ .name = "P", .element = 15, .charge = 0.0, .pos = .{ 1.079286, -0.219000, -5.399667 } },
    .{ .name = "OP1", .element = 8, .charge = 0.0, .pos = .{ 1.926286, 0.933000, -5.018667 } },
    .{ .name = "OP2", .element = 8, .charge = 0.0, .pos = .{ -0.058714, 0.268000, -6.428667 } },
    .{ .name = "O5'", .element = 8, .charge = 0.0, .pos = .{ 0.386286, -0.834000, -4.083667 } },
    .{ .name = "C5'", .element = 6, .charge = 0.0, .pos = .{ -0.403714, 0.207000, -3.507667 } },
    .{ .name = "C4'", .element = 6, .charge = 0.0, .pos = .{ -1.093714, -0.314000, -2.245667 } },
    .{ .name = "O4'", .element = 8, .charge = 0.0, .pos = .{ -0.121714, -0.627000, -1.221667 } },
    .{ .name = "C3'", .element = 6, .charge = 0.0, .pos = .{ -1.959714, 0.796000, -1.598667 } },
    .{ .name = "O3'", .element = 8, .charge = 0.0, .pos = .{ -3.263714, 0.832000, -2.181667 } },
    .{ .name = "C2'", .element = 6, .charge = 0.0, .pos = .{ -2.027714, 0.335000, -0.123667 } },
    .{ .name = "C1'", .element = 6, .charge = 0.0, .pos = .{ -0.819714, -0.608000, 0.033333 } },
    .{ .name = "N9", .element = 7, .charge = 0.0, .pos = .{ 0.067286, -0.110000, 1.088333 } },
    .{ .name = "C8", .element = 6, .charge = 0.0, .pos = .{ 1.107286, 0.754000, 0.925333 } },
    .{ .name = "N7", .element = 7, .charge = 0.0, .pos = .{ 1.680286, 0.981000, 2.071333 } },
    .{ .name = "C5", .element = 6, .charge = 0.0, .pos = .{ 1.042286, 0.283000, 3.041333 } },
    .{ .name = "C6", .element = 6, .charge = 0.0, .pos = .{ 1.214286, 0.133000, 4.427333 } },
    .{ .name = "N6", .element = 7, .charge = 0.0, .pos = .{ 2.224286, 0.806000, 5.092333 } },
    .{ .name = "N1", .element = 7, .charge = 0.0, .pos = .{ 0.381286, -0.666000, 5.086333 } },
    .{ .name = "C2", .element = 6, .charge = 0.0, .pos = .{ -0.583714, -1.312000, 4.460333 } },
    .{ .name = "N3", .element = 7, .charge = 0.0, .pos = .{ -0.779714, -1.207000, 3.163333 } },
    .{ .name = "C4", .element = 6, .charge = 0.0, .pos = .{ 0.003286, -0.431000, 2.420333 } },
};
pub const template_DA = NucleicTemplate{
    .comp_id = "DA",
    .token_id = 28,
    .mol_type = 1,
    .center_idx = 10,
    .disto_idx = 20,
    .frame_idx = .{ 10, 7, 5 },
    .atoms = &atoms_DA,
};

pub const atoms_DG = [_]NucleicAtom{
    .{ .name = "P", .element = 15, .charge = 0.0, .pos = .{ -0.923591, -0.420136, 5.658455 } },
    .{ .name = "OP1", .element = 8, .charge = 0.0, .pos = .{ -1.879591, 0.666864, 5.353455 } },
    .{ .name = "OP2", .element = 8, .charge = 0.0, .pos = .{ 0.206409, 0.124864, 6.664455 } },
    .{ .name = "O5'", .element = 8, .charge = 0.0, .pos = .{ -0.231591, -0.925136, 4.295455 } },
    .{ .name = "C5'", .element = 6, .charge = 0.0, .pos = .{ 0.444409, 0.200864, 3.734455 } },
    .{ .name = "C4'", .element = 6, .charge = 0.0, .pos = .{ 1.127409, -0.212136, 2.429455 } },
    .{ .name = "O4'", .element = 8, .charge = 0.0, .pos = .{ 0.147409, -0.570136, 1.428455 } },
    .{ .name = "C3'", .element = 6, .charge = 0.0, .pos = .{ 1.870409, 0.991864, 1.796455 } },
    .{ .name = "O3'", .element = 8, .charge = 0.0, .pos = .{ 3.188409, 1.118864, 2.335455 } },
    .{ .name = "C2'", .element = 6, .charge = 0.0, .pos = .{ 1.920409, 0.592864, 0.302455 } },
    .{ .name = "C1'", .element = 6, .charge = 0.0, .pos = .{ 0.791409, -0.444136, 0.150455 } },
    .{ .name = "N9", .element = 7, .charge = 0.0, .pos = .{ -0.173591, 0.011864, -0.851545 } },
    .{ .name = "C8", .element = 6, .charge = 0.0, .pos = .{ -1.277591, 0.777864, -0.617545 } },
    .{ .name = "N7", .element = 7, .charge = 0.0, .pos = .{ -1.909591, 0.994864, -1.734545 } },
    .{ .name = "C5", .element = 6, .charge = 0.0, .pos = .{ -1.250591, 0.382864, -2.748545 } },
    .{ .name = "C6", .element = 6, .charge = 0.0, .pos = .{ -1.466591, 0.277864, -4.142545 } },
    .{ .name = "O6", .element = 8, .charge = 0.0, .pos = .{ -2.426591, 0.814864, -4.667545 } },
    .{ .name = "N1", .element = 7, .charge = 0.0, .pos = .{ -0.578591, -0.426136, -4.877545 } },
    .{ .name = "C2", .element = 6, .charge = 0.0, .pos = .{ 0.487409, -1.027136, -4.279545 } },
    .{ .name = "N2", .element = 7, .charge = 0.0, .pos = .{ 1.368409, -1.742136, -5.050545 } },
    .{ .name = "N3", .element = 7, .charge = 0.0, .pos = .{ 0.698409, -0.938136, -2.985545 } },
    .{ .name = "C4", .element = 6, .charge = 0.0, .pos = .{ -0.132591, -0.251136, -2.193545 } },
};
pub const template_DG = NucleicTemplate{
    .comp_id = "DG",
    .token_id = 29,
    .mol_type = 1,
    .center_idx = 10,
    .disto_idx = 21,
    .frame_idx = .{ 10, 7, 5 },
    .atoms = &atoms_DG,
};

pub const atoms_DC = [_]NucleicAtom{
    .{ .name = "P", .element = 15, .charge = 0.0, .pos = .{ 1.158158, -0.056211, -4.573526 } },
    .{ .name = "OP1", .element = 8, .charge = 0.0, .pos = .{ 1.973158, 1.059789, -4.044526 } },
    .{ .name = "OP2", .element = 8, .charge = 0.0, .pos = .{ 0.052158, 0.520789, -5.589526 } },
    .{ .name = "O5'", .element = 8, .charge = 0.0, .pos = .{ 0.426158, -0.811211, -3.353526 } },
    .{ .name = "C5'", .element = 6, .charge = 0.0, .pos = .{ -0.399842, 0.156789, -2.706526 } },
    .{ .name = "C4'", .element = 6, .charge = 0.0, .pos = .{ -1.128842, -0.498211, -1.531526 } },
    .{ .name = "O4'", .element = 8, .charge = 0.0, .pos = .{ -0.191842, -0.902211, -0.508526 } },
    .{ .name = "C3'", .element = 6, .charge = 0.0, .pos = .{ -2.034842, 0.529789, -0.808526 } },
    .{ .name = "O3'", .element = 8, .charge = 0.0, .pos = .{ -3.316842, 0.609789, -1.435526 } },
    .{ .name = "C2'", .element = 6, .charge = 0.0, .pos = .{ -2.150842, -0.079211, 0.608474 } },
    .{ .name = "C1'", .element = 6, .charge = 0.0, .pos = .{ -0.934842, -1.020211, 0.715474 } },
    .{ .name = "N1", .element = 7, .charge = 0.0, .pos = .{ -0.095842, -0.623211, 1.848474 } },
    .{ .name = "C2", .element = 6, .charge = 0.0, .pos = .{ 0.441158, 0.608789, 1.883474 } },
    .{ .name = "O2", .element = 8, .charge = 0.0, .pos = .{ 0.223158, 1.384789, 0.967474 } },
    .{ .name = "N3", .element = 7, .charge = 0.0, .pos = .{ 1.208158, 0.995789, 2.901474 } },
    .{ .name = "C4", .element = 6, .charge = 0.0, .pos = .{ 1.462158, 0.172789, 3.909474 } },
    .{ .name = "N4", .element = 7, .charge = 0.0, .pos = .{ 2.256158, 0.582789, 4.955474 } },
    .{ .name = "C5", .element = 6, .charge = 0.0, .pos = .{ 0.917158, -1.127211, 3.900474 } },
    .{ .name = "C6", .element = 6, .charge = 0.0, .pos = .{ 0.136158, -1.504211, 2.861474 } },
};
pub const template_DC = NucleicTemplate{
    .comp_id = "DC",
    .token_id = 30,
    .mol_type = 1,
    .center_idx = 10,
    .disto_idx = 12,
    .frame_idx = .{ 10, 7, 5 },
    .atoms = &atoms_DC,
};

pub const atoms_DT = [_]NucleicAtom{
    .{ .name = "P", .element = 15, .charge = 0.0, .pos = .{ -3.681500, 0.104150, 1.623900 } },
    .{ .name = "OP1", .element = 8, .charge = 0.0, .pos = .{ -4.119500, -0.829850, 2.713900 } },
    .{ .name = "OP2", .element = 8, .charge = 0.0, .pos = .{ -4.614500, 1.409150, 1.425900 } },
    .{ .name = "O5'", .element = 8, .charge = 0.0, .pos = .{ -2.206500, 0.741150, 1.820900 } },
    .{ .name = "C5'", .element = 6, .charge = 0.0, .pos = .{ -1.718500, 1.633150, 0.832900 } },
    .{ .name = "C4'", .element = 6, .charge = 0.0, .pos = .{ -0.324500, 2.097150, 1.233900 } },
    .{ .name = "O4'", .element = 8, .charge = 0.0, .pos = .{ 0.533500, 0.940150, 1.269900 } },
    .{ .name = "C3'", .element = 6, .charge = 0.0, .pos = .{ 0.294500, 3.055150, 0.225900 } },
    .{ .name = "O3'", .element = 8, .charge = 0.0, .pos = .{ 1.251500, 3.890150, 0.873900 } },
    .{ .name = "C2'", .element = 6, .charge = 0.0, .pos = .{ 0.996500, 2.129150, -0.740100 } },
    .{ .name = "C1'", .element = 6, .charge = 0.0, .pos = .{ 1.443500, 0.991150, 0.162900 } },
    .{ .name = "N1", .element = 7, .charge = 0.0, .pos = .{ 1.450500, -0.277850, -0.505100 } },
    .{ .name = "C2", .element = 6, .charge = 0.0, .pos = .{ 2.619500, -0.774850, -1.120100 } },
    .{ .name = "O2", .element = 8, .charge = 0.0, .pos = .{ 3.696500, -0.175850, -1.131100 } },
    .{ .name = "N3", .element = 7, .charge = 0.0, .pos = .{ 2.480500, -2.023850, -1.734100 } },
    .{ .name = "C4", .element = 6, .charge = 0.0, .pos = .{ 1.333500, -2.800850, -1.794100 } },
    .{ .name = "O4", .element = 8, .charge = 0.0, .pos = .{ 1.281500, -3.893850, -2.351100 } },
    .{ .name = "C5", .element = 6, .charge = 0.0, .pos = .{ 0.143500, -2.210850, -1.125100 } },
    .{ .name = "C7", .element = 6, .charge = 0.0, .pos = .{ -1.133500, -2.987850, -1.147100 } },
    .{ .name = "C6", .element = 6, .charge = 0.0, .pos = .{ 0.273500, -1.014850, -0.536100 } },
};
pub const template_DT = NucleicTemplate{
    .comp_id = "DT",
    .token_id = 31,
    .mol_type = 1,
    .center_idx = 10,
    .disto_idx = 12,
    .frame_idx = .{ 10, 7, 5 },
    .atoms = &atoms_DT,
};

pub fn getDna(base: u8) ?*const NucleicTemplate {
    return switch (base) {
        'A', 'a' => &template_DA,
        'G', 'g' => &template_DG,
        'C', 'c' => &template_DC,
        'T', 't', 'U', 'u' => &template_DT,
        else => null,
    };
}

pub fn getRna(base: u8) ?*const NucleicTemplate {
    return switch (base) {
        'A', 'a' => &template_A,
        'G', 'g' => &template_G,
        'C', 'c' => &template_C,
        'U', 'u', 'T', 't' => &template_U,
        else => null,
    };
}
