const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const options = b.addOptions();
    options.addOption([]const u8, "version", "0.2.0");

    const zchem_dep = b.dependency("zchem", .{
        .target = target,
        .optimize = optimize,
    });
    const zchem_mod = zchem_dep.module("zchem");

    const lib = b.addModule("zfold", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "zchem", .module = zchem_mod },
        },
    });

    const exe = b.addExecutable(.{
        .name = "zfold",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zfold", .module = lib },
                .{ .name = "build_options", .module = options.createModule() },
            },
        }),
    });
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    b.step("run", "Run zfold").dependOn(&run.step);

    const test_step = b.step("test", "Run unit tests");
    const lib_tests = b.addTest(.{ .root_module = lib });
    test_step.dependOn(&b.addRunArtifact(lib_tests).step);
    test_step.dependOn(&exe.step);
}
