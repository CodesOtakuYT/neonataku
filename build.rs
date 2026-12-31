use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_slangc() -> PathBuf {
    if let Ok(dir) = env::var("SLANG_DIR") {
        let candidate = PathBuf::from(dir).join("bin").join("slangc.exe");
        if candidate.is_file() {
            return candidate;
        }
    }
    let local = PathBuf::from(".tools/slang/bin/slangc.exe");
    if local.is_file() {
        return local;
    }
    PathBuf::from("slangc")
}

fn compile_slang(slangc: &Path, src_path: &str, out_name: &str, stage: &str, extra_caps: &[&str]) {
    println!("cargo::rerun-if-changed={src_path}");
    println!("cargo::rerun-if-changed=shaders/common.slang");
    println!("cargo::rerun-if-changed=shaders/rt_common.slang");

    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let out_path = Path::new(&out_dir).join(out_name);

    let mut cmd = Command::new(slangc);
    cmd.args([
        src_path,
        "-target",
        "spirv",
        "-profile",
        "spirv_1_6",
        "-O3",
        "-emit-spirv-directly",
        "-fvk-use-entrypoint-name",
        "-fvk-use-scalar-layout",
        "-capability",
        "spvDescriptorHeapEXT",
    ]);
    for cap in extra_caps {
        cmd.args(["-capability", cap]);
    }
    cmd.args([
        "-entry",
        "main",
        "-stage",
        stage,
        "-o",
        out_path.to_str().expect("non-UTF8 OUT_DIR"),
    ]);

    let output = cmd.output().unwrap_or_else(|e| {
        panic!(
            "Failed to invoke Slang compiler at '{}': {e}\nInstall Slang into .tools/slang or set SLANG_DIR / PATH.",
            slangc.display()
        )
    });

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!(
            "slangc failed for {src_path} (stage={stage}, exit={}):\n{stdout}\n{stderr}",
            output.status
        );
    }
}

fn main() {
    println!("cargo::rerun-if-env-changed=SLANG_DIR");
    let slangc = find_slangc();
    compile_slang(
        &slangc,
        "shaders/cull.comp.slang",
        "cull.comp.spv",
        "compute",
        &["spvGroupNonUniform", "spvGroupNonUniformBallot"],
    );
    compile_slang(
        &slangc,
        "shaders/ocean_fft.comp.slang",
        "ocean_fft.comp.spv",
        "compute",
        &[],
    );
    compile_slang(
        &slangc,
        "shaders/scene.task.slang",
        "scene.task.spv",
        "amplification",
        &[
            "spvMeshShadingEXT",
            "spvGroupNonUniform",
            "spvGroupNonUniformBallot",
        ],
    );
    compile_slang(
        &slangc,
        "shaders/scene.mesh.slang",
        "scene.mesh.spv",
        "mesh",
        &["spvMeshShadingEXT"],
    );
    compile_slang(
        &slangc,
        "shaders/cube.frag.slang",
        "cube.frag.spv",
        "fragment",
        &["spvRayQueryKHR"],
    );
    compile_slang(
        &slangc,
        "shaders/holo.frag.slang",
        "holo.frag.spv",
        "fragment",
        &[],
    );
    compile_slang(
        &slangc,
        "shaders/debug.frag.slang",
        "debug.frag.spv",
        "fragment",
        &[],
    );
    compile_slang(
        &slangc,
        "shaders/foliage.frag.slang",
        "foliage.frag.spv",
        "fragment",
        &["spvRayQueryKHR"],
    );
    compile_slang(
        &slangc,
        "shaders/cloud.frag.slang",
        "cloud.frag.spv",
        "fragment",
        &[],
    );
    compile_slang(
        &slangc,
        "shaders/ocean.frag.slang",
        "ocean.frag.spv",
        "fragment",
        &["spvRayQueryKHR"],
    );
    compile_slang(
        &slangc,
        "shaders/terrain.frag.slang",
        "terrain.frag.spv",
        "fragment",
        &["spvRayQueryKHR"],
    );
    compile_slang(
        &slangc,
        "shaders/ui.vert.slang",
        "ui.vert.spv",
        "vertex",
        &[],
    );
    compile_slang(
        &slangc,
        "shaders/ui.frag.slang",
        "ui.frag.spv",
        "fragment",
        &[],
    );
    compile_slang(
        &slangc,
        "shaders/sky.vert.slang",
        "sky.vert.spv",
        "vertex",
        &[],
    );
    compile_slang(
        &slangc,
        "shaders/sky.frag.slang",
        "sky.frag.spv",
        "fragment",
        &[],
    );
    compile_slang(
        &slangc,
        "shaders/cluster_cull.comp.slang",
        "cluster_cull.comp.spv",
        "compute",
        &[],
    );
    compile_slang(
        &slangc,
        "shaders/hiz.comp.slang",
        "hiz.comp.spv",
        "compute",
        &[],
    );
    compile_slang(
        &slangc,
        "shaders/speed_blur.frag.slang",
        "speed_blur.frag.spv",
        "fragment",
        &[],
    );
}
