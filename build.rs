use std::env;
use std::fs;
use std::path::Path;

use naga::back::spv;
use naga::front::glsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::ShaderStage;

fn compile_glsl(src_path: &str, out_name: &str, stage: ShaderStage) {
    println!("cargo::rerun-if-changed={src_path}");

    let source = fs::read_to_string(src_path)
        .unwrap_or_else(|e| panic!("failed to read shader {src_path}: {e}"));

    let mut frontend = glsl::Frontend::default();
    let options = glsl::Options::from(stage);
    let module = frontend
        .parse(&options, &source)
        .unwrap_or_else(|e| panic!("GLSL parse error in {src_path}: {e:?}"));

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let module_info = validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation error in {src_path}: {e}"));

    let spv_options = spv::Options {
        lang_version: (1, 6),
        flags: spv::WriterFlags::empty(),
        ..spv::Options::default()
    };
    let words = spv::write_vec(&module, &module_info, &spv_options, None)
        .unwrap_or_else(|e| panic!("SPIR-V codegen error in {src_path}: {e}"));

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let out_path = Path::new(&out_dir).join(out_name);
    fs::write(&out_path, bytes)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
}

fn main() {
    compile_glsl("shaders/triangle.vert", "triangle.vert.spv", ShaderStage::Vertex);
    compile_glsl("shaders/triangle.frag", "triangle.frag.spv", ShaderStage::Fragment);
}
