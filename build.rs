use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::Path;

use naga::ShaderStage;
use naga::back::spv;
use naga::front::glsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};

// SPIR-V opcodes & constants used by the SPV_EXT_descriptor_heap + SPV_KHR_untyped_pointers lowering pass
const OP_NAME: u16 = 5;
const OP_EXTENSION: u16 = 10;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_DECORATE_ID: u16 = 332;

// SPV_KHR_untyped_pointers (spirv 1.4.341+)
const CAP_UNTYPED_POINTERS_KHR: u32 = 4473;
const OP_TYPE_UNTYPED_POINTER_KHR: u16 = 4417;
const OP_UNTYPED_VARIABLE_KHR: u16 = 4418;
const OP_UNTYPED_ACCESS_CHAIN_KHR: u16 = 4419;

// SPV_EXT_descriptor_heap (spirv 1.4.341+)
const CAP_DESCRIPTOR_HEAP_EXT: u32 = 5128;
const BUILTIN_SAMPLER_HEAP_EXT: u32 = 5122;
const BUILTIN_RESOURCE_HEAP_EXT: u32 = 5123;
const DEC_ARRAY_STRIDE_ID_EXT: u32 = 5124;
const OP_TYPE_BUFFER_EXT: u16 = 5115;
const OP_BUFFER_POINTER_EXT: u16 = 5119;
const OP_CONSTANT_SIZE_OF_EXT: u16 = 5129;

const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_STORAGE_BUFFER: u32 = 12;

#[derive(Clone)]
struct Inst {
    op: u16,
    args: Vec<u32>,
}

impl Inst {
    fn new(op: u16, args: Vec<u32>) -> Self {
        Self { op, args }
    }

    fn emit(&self, out: &mut Vec<u32>) {
        let wc = (self.args.len() + 1) as u32;
        out.push((wc << 16) | u32::from(self.op));
        out.extend_from_slice(&self.args);
    }
}

fn encode_spv_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn parse_spv(words: &[u32]) -> Vec<Inst> {
    let mut insts = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xffff) as u16;
        assert!(wc >= 1 && i + wc <= words.len(), "Malformed SPIR-V stream");
        insts.push(Inst {
            op,
            args: words[i + 1..i + wc].to_vec(),
        });
        i += wc;
    }
    insts
}

#[derive(Clone, Copy)]
enum LoweredResourceKind {
    StorageBuffer { struct_ty: u32 },
    SampledImage { image_ty: u32 },
    Sampler { sampler_ty: u32 },
}

struct LoweredBinding {
    kind: LoweredResourceKind,
    pc_field_idx: u32,
}

/// Lowers Naga's legacy `set = 0, binding = 0..4` SPIR-V declarations into native
/// `SPV_EXT_descriptor_heap` + `SPV_KHR_untyped_pointers` instructions:
/// - Eliminates ALL `DescriptorSet` and `Binding` decorations and old resource `OpVariable`s.
/// - Declares `BuiltIn ResourceHeapEXT` and `BuiltIn SamplerHeapEXT` via `OpUntypedVariableKHR`.
/// - Queries hardware descriptor strides via `OpConstantSizeOfEXT` + `ArrayStrideIdEXT`.
/// - Indexes heaps dynamically using push-constant indices via `OpUntypedAccessChainKHR`,
///   `OpBufferPointerEXT` (for storage buffers), and direct `OpLoad` (for images & samplers).
/// - Requires ZERO `VkShaderDescriptorSetAndBindingMappingInfoEXT` on the Vulkan host!
fn lower_to_untyped_descriptor_heap(words: Vec<u32>, src_path: &str) -> Vec<u32> {
    let insts = parse_spv(&words);
    let mut next_id = words[3];
    let mut alloc_id = || -> u32 {
        let id = next_id;
        next_id += 1;
        id
    };

    // Inspect existing types, bindings, and global variables
    let mut bindings: HashMap<u32, u32> = HashMap::new();
    let mut ptr_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut struct_fields: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut image_types: HashSet<u32> = HashSet::new();
    let mut sampler_types: HashSet<u32> = HashSet::new();
    let mut u32_ty: Option<u32> = None;
    let mut pc_var: Option<(u32, u32)> = None; // (var_id, pointee_ty)

    for inst in &insts {
        match inst.op {
            OP_DECORATE if inst.args.len() >= 3 && inst.args[1] == DEC_BINDING => {
                bindings.insert(inst.args[0], inst.args[2]);
            }
            OP_TYPE_INT if inst.args.len() == 3 && inst.args[1] == 32 && inst.args[2] == 0 => {
                u32_ty = Some(inst.args[0]);
            }
            OP_TYPE_IMAGE => {
                image_types.insert(inst.args[0]);
            }
            OP_TYPE_SAMPLER => {
                sampler_types.insert(inst.args[0]);
            }
            OP_TYPE_STRUCT => {
                struct_fields.insert(inst.args[0], inst.args[1..].to_vec());
            }
            OP_TYPE_POINTER if inst.args.len() == 3 => {
                ptr_types.insert(inst.args[0], (inst.args[1], inst.args[2]));
            }
            _ => {}
        }
    }

    let mut lowered_vars: HashMap<u32, LoweredBinding> = HashMap::new();
    let mut need_resource_heap = false;
    let mut need_sampler_heap = false;
    let mut need_storage_buffer = false;
    let mut used_image_types: BTreeMap<u32, (u32, u32)> = BTreeMap::new(); // img_ty -> (sz_id, arr_ty_id)
    let mut used_sampler_types: BTreeMap<u32, (u32, u32)> = BTreeMap::new(); // samp_ty -> (sz_id, arr_ty_id)

    for inst in &insts {
        if inst.op == OP_FUNCTION {
            break;
        }
        if inst.op == OP_VARIABLE && inst.args.len() >= 3 {
            let ptr_ty = inst.args[0];
            let var_id = inst.args[1];
            let sc = inst.args[2];
            let Some(&(_, pointee_ty)) = ptr_types.get(&ptr_ty) else {
                continue;
            };
            if sc == SC_PUSH_CONSTANT {
                pc_var = Some((var_id, pointee_ty));
                continue;
            }
            if let Some(&binding) = bindings.get(&var_id) {
                // Map binding -> member index in FrameConstants:
                //   0: mvp, 1: model, 2: time,
                //   3: vertex_desc_idx (binding 0),
                //   4: albedo_desc_idx (binding 1),
                //   5: arm_desc_idx    (binding 2),
                //   6: normal_desc_idx (binding 3),
                //   7: sampler_desc_idx (binding 4)
                let pc_field_idx = match binding {
                    0 => 3,
                    1 => 4,
                    2 => 5,
                    3 => 6,
                    4 => 7,
                    other => panic!("Unsupported binding {other} in {src_path}"),
                };

                if sc == SC_STORAGE_BUFFER {
                    need_resource_heap = true;
                    need_storage_buffer = true;
                    lowered_vars.insert(
                        var_id,
                        LoweredBinding {
                            kind: LoweredResourceKind::StorageBuffer {
                                struct_ty: pointee_ty,
                            },
                            pc_field_idx,
                        },
                    );
                } else if sc == SC_UNIFORM_CONSTANT && image_types.contains(&pointee_ty) {
                    need_resource_heap = true;
                    used_image_types.entry(pointee_ty).or_insert((0, 0));
                    lowered_vars.insert(
                        var_id,
                        LoweredBinding {
                            kind: LoweredResourceKind::SampledImage {
                                image_ty: pointee_ty,
                            },
                            pc_field_idx,
                        },
                    );
                } else if sc == SC_UNIFORM_CONSTANT && sampler_types.contains(&pointee_ty) {
                    need_sampler_heap = true;
                    used_sampler_types.entry(pointee_ty).or_insert((0, 0));
                    lowered_vars.insert(
                        var_id,
                        LoweredBinding {
                            kind: LoweredResourceKind::Sampler {
                                sampler_ty: pointee_ty,
                            },
                            pc_field_idx,
                        },
                    );
                }
            }
        }
    }

    if lowered_vars.is_empty() {
        return words;
    }

    let u32_ty = u32_ty.unwrap_or_else(|| panic!("Expected u32 OpTypeInt in {src_path}"));
    let (pc_var_id, pc_pointee_ty) =
        pc_var.unwrap_or_else(|| panic!("Expected PushConstant OpVariable in {src_path}"));

    // Naga wraps push_constant structs inside a 1-field Block struct; detect automatically.
    let pc_is_wrapped = struct_fields
        .get(&pc_pointee_ty)
        .is_some_and(|f| f.len() == 1 && struct_fields.contains_key(&f[0]));

    // Allocate new SPIR-V IDs
    let ptr_uc_untyped = alloc_id();
    let ptr_pc_u32 = alloc_id();
    let resource_heap_var = need_resource_heap.then(&mut alloc_id);
    let sampler_heap_var = need_sampler_heap.then(&mut alloc_id);

    let (ptr_ssbo_untyped, buf_desc_ty, buf_desc_sz, buf_arr_ty) = if need_storage_buffer {
        (
            Some(alloc_id()),
            Some(alloc_id()),
            Some(alloc_id()),
            Some(alloc_id()),
        )
    } else {
        (None, None, None, None)
    };

    for (_, pair) in used_image_types.iter_mut() {
        *pair = (alloc_id(), alloc_id());
    }
    for (_, pair) in used_sampler_types.iter_mut() {
        *pair = (alloc_id(), alloc_id());
    }

    // Collect needed u32 constant indices for push constant member access
    let mut needed_u32_consts: BTreeMap<u32, u32> = BTreeMap::new();
    if pc_is_wrapped {
        needed_u32_consts.insert(0, 0);
    }
    for lb in lowered_vars.values() {
        needed_u32_consts.insert(lb.pc_field_idx, 0);
    }
    for id in needed_u32_consts.values_mut() {
        *id = alloc_id();
    }

    // Find insertion anchor positions in the parsed stream
    let last_cap_idx = insts
        .iter()
        .rposition(|i| i.op == OP_CAPABILITY)
        .expect("SPIR-V missing OpCapability");
    let first_fn_idx = insts
        .iter()
        .position(|i| i.op == OP_FUNCTION)
        .expect("SPIR-V missing OpFunction");
    let last_annot_idx = insts[..first_fn_idx]
        .iter()
        .rposition(|i| matches!(i.op, OP_DECORATE | OP_MEMBER_DECORATE | OP_DECORATE_ID))
        .expect("SPIR-V missing annotations");

    let mut out_insts: Vec<Inst> = Vec::with_capacity(insts.len() + 64);

    for (idx, inst) in insts.iter().enumerate() {
        // 1. Insert new types, constants, and heap variables immediately before the first OpFunction
        if idx == first_fn_idx {
            out_insts.push(Inst::new(
                OP_TYPE_UNTYPED_POINTER_KHR,
                vec![ptr_uc_untyped, SC_UNIFORM_CONSTANT],
            ));
            out_insts.push(Inst::new(
                OP_TYPE_POINTER,
                vec![ptr_pc_u32, SC_PUSH_CONSTANT, u32_ty],
            ));
            if let (Some(ptr_ssbo), Some(buf_ty), Some(buf_sz), Some(buf_arr)) =
                (ptr_ssbo_untyped, buf_desc_ty, buf_desc_sz, buf_arr_ty)
            {
                out_insts.push(Inst::new(
                    OP_TYPE_UNTYPED_POINTER_KHR,
                    vec![ptr_ssbo, SC_STORAGE_BUFFER],
                ));
                out_insts.push(Inst::new(
                    OP_TYPE_BUFFER_EXT,
                    vec![buf_ty, SC_STORAGE_BUFFER],
                ));
                out_insts.push(Inst::new(
                    OP_CONSTANT_SIZE_OF_EXT,
                    vec![u32_ty, buf_sz, buf_ty],
                ));
                out_insts.push(Inst::new(OP_TYPE_RUNTIME_ARRAY, vec![buf_arr, buf_ty]));
            }
            for (&img_ty, &(sz_id, arr_ty_id)) in &used_image_types {
                out_insts.push(Inst::new(
                    OP_CONSTANT_SIZE_OF_EXT,
                    vec![u32_ty, sz_id, img_ty],
                ));
                out_insts.push(Inst::new(OP_TYPE_RUNTIME_ARRAY, vec![arr_ty_id, img_ty]));
            }
            for (&samp_ty, &(sz_id, arr_ty_id)) in &used_sampler_types {
                out_insts.push(Inst::new(
                    OP_CONSTANT_SIZE_OF_EXT,
                    vec![u32_ty, sz_id, samp_ty],
                ));
                out_insts.push(Inst::new(OP_TYPE_RUNTIME_ARRAY, vec![arr_ty_id, samp_ty]));
            }
            for (&val, &const_id) in &needed_u32_consts {
                out_insts.push(Inst::new(OP_CONSTANT, vec![u32_ty, const_id, val]));
            }
            if let Some(rh) = resource_heap_var {
                out_insts.push(Inst::new(
                    OP_UNTYPED_VARIABLE_KHR,
                    vec![ptr_uc_untyped, rh, SC_UNIFORM_CONSTANT],
                ));
            }
            if let Some(sh) = sampler_heap_var {
                out_insts.push(Inst::new(
                    OP_UNTYPED_VARIABLE_KHR,
                    vec![ptr_uc_untyped, sh, SC_UNIFORM_CONSTANT],
                ));
            }
        }

        // 2. Drop legacy OpName / OpDecorate / OpVariable for lowered resources
        if idx < first_fn_idx {
            if inst.op == OP_NAME && !inst.args.is_empty() && lowered_vars.contains_key(&inst.args[0])
            {
                continue;
            }
            if inst.op == OP_DECORATE
                && !inst.args.is_empty()
                && lowered_vars.contains_key(&inst.args[0])
            {
                // Still emit new annotations if this happened to be the last annotation instruction
                if idx == last_annot_idx {
                    emit_new_annotations(
                        &mut out_insts,
                        resource_heap_var,
                        sampler_heap_var,
                        buf_arr_ty.zip(buf_desc_sz),
                        &used_image_types,
                        &used_sampler_types,
                    );
                }
                continue;
            }
            if inst.op == OP_VARIABLE
                && inst.args.len() >= 2
                && lowered_vars.contains_key(&inst.args[1])
            {
                continue;
            }
        }

        // 3. Rewrite OpEntryPoint interface list (drop legacy vars, add heaps + push constants)
        if inst.op == OP_ENTRY_POINT {
            // OpEntryPoint: [exec_model, entry_fn, name_words..., interface_ids...]
            let mut name_end = 2;
            while name_end < inst.args.len() {
                let w = inst.args[name_end];
                name_end += 1;
                if w.to_le_bytes().contains(&0) {
                    break;
                }
            }
            let mut new_args = inst.args[..name_end].to_vec();
            let mut seen: HashSet<u32> = HashSet::new();
            for &id in &inst.args[name_end..] {
                if !lowered_vars.contains_key(&id) && seen.insert(id) {
                    new_args.push(id);
                }
            }
            if seen.insert(pc_var_id) {
                new_args.push(pc_var_id);
            }
            if let Some(rh) = resource_heap_var
                && seen.insert(rh)
            {
                new_args.push(rh);
            }
            if let Some(sh) = sampler_heap_var
                && seen.insert(sh)
            {
                new_args.push(sh);
            }
            out_insts.push(Inst::new(OP_ENTRY_POINT, new_args));
            continue;
        }

        // 4. Rewrite function-body resource accesses
        if idx >= first_fn_idx {
            // 4a. StorageBuffer OpAccessChain -> OpUntypedAccessChainKHR(ResourceHeapEXT) + OpBufferPointerEXT + OpUntypedAccessChainKHR
            if matches!(inst.op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                && inst.args.len() >= 3
                && let Some(lb) = lowered_vars.get(&inst.args[2])
                && let LoweredResourceKind::StorageBuffer { struct_ty } = lb.kind
            {
                let orig_res_id = inst.args[1];
                let orig_indices = &inst.args[3..];
                let pc_idx_ptr = alloc_id();
                let heap_idx = alloc_id();
                let slot_ptr = alloc_id();
                let buf_ptr = alloc_id();

                let mut pc_ac = vec![ptr_pc_u32, pc_idx_ptr, pc_var_id];
                if pc_is_wrapped {
                    pc_ac.push(needed_u32_consts[&0]);
                }
                pc_ac.push(needed_u32_consts[&lb.pc_field_idx]);
                out_insts.push(Inst::new(OP_ACCESS_CHAIN, pc_ac));
                out_insts.push(Inst::new(OP_LOAD, vec![u32_ty, heap_idx, pc_idx_ptr]));

                out_insts.push(Inst::new(
                    OP_UNTYPED_ACCESS_CHAIN_KHR,
                    vec![
                        ptr_uc_untyped,
                        slot_ptr,
                        buf_arr_ty.unwrap(),
                        resource_heap_var.unwrap(),
                        heap_idx,
                    ],
                ));
                out_insts.push(Inst::new(
                    OP_BUFFER_POINTER_EXT,
                    vec![ptr_ssbo_untyped.unwrap(), buf_ptr, slot_ptr],
                ));

                let mut elem_ac = vec![
                    ptr_ssbo_untyped.unwrap(),
                    orig_res_id,
                    struct_ty,
                    buf_ptr,
                ];
                elem_ac.extend_from_slice(orig_indices);
                out_insts.push(Inst::new(OP_UNTYPED_ACCESS_CHAIN_KHR, elem_ac));
                continue;
            }

            // 4b. UniformConstant Image/Sampler OpLoad -> OpUntypedAccessChainKHR(ResourceHeapEXT/SamplerHeapEXT) + OpLoad
            if inst.op == OP_LOAD
                && inst.args.len() >= 3
                && let Some(lb) = lowered_vars.get(&inst.args[2])
            {
                let (heap_var, arr_ty) = match lb.kind {
                    LoweredResourceKind::SampledImage { image_ty } => (
                        resource_heap_var.unwrap(),
                        used_image_types[&image_ty].1,
                    ),
                    LoweredResourceKind::Sampler { sampler_ty } => (
                        sampler_heap_var.unwrap(),
                        used_sampler_types[&sampler_ty].1,
                    ),
                    LoweredResourceKind::StorageBuffer { .. } => {
                        panic!("Unexpected direct OpLoad on StorageBuffer in {src_path}")
                    }
                };

                let pc_idx_ptr = alloc_id();
                let heap_idx = alloc_id();
                let slot_ptr = alloc_id();

                let mut pc_ac = vec![ptr_pc_u32, pc_idx_ptr, pc_var_id];
                if pc_is_wrapped {
                    pc_ac.push(needed_u32_consts[&0]);
                }
                pc_ac.push(needed_u32_consts[&lb.pc_field_idx]);
                out_insts.push(Inst::new(OP_ACCESS_CHAIN, pc_ac));
                out_insts.push(Inst::new(OP_LOAD, vec![u32_ty, heap_idx, pc_idx_ptr]));

                out_insts.push(Inst::new(
                    OP_UNTYPED_ACCESS_CHAIN_KHR,
                    vec![ptr_uc_untyped, slot_ptr, arr_ty, heap_var, heap_idx],
                ));

                let mut new_load = vec![inst.args[0], inst.args[1], slot_ptr];
                new_load.extend_from_slice(&inst.args[3..]);
                out_insts.push(Inst::new(OP_LOAD, new_load));
                continue;
            }
        }

        // Emit original instruction unchanged
        out_insts.push(inst.clone());

        // 5. After last OpCapability, emit new capabilities & extensions
        if idx == last_cap_idx {
            out_insts.push(Inst::new(OP_CAPABILITY, vec![CAP_UNTYPED_POINTERS_KHR]));
            out_insts.push(Inst::new(OP_CAPABILITY, vec![CAP_DESCRIPTOR_HEAP_EXT]));
            out_insts.push(Inst::new(
                OP_EXTENSION,
                encode_spv_string("SPV_KHR_untyped_pointers"),
            ));
            out_insts.push(Inst::new(
                OP_EXTENSION,
                encode_spv_string("SPV_EXT_descriptor_heap"),
            ));
        }

        // 6. After last annotation, emit BuiltIn ResourceHeapEXT / SamplerHeapEXT & ArrayStrideIdEXT
        if idx == last_annot_idx {
            emit_new_annotations(
                &mut out_insts,
                resource_heap_var,
                sampler_heap_var,
                buf_arr_ty.zip(buf_desc_sz),
                &used_image_types,
                &used_sampler_types,
            );
        }
    }

    // Sanity check: guarantee zero DescriptorSet or Binding decorations remain
    for inst in &out_insts {
        if inst.op == OP_DECORATE
            && inst.args.len() >= 2
            && (inst.args[1] == DEC_DESCRIPTOR_SET || inst.args[1] == DEC_BINDING)
        {
            panic!(
                "Residual DescriptorSet/Binding decoration on %{} in {src_path}!",
                inst.args[0]
            );
        }
    }

    let mut out_words = Vec::with_capacity(words.len() + 128);
    out_words.extend_from_slice(&words[..5]);
    out_words[3] = next_id;
    for inst in &out_insts {
        inst.emit(&mut out_words);
    }
    out_words
}

fn emit_new_annotations(
    out_insts: &mut Vec<Inst>,
    resource_heap_var: Option<u32>,
    sampler_heap_var: Option<u32>,
    buf_arr_stride: Option<(u32, u32)>,
    used_image_types: &BTreeMap<u32, (u32, u32)>,
    used_sampler_types: &BTreeMap<u32, (u32, u32)>,
) {
    if let Some(rh) = resource_heap_var {
        out_insts.push(Inst::new(
            OP_DECORATE,
            vec![rh, DEC_BUILTIN, BUILTIN_RESOURCE_HEAP_EXT],
        ));
    }
    if let Some(sh) = sampler_heap_var {
        out_insts.push(Inst::new(
            OP_DECORATE,
            vec![sh, DEC_BUILTIN, BUILTIN_SAMPLER_HEAP_EXT],
        ));
    }
    if let Some((arr_ty, sz_id)) = buf_arr_stride {
        out_insts.push(Inst::new(
            OP_DECORATE_ID,
            vec![arr_ty, DEC_ARRAY_STRIDE_ID_EXT, sz_id],
        ));
    }
    for &(sz_id, arr_ty) in used_image_types.values() {
        out_insts.push(Inst::new(
            OP_DECORATE_ID,
            vec![arr_ty, DEC_ARRAY_STRIDE_ID_EXT, sz_id],
        ));
    }
    for &(sz_id, arr_ty) in used_sampler_types.values() {
        out_insts.push(Inst::new(
            OP_DECORATE_ID,
            vec![arr_ty, DEC_ARRAY_STRIDE_ID_EXT, sz_id],
        ));
    }
}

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
    let raw_words = spv::write_vec(&module, &module_info, &spv_options, None)
        .unwrap_or_else(|e| panic!("SPIR-V codegen error in {src_path}: {e}"));

    let words = lower_to_untyped_descriptor_heap(raw_words, src_path);

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let out_path = Path::new(&out_dir).join(out_name);
    fs::write(&out_path, bytes)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
}

fn main() {
    compile_glsl("shaders/cube.vert", "cube.vert.spv", ShaderStage::Vertex);
    compile_glsl("shaders/cube.frag", "cube.frag.spv", ShaderStage::Fragment);
}
