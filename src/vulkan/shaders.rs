use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use vk14::ash::{Instance, ext, vk};

use super::{
    CLUSTER_CULL_SPV, CULL_SPV, FRAG_CLOUD_SPV, FRAG_DEBUG_SPV, FRAG_FOLIAGE_SPV, FRAG_HOLO_SPV,
    FRAG_OCEAN_SPV, FRAG_OPENPBR_SPV, FRAG_TERRAIN_SPV, HIZ_SPV, MESH_SPV, OCEAN_FFT_SPV,
    SHADER_CACHE_DIR, SKY_FRAG_SPV, SKY_VERT_SPV, SPEED_BLUR_SPV, TASK_SPV, UI_FRAG_SPV,
    UI_VERT_SPV,
};

pub(super) fn fnv1a_hash(chunks: &[&[u8]]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in chunks {
        for &byte in *chunk {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}


pub(super) struct SceneShaders {
    pub(super) cull: vk::ShaderEXT,
    pub(super) task: vk::ShaderEXT,
    pub(super) mesh: vk::ShaderEXT,
    pub(super) frag_openpbr: vk::ShaderEXT,
    pub(super) frag_holo: vk::ShaderEXT,
    pub(super) frag_debug: vk::ShaderEXT,
    pub(super) frag_foliage: vk::ShaderEXT,
    pub(super) frag_cloud: vk::ShaderEXT,
    pub(super) frag_ocean: vk::ShaderEXT,
    pub(super) frag_terrain: vk::ShaderEXT,
    pub(super) ui_vert: vk::ShaderEXT,
    pub(super) ui_frag: vk::ShaderEXT,
    pub(super) sky_vert: vk::ShaderEXT,
    pub(super) sky_frag: vk::ShaderEXT,
    pub(super) cluster_cull: vk::ShaderEXT,
    pub(super) ocean_fft: vk::ShaderEXT,
    pub(super) hiz: vk::ShaderEXT,
    pub(super) speed_blur: vk::ShaderEXT,
}


pub(super) fn create_or_load_scene_shaders(
    instance: &Instance,
    physical_device: vk::PhysicalDevice,
    shader_object: &ext::shader_object::Device,
) -> Result<SceneShaders, String> {
    let start = Instant::now();

    let mut so_props = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
    let core_props = {
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut so_props);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
        props2.properties
    };

    let cache_hash = fnv1a_hash(&[
        &core_props.vendor_id.to_le_bytes(),
        &core_props.device_id.to_le_bytes(),
        &core_props.driver_version.to_le_bytes(),
        &so_props.shader_binary_uuid,
        &so_props.shader_binary_version.to_le_bytes(),
        CULL_SPV,
        TASK_SPV,
        MESH_SPV,
        FRAG_OPENPBR_SPV,
        FRAG_HOLO_SPV,
        FRAG_DEBUG_SPV,
        UI_VERT_SPV,
        UI_FRAG_SPV,
        SKY_VERT_SPV,
        SKY_FRAG_SPV,
        CLUSTER_CULL_SPV,
        OCEAN_FFT_SPV,
        FRAG_FOLIAGE_SPV,
        FRAG_CLOUD_SPV,
        FRAG_OCEAN_SPV,
        FRAG_TERRAIN_SPV,
        HIZ_SPV,
        SPEED_BLUR_SPV,
    ]);

    let cache_dir = PathBuf::from(SHADER_CACHE_DIR);
    let names = [
        "cull",
        "task",
        "mesh",
        "openpbr",
        "holo",
        "debug",
        "ui_vert",
        "ui_frag",
        "sky_vert",
        "sky_frag",
        "cluster_cull",
        "ocean_fft",
        "foliage",
        "cloud",
        "ocean",
        "terrain",
        "hiz",
        "speed_blur",
    ];
    let paths: [PathBuf; 18] =
        std::array::from_fn(|i| cache_dir.join(format!("scene_{cache_hash:016x}.{}.bin", names[i])));

    let comp_flags = vk14::ext::SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT;
    let ind_flags =
        vk14::ext::SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT | vk14::ext::SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT;

    let cached_bins: Option<Vec<Vec<u8>>> = paths.iter().map(fs::read).collect::<Result<_, _>>().ok();
    if let Some(bins) = cached_bins {
        let infos = [
            vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[0])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::TASK_EXT)
                .next_stage(vk::ShaderStageFlags::MESH_EXT)
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[1])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::MESH_EXT)
                .next_stage(vk::ShaderStageFlags::FRAGMENT)
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[2])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[3])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[4])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[5])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::VERTEX)
                .next_stage(vk::ShaderStageFlags::FRAGMENT)
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[6])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[7])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::VERTEX)
                .next_stage(vk::ShaderStageFlags::FRAGMENT)
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[8])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[9])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[10])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[11])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[12])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[13])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[14])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[15])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[16])
                .name(c"main"),
            vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::BINARY)
                .code(&bins[17])
                .name(c"main"),
        ];

        match unsafe { shader_object.create_shaders(&infos, None) } {
            Ok(s) => {
                let total_bin_bytes: usize = bins.iter().map(Vec::len).sum();
                tracing::info!(
                    cache_hit = true,
                    shader_count = 18,
                    shader_load_ms = format_args!("{:.3}", start.elapsed().as_secs_f64() * 1_000.0),
                    total_binary_bytes = total_bin_bytes,
                    "Loaded 18 native Shader Objects from disk cache (VK_SHADER_CODE_TYPE_BINARY_EXT)"
                );
                return Ok(SceneShaders {
                    cull: s[0],
                    task: s[1],
                    mesh: s[2],
                    frag_openpbr: s[3],
                    frag_holo: s[4],
                    frag_debug: s[5],
                    frag_foliage: s[12],
                    frag_cloud: s[13],
                    frag_ocean: s[14],
                    frag_terrain: s[15],
                    ui_vert: s[6],
                    ui_frag: s[7],
                    sky_vert: s[8],
                    sky_frag: s[9],
                    cluster_cull: s[10],
                    ocean_fft: s[11],
                    hiz: s[16],
                    speed_blur: s[17],
                });
            }
            Err((partial, err)) => {
                for sh in partial {
                    if sh != vk::ShaderEXT::null() {
                        unsafe { shader_object.destroy_shader(sh, None) };
                    }
                }
                tracing::warn!(?err, "Cached shader binaries rejected; recompiling from Slang SPIR-V");
            }
        }
    }

    // Compile linked Task + Mesh together, and independent Compute + 3 Fragment shaders so
    // `VkIndirectExecutionSetEXT` can freely swap Fragment shaders per-draw.
    let link_ind_flags = vk::ShaderCreateFlagsEXT::LINK_STAGE | ind_flags;
    let task_mesh = unsafe {
        shader_object.create_shaders(
            &[
                vk::ShaderCreateInfoEXT::default()
                    .flags(link_ind_flags)
                    .stage(vk::ShaderStageFlags::TASK_EXT)
                    .next_stage(vk::ShaderStageFlags::MESH_EXT)
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(TASK_SPV)
                    .name(c"main"),
                vk::ShaderCreateInfoEXT::default()
                    .flags(link_ind_flags)
                    .stage(vk::ShaderStageFlags::MESH_EXT)
                    .next_stage(vk::ShaderStageFlags::FRAGMENT)
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(MESH_SPV)
                    .name(c"main"),
            ],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(TASK+MESH) failed: {e:?}"))?;

    let singles = unsafe {
        shader_object.create_shaders(
            &[
                vk::ShaderCreateInfoEXT::default()
                    .flags(comp_flags)
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .next_stage(vk::ShaderStageFlags::empty())
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(CULL_SPV)
                    .name(c"main"),
                vk::ShaderCreateInfoEXT::default()
                    .flags(ind_flags)
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .next_stage(vk::ShaderStageFlags::empty())
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(FRAG_OPENPBR_SPV)
                    .name(c"main"),
                vk::ShaderCreateInfoEXT::default()
                    .flags(ind_flags)
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .next_stage(vk::ShaderStageFlags::empty())
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(FRAG_HOLO_SPV)
                    .name(c"main"),
                vk::ShaderCreateInfoEXT::default()
                    .flags(ind_flags)
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .next_stage(vk::ShaderStageFlags::empty())
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(FRAG_DEBUG_SPV)
                    .name(c"main"),
            ],
            None,
        )
    }
    .map_err(|(_, e)| {
        unsafe {
            shader_object.destroy_shader(task_mesh[0], None);
            shader_object.destroy_shader(task_mesh[1], None);
        }
        format!("vkCreateShadersEXT(COMPUTE+FRAGS) failed: {e:?}")
    })?;

    let ui_pair = unsafe {
        let ui_flags = vk::ShaderCreateFlagsEXT::LINK_STAGE | vk14::ext::SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT;
        shader_object.create_shaders(
            &[
                vk::ShaderCreateInfoEXT::default()
                    .flags(ui_flags)
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .next_stage(vk::ShaderStageFlags::FRAGMENT)
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(UI_VERT_SPV)
                    .name(c"main"),
                vk::ShaderCreateInfoEXT::default()
                    .flags(ui_flags)
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .next_stage(vk::ShaderStageFlags::empty())
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(UI_FRAG_SPV)
                    .name(c"main"),
            ],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(UI_VERT+UI_FRAG) failed: {e:?}"))?;

    let sky_pair = unsafe {
        let sky_flags = vk14::ext::SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT;
        shader_object.create_shaders(
            &[
                vk::ShaderCreateInfoEXT::default()
                    .flags(sky_flags)
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .next_stage(vk::ShaderStageFlags::FRAGMENT)
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(SKY_VERT_SPV)
                    .name(c"main"),
                vk::ShaderCreateInfoEXT::default()
                    .flags(sky_flags)
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .next_stage(vk::ShaderStageFlags::empty())
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(SKY_FRAG_SPV)
                    .name(c"main"),
            ],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(SKY_VERT+SKY_FRAG) failed: {e:?}"))?;

    let cluster_cull = unsafe {
        shader_object.create_shaders(
            &[vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(CLUSTER_CULL_SPV)
                .name(c"main")],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(CLUSTER_CULL) failed: {e:?}"))?[0];

    let ocean_fft = unsafe {
        shader_object.create_shaders(
            &[vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(OCEAN_FFT_SPV)
                .name(c"main")],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(OCEAN_FFT) failed: {e:?}"))?[0];

    let frag_foliage = unsafe {
        shader_object.create_shaders(
            &[vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(FRAG_FOLIAGE_SPV)
                .name(c"main")],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(FRAG_FOLIAGE) failed: {e:?}"))?[0];

    let frag_cloud = unsafe {
        shader_object.create_shaders(
            &[vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(FRAG_CLOUD_SPV)
                .name(c"main")],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(FRAG_CLOUD) failed: {e:?}"))?[0];

    let frag_ocean = unsafe {
        shader_object.create_shaders(
            &[vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(FRAG_OCEAN_SPV)
                .name(c"main")],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(FRAG_OCEAN) failed: {e:?}"))?[0];

    let frag_terrain = unsafe {
        shader_object.create_shaders(
            &[vk::ShaderCreateInfoEXT::default()
                .flags(ind_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(FRAG_TERRAIN_SPV)
                .name(c"main")],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(FRAG_TERRAIN) failed: {e:?}"))?[0];

    let hiz = unsafe {
        shader_object.create_shaders(
            &[vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(HIZ_SPV)
                .name(c"main")],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(HIZ) failed: {e:?}"))?[0];

    let speed_blur = unsafe {
        shader_object.create_shaders(
            &[vk::ShaderCreateInfoEXT::default()
                .flags(comp_flags)
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .next_stage(vk::ShaderStageFlags::empty())
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(SPEED_BLUR_SPV)
                .name(c"main")],
            None,
        )
    }
    .map_err(|(_, e)| format!("vkCreateShadersEXT(SPEED_BLUR) failed: {e:?}"))?[0];

    let out = SceneShaders {
        cull: singles[0],
        task: task_mesh[0],
        mesh: task_mesh[1],
        frag_openpbr: singles[1],
        frag_holo: singles[2],
        frag_debug: singles[3],
        frag_foliage,
        frag_cloud,
        frag_ocean,
        frag_terrain,
        ui_vert: ui_pair[0],
        ui_frag: ui_pair[1],
        sky_vert: sky_pair[0],
        sky_frag: sky_pair[1],
        cluster_cull,
        ocean_fft,
        hiz,
        speed_blur,
    };

    let all_handles = [
        out.cull,
        out.task,
        out.mesh,
        out.frag_openpbr,
        out.frag_holo,
        out.frag_debug,
        out.ui_vert,
        out.ui_frag,
        out.sky_vert,
        out.sky_frag,
        out.cluster_cull,
        out.ocean_fft,
        out.frag_foliage,
        out.frag_cloud,
        out.frag_ocean,
        out.frag_terrain,
        out.hiz,
        out.speed_blur,
    ];
    let mut total_bin_bytes = 0usize;
    if fs::create_dir_all(&cache_dir).is_ok() {
        for (i, &sh) in all_handles.iter().enumerate() {
            if let Ok(bin) = unsafe { shader_object.get_shader_binary_data(sh) } {
                total_bin_bytes += bin.len();
                let _ = fs::write(&paths[i], &bin);
            }
        }
    }

    tracing::info!(
        cache_hit = false,
        shader_count = 6,
        shader_load_ms = format_args!("{:.3}", start.elapsed().as_secs_f64() * 1_000.0),
        total_binary_bytes = total_bin_bytes,
        "Compiled 6 Slang SPIR-V 1.6 Shader Objects and saved native binaries"
    );

    Ok(out)
}

pub(super) unsafe fn destroy_scene_shaders(
    shader_object: &ext::shader_object::Device,
    shaders: &SceneShaders,
) {
    unsafe {
        shader_object.destroy_shader(shaders.speed_blur, None);
        shader_object.destroy_shader(shaders.hiz, None);
        shader_object.destroy_shader(shaders.frag_terrain, None);
        shader_object.destroy_shader(shaders.frag_ocean, None);
        shader_object.destroy_shader(shaders.frag_cloud, None);
        shader_object.destroy_shader(shaders.frag_foliage, None);
        shader_object.destroy_shader(shaders.ocean_fft, None);
        shader_object.destroy_shader(shaders.cluster_cull, None);
        shader_object.destroy_shader(shaders.sky_frag, None);
        shader_object.destroy_shader(shaders.sky_vert, None);
        shader_object.destroy_shader(shaders.ui_frag, None);
        shader_object.destroy_shader(shaders.ui_vert, None);
        shader_object.destroy_shader(shaders.frag_debug, None);
        shader_object.destroy_shader(shaders.frag_holo, None);
        shader_object.destroy_shader(shaders.frag_openpbr, None);
        shader_object.destroy_shader(shaders.mesh, None);
        shader_object.destroy_shader(shaders.task, None);
        shader_object.destroy_shader(shaders.cull, None);
    }
}

