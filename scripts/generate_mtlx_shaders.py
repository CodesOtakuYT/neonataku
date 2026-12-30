"""Generate MaterialX 1.39 OpenPBR Slang baseline shaders via PyMaterialXGenSlang
and adapt them to Neonataku's Vulkan 1.4 architecture (VK_EXT_descriptor_heap +
SPV_EXT_descriptor_heap + SPV_KHR_untyped_pointers + VK_EXT_shader_object +
vkCmdPushDataEXT + native Slang DescriptorHandle<T> compiled by slangc).
"""

import re
from pathlib import Path

import MaterialX as mx
import MaterialX.PyMaterialXGenShader as mx_gen
import MaterialX.PyMaterialXGenSlang as mx_slang

ROOT = Path(__file__).resolve().parent.parent
MTLX_PATH = ROOT / "materials" / "neon_cube.mtlx"
RAW_DIR = ROOT / "materials" / "generated"
SHADERS_DIR = ROOT / "shaders"


def read_mtlx_float(node: mx.Node, name: str, default: float) -> float:
    inp = node.getInput(name)
    if inp is not None:
        val = inp.getValue()
        if val is not None:
            return float(val)
    return default


def adapt_vertex_shader() -> str:
    """Adapt MaterialX Slang vertex interface to native Slang DescriptorHandle<T> + Push Data."""
    return """// Adapted from MaterialX 1.39.6 OpenPBR Slang vertex shader (materials/generated/open_pbr_cube.vert.slang)
// for Neonataku's Vulkan 1.4 architecture:
//   - Programmable vertex pulling directly from ResourceHeapEXT via native Slang DescriptorHandle<T>
//     (compiled with -capability spvDescriptorHeapEXT -> SPV_EXT_descriptor_heap + SPV_KHR_untyped_pointers)
//   - Transforms & heap indices pushed inline via vkCmdPushDataEXT (no UBO, no VkPipelineLayout, no descriptor mapping)
//   - Full world-space TBN frame (normal, tangent, bitangent) for MaterialX OpenPBR normalmap & GGX

struct Vertex
{
    float3 position;
    float _pad0;
    float3 normal;
    float _pad1;
    float3 tangent;
    float _pad2;
    float2 uv;
    float2 _pad3;
    float4 color;
};

struct FrameConstants
{
    column_major float4x4 mvp;
    column_major float4x4 model;
    uint64_t vertices_bda;
    uint64_t meshlets_bda;
    uint64_t tri_indices_bda;
    uint meshlet_count;
    float time;
    uint albedo_desc_idx;
    uint arm_desc_idx;
    uint normal_desc_idx;
    uint sampler_desc_idx;
};

[[vk::push_constant]]
FrameConstants pc;

struct VertexData
{
    float4 SV_Position : SV_Position;
    [[vk::location(0)]] float3 normalWorld : NORMAL0;
    [[vk::location(1)]] float3 tangentWorld : TANGENT0;
    [[vk::location(2)]] float3 bitangentWorld : BINORMAL0;
    [[vk::location(3)]] float3 positionWorld : POSITION1;
    [[vk::location(4)]] float2 texcoord_0 : TEXCOORD0;
    [[vk::location(5)]] float3 color : COLOR0;
};

[shader("vertex")]
VertexData main(uint vertexIndex : SV_VertexID)
{
    DescriptorHandle<StructuredBuffer<Vertex>> vertexBuf =
        DescriptorHandle<StructuredBuffer<Vertex>>(uint2(pc.vertex_desc_idx, 0));
    Vertex v = (*vertexBuf)[vertexIndex];

    float4 h_pos_world = mul(pc.model, float4(v.position, 1.0));
    float3x3 normal_mat = (float3x3)pc.model;

    VertexData out_vd;
    out_vd.SV_Position = mul(pc.mvp, float4(v.position, 1.0));
    out_vd.normalWorld = normalize(mul(normal_mat, v.normal));
    out_vd.tangentWorld = normalize(mul(normal_mat, v.tangent));
    out_vd.bitangentWorld = cross(out_vd.normalWorld, out_vd.tangentWorld);
    out_vd.positionWorld = h_pos_world.xyz;
    out_vd.texcoord_0 = v.uv;
    out_vd.color = v.color.rgb;
    return out_vd;
}
"""


def adapt_fragment_shader(raw_frag: str, surface_node: mx.Node) -> str:
    """Adapt MaterialX 1.39.6 SlangShaderGenerator OpenPBR fragment shader to native Slang
    DescriptorHandle<T> + Push Data while preserving 100% of MaterialX's generated OpenPBR v1.1.2
    BSDF library & graph evaluation.
    """
    src = raw_frag.replace("\r\n", "\n")

    # Extract MaterialX generated Slang library + NG_open_pbr_surface_surfaceshader:
    # starts at "#define M_FLOAT_EPS" and ends right before '[shader("fragment")]'
    lib_start = src.index("#define M_FLOAT_EPS")
    main_start = src.index('\n[shader("fragment")]\n')
    mtlx_body = src[lib_start:main_start]

    # 1. Remove unused SamplerTexture2D helpers (we sample directly via DescriptorHandle<Sampler2D>)
    mtlx_body = re.sub(
        r"float3 mx_latlong_map_lookup\([\s\S]*?\n\}\n",
        "",
        mtlx_body,
    )
    mtlx_body = re.sub(
        r"void mx_image_color3\([\s\S]*?\n\}\n",
        "",
        mtlx_body,
    )
    mtlx_body = re.sub(
        r"void mx_image_vector3\([\s\S]*?\n\}\n",
        "",
        mtlx_body,
    )

    # 2. Replace u_lightData[] lookup with a 2-light physical studio rig
    #    (warm key light + cool cyan/indigo rim fill light)
    mtlx_body = mtlx_body.replace(
        "u_lightData[activeLightIndex]",
        "mx_get_light(activeLightIndex)",
    )

    # 3. Wire MaterialX's environment hooks to our real HDR prefiltered TextureCube + Split-Sum BRDF LUT
    #    sampled directly from bindless VK_EXT_descriptor_heap (ResourceHeapEXT)!
    mtlx_body = mtlx_body.replace(
        """float3 mx_environment_radiance(float3 N, float3 V, float3 X, float2 roughness, int distribution, FresnelData fd)
{
    return float3(0.0);
}""",
        """float3 mx_environment_radiance(float3 N, float3 V, float3 X, float2 roughness, int distribution, FresnelData fd)
{
    SceneGlobals g = *pc.globals;
    N = mx_forward_facing_normal(N, V);
    float NdotV = clamp(dot(N, V), M_FLOAT_EPS, 1.0);
    float rough = clamp(mx_average_alpha(roughness), 0.0, 1.0);
    float3 R = reflect(-V, N);

    DescriptorHandle<TextureCube> envCube = DescriptorHandle<TextureCube>(uint2(g.env_cubemap_idx, 0));
    DescriptorHandle<Texture2D> brdfLut = DescriptorHandle<Texture2D>(uint2(g.brdf_lut_idx, 0));
    DescriptorHandle<SamplerState> linearSamp = DescriptorHandle<SamplerState>(uint2(g.sampler_desc_idx, 0));

    float3 prefiltered = (*envCube).SampleLevel(*linearSamp, R, rough * 5.0).rgb;
    float2 brdf = (*brdfLut).SampleLevel(*linearSamp, clamp(float2(NdotV, rough), 0.01, 0.99), 0.0).rg;
    float3 F = mx_compute_fresnel(NdotV, fd);
    float3 comp = mx_ggx_energy_compensation(NdotV, rough, fd);
    return prefiltered * (F * brdf.x + brdf.y) * comp;
}""",
    )

    mtlx_body = mtlx_body.replace(
        """float3 mx_environment_irradiance(float3 N)
{
    return float3(0.0);
}""",
        """float3 mx_environment_irradiance(float3 N)
{
    SceneGlobals g = *pc.globals;
    DescriptorHandle<TextureCube> envCube = DescriptorHandle<TextureCube>(uint2(g.env_cubemap_idx, 0));
    DescriptorHandle<SamplerState> linearSamp = DescriptorHandle<SamplerState>(uint2(g.sampler_desc_idx, 0));
    return (*envCube).SampleLevel(*linearSamp, N, 5.0).rgb * 0.85;
}""",
    )

    # 4. Read authored OpenPBR parameters straight from materials/neon_cube.mtlx
    base_weight = read_mtlx_float(surface_node, "base_weight", 1.0)
    specular_weight = read_mtlx_float(surface_node, "specular_weight", 1.0)
    specular_ior = read_mtlx_float(surface_node, "specular_ior", 1.5)
    coat_weight = read_mtlx_float(surface_node, "coat_weight", 0.65)
    coat_roughness = read_mtlx_float(surface_node, "coat_roughness", 0.08)
    coat_ior = read_mtlx_float(surface_node, "coat_ior", 1.5)

    header = """// Adapted from MaterialX 1.39.6 OpenPBR Surface v1.1.2 Slang backend (materials/generated/open_pbr_cube.frag.slang)
// for Neonataku's Vulkan 1.4 architecture:
//   - Native Slang DescriptorHandle<Texture2D> / DescriptorHandle<SamplerState> compiled with -capability spvDescriptorHeapEXT
//     (zero VkShaderDescriptorSetAndBindingMappingInfoEXT, zero UBOs, zero VkPipelineLayout, zero SPIR-V rewriting!)
//   - Frame data & heap indices pushed inline via vkCmdPushDataEXT
//   - Preserves MaterialX's full generated OpenPBR Slang BSDF evaluation verbatim

struct BSDF { float3 response; float3 throughput; };
#define EDF float3
struct VDF { float3 response; float3 throughput; };
struct surfaceshader { float3 color; float3 transparency; };
struct volumeshader { float3 color; float3 transparency; };
struct displacementshader { float3 offset; float scale; };
struct lightshader { float3 intensity; float3 direction; };
#define material surfaceshader

#define MAX_LIGHT_SOURCES 2

struct LightData
{
    int type;
    float3 direction;
    float3 color;
    float intensity;
};

LightData mx_get_light(int idx)
{
    LightData l;
    l.type = 1;
    if (idx == 0)
    {
        l.direction = normalize(float3(-0.55, -0.72, -0.82));
        l.color = float3(1.0, 0.96, 0.90);
        l.intensity = 5.2;
        return l;
    }
    l.direction = normalize(float3(0.78, -0.25, -0.45));
    l.color = float3(0.50, 0.78, 1.0);
    l.intensity = 2.4;
    return l;
}

struct MaterialGpu
{
    float4 base_color_factor;
    float4 emissive_roughness;
    float4 metallic_coat_normal_ao;
    uint albedo_tex_idx;
    uint mr_tex_idx;
    uint normal_tex_idx;
    uint emissive_ao_packed;
};

struct DrawData
{
    column_major float4x4 mvp;
    column_major float4x4 model;
    float4 tint_roughness;
    float4 metal_params;
    uint meshlet_offset;
    uint meshlet_count;
    uint instance_id;
    uint material_id;
};

struct SceneGlobals
{
    column_major float4x4 view_proj;
    float4 frustum_planes[6];
    float4 camera_pos_time;
    uint64_t seeds_bda;
    uint64_t meshes_bda;
    uint64_t out_cmds_bda;
    uint64_t out_draw_count_bda;
    uint64_t out_draw_data_bda;
    MaterialGpu* materials;
    uint64_t vertices_bda;
    uint64_t meshlets_bda;
    uint64_t meshlet_verts_bda;
    uint64_t meshlet_tris_bda;
    uint instance_count;
    uint forced_shader_idx;
    uint debug_mode;
    uint sampler_desc_idx;
    uint env_cubemap_idx;
    uint brdf_lut_idx;
    uint _pad0;
    uint _pad1;
};

struct DrawRefPushData
{
    DrawData* draw;
    SceneGlobals* globals;
};

[[vk::push_constant]]
DrawRefPushData pc;

struct VertexData
{
    float4 SV_Position : SV_Position;
    [[vk::location(0)]] float3 normalWorld : NORMAL0;
    [[vk::location(1)]] float3 tangentWorld : TANGENT0;
    [[vk::location(2)]] float3 bitangentWorld : BINORMAL0;
    [[vk::location(3)]] float3 positionWorld : POSITION1;
    [[vk::location(4)]] float2 texcoord_0 : TEXCOORD0;
    [[vk::location(5)]] float3 color : COLOR0;
    [[vk::location(6)]] nointerpolation uint meshlet_id : TEXCOORD1;
    [[vk::location(7)]] nointerpolation uint instance_id : TEXCOORD2;
};

static VertexData vd;

#define u_viewPosition ((*pc.globals).camera_pos_time.xyz)
static const int u_numActiveLightSources = 1;
static const bool u_refractionTwoSided = false;

"""

    main_footer = f"""
float3 aces_filmic(float3 x)
{{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}}

[shader("fragment")]
float4 main(VertexData _vd) : SV_Target0
{{
    vd = _vd;
    DrawData d = *pc.draw;
    SceneGlobals g = *pc.globals;
    MaterialGpu mat = g.materials[d.material_id];

    float3 N_geom = normalize(vd.normalWorld);
    float3 T_geom = normalize(vd.tangentWorld);
    float3 B_geom = normalize(vd.bitangentWorld);

    uint emissive_idx = mat.emissive_ao_packed & 0xFFFFu;
    uint ao_idx = (mat.emissive_ao_packed >> 16u) & 0xFFFFu;

    DescriptorHandle<Texture2D> albedoTex = DescriptorHandle<Texture2D>(uint2(mat.albedo_tex_idx, 0));
    DescriptorHandle<Texture2D> mrTex = DescriptorHandle<Texture2D>(uint2(mat.mr_tex_idx, 0));
    DescriptorHandle<Texture2D> normalTex = DescriptorHandle<Texture2D>(uint2(mat.normal_tex_idx, 0));
    DescriptorHandle<Texture2D> emissiveTex = DescriptorHandle<Texture2D>(uint2(emissive_idx, 0));
    DescriptorHandle<Texture2D> aoTex = DescriptorHandle<Texture2D>(uint2(ao_idx, 0));
    DescriptorHandle<SamplerState> linearSamp = DescriptorHandle<SamplerState>(uint2(g.sampler_desc_idx, 0));

    float4 albedo_rgba = (*albedoTex).Sample(*linearSamp, vd.texcoord_0);
    if (mat.base_color_factor.a > 0.0 && albedo_rgba.a < mat.base_color_factor.a)
    {{
        discard;
    }}
    float3 albedo_tex = albedo_rgba.rgb;
    float3 mr_tex = (*mrTex).Sample(*linearSamp, vd.texcoord_0).rgb;
    float3 normal_tex = (*normalTex).Sample(*linearSamp, vd.texcoord_0).rgb;
    float3 emissive_tex = (*emissiveTex).Sample(*linearSamp, vd.texcoord_0).rgb;
    float ao_tex = (*aoTex).Sample(*linearSamp, vd.texcoord_0).r;

    float ao = lerp(1.0, ao_tex, mat.metallic_coat_normal_ao.w);
    float roughness = clamp(mr_tex.g * mat.emissive_roughness.w * d.tint_roughness.w, 0.04, 1.0);
    float metalness = clamp(mr_tex.b * mat.metallic_coat_normal_ao.x, 0.0, 1.0);
    float coat_w = clamp(mat.metallic_coat_normal_ao.y, 0.0, 1.0);
    float3 base_color = albedo_tex * mat.base_color_factor.rgb * vd.color * d.tint_roughness.rgb;
    float3 emissive = emissive_tex * mat.emissive_roughness.rgb;

    float3 mapped_normal = float3(0.0);
    mx_normalmap_float(normal_tex, mat.metallic_coat_normal_ao.z, N_geom, T_geom, B_geom, mapped_normal);

    surfaceshader openpbr_out = {{ float3(0.0), float3(0.0) }};
    NG_open_pbr_surface_surfaceshader(
        {base_weight:.6f},          // base_weight
        base_color,                 // base_color
        0.0,                        // base_diffuse_roughness
        metalness,                  // base_metalness
        {specular_weight:.6f},      // specular_weight
        float3(1.0),                // specular_color
        roughness,                  // specular_roughness
        {specular_ior:.6f},         // specular_ior
        0.0,                        // specular_roughness_anisotropy
        0.0,                        // transmission_weight
        float3(1.0),                // transmission_color
        0.0,                        // transmission_depth
        float3(0.0),                // transmission_scatter
        0.0,                        // transmission_scatter_anisotropy
        0.0,                        // transmission_dispersion_scale
        20.0,                       // transmission_dispersion_abbe_number
        0.0,                        // subsurface_weight
        float3(0.8),                // subsurface_color
        1.0,                        // subsurface_radius
        float3(1.0, 0.5, 0.25),     // subsurface_radius_scale
        0.0,                        // subsurface_scatter_anisotropy
        0.0,                        // fuzz_weight
        float3(1.0),                // fuzz_color
        0.5,                        // fuzz_roughness
        coat_w,                     // coat_weight
        float3(1.0),                // coat_color
        {coat_roughness:.6f},       // coat_roughness
        0.0,                        // coat_roughness_anisotropy
        {coat_ior:.6f},             // coat_ior
        1.0,                        // coat_darkening
        0.0,                        // thin_film_weight
        0.5,                        // thin_film_thickness
        1.4,                        // thin_film_ior
        0.0,                        // emission_luminance
        float3(1.0),                // emission_color
        1.0,                        // geometry_opacity
        false,                      // geometry_thin_walled
        mapped_normal,              // geometry_normal
        N_geom,                     // geometry_coat_normal
        T_geom,                     // geometry_tangent
        T_geom,                     // geometry_coat_tangent
        openpbr_out
    );

    // Apply micro-cavity AO + glTF emissive glow and ACES filmic tone mapping (linear -> B8G8R8A8_SRGB)
    float3 hdr = openpbr_out.color * lerp(0.28, 1.0, ao) + emissive * 2.4;
    return float4(aces_filmic(hdr * 0.55), 1.0);
}}
"""
    return header + mtlx_body + main_footer


def main() -> None:
    print(f"MaterialX version: {mx.__version__} (SlangShaderGenerator)")

    stdlib = mx.createDocument()
    search_path = mx.getDefaultDataSearchPath()
    lib_folders = mx.getDefaultDataLibraryFolders()
    mx.loadLibraries(lib_folders, search_path, stdlib)

    doc = mx.createDocument()
    doc.importLibrary(stdlib)
    mx.readFromXmlFile(doc, str(MTLX_PATH))

    valid, msg = doc.validate()
    if not valid:
        raise RuntimeError(f"MaterialX validation failed:\n{msg}")

    generator = mx_slang.SlangShaderGenerator.create()
    context = mx_gen.GenContext(generator)
    context.registerSourceCodeSearchPath(search_path)

    options = context.getOptions()
    options.hwMaxActiveLightSources = 2
    options.hwSpecularEnvironmentMethod = (
        mx_gen.HwSpecularEnvironmentMethod.SPECULAR_ENVIRONMENT_NONE
    )

    dir_light_nd = doc.getNodeDef("ND_directional_light")
    if dir_light_nd is not None and hasattr(mx_gen.HwShaderGenerator, "bindLightShader"):
        mx_gen.HwShaderGenerator.bindLightShader(dir_light_nd, 1, context)

    renderable_elements = mx_gen.findRenderableElements(doc)
    if not renderable_elements:
        raise RuntimeError("No renderable material elements found in neon_cube.mtlx")

    elem = renderable_elements[0]
    shader = generator.generate(elem.getName(), elem, context)

    raw_frag = shader.getSourceCode("pixel")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "open_pbr_cube.frag.slang").write_text(raw_frag, encoding="utf-8")

    surface_node = doc.getNode("SR_neon_cube")
    adapted_frag = adapt_fragment_shader(raw_frag, surface_node)

    SHADERS_DIR.mkdir(parents=True, exist_ok=True)
    (SHADERS_DIR / "cube.frag.slang").write_text(adapted_frag, encoding="utf-8")

    print(
        f"Generated raw MaterialX OpenPBR Slang baseline ({len(raw_frag)} B) "
        f"and adapted shaders/cube.frag.slang ({len(adapted_frag)} B)"
    )


if __name__ == "__main__":
    main()
