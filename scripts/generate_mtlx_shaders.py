"""Generate MaterialX 1.39 OpenPBR Vulkan GLSL baseline shaders and adapt them
to Neonataku's Vulkan 1.4 architecture (VK_EXT_descriptor_heap + VK_EXT_shader_object
+ programmable vertex pulling + vkCmdPushDataEXT + Naga GLSL 460 -> SPIR-V 1.6).
"""

import re
from pathlib import Path

import MaterialX as mx
import MaterialX.PyMaterialXGenGlsl as mx_glsl
import MaterialX.PyMaterialXGenShader as mx_gen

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
    """Adapt MaterialX vertex interface to our Descriptor Heap storage buffer + push data."""
    return """#version 460

// Adapted from MaterialX 1.39.6 OpenPBR vertex shader (materials/generated/open_pbr_cube.vert.glsl)
// for Neonataku's Vulkan 1.4 architecture:
//   - Programmable vertex pulling directly from ResourceHeapEXT via SPV_EXT_descriptor_heap
//     + SPV_KHR_untyped_pointers (OpBufferPointerEXT + OpUntypedAccessChainKHR; zero descriptor mapping!)
//   - Transforms & heap indices pushed inline via vkCmdPushDataEXT (no UBO, no VkPipelineLayout)
//   - Full world-space TBN frame (normal, tangent, bitangent) for MaterialX OpenPBR normalmap & GGX

struct Vertex {
    vec3 position;
    float _pad0;
    vec3 normal;
    float _pad1;
    vec3 tangent;
    float _pad2;
    vec2 uv;
    vec2 _pad3;
    vec4 color;
};

// Lowered in build.rs to SPV_EXT_descriptor_heap + SPV_KHR_untyped_pointers (ResourceHeapEXT[pc.vertex_desc_idx])
layout(set = 0, binding = 0) readonly buffer VertexBuffer {
    Vertex vertices[];
};

layout(push_constant) uniform FrameConstants {
    mat4 mvp;
    mat4 model;
    float time;
    uint vertex_desc_idx;
    uint albedo_desc_idx;
    uint arm_desc_idx;
    uint normal_desc_idx;
    uint sampler_desc_idx;
    uint _pad0;
    uint _pad1;
} pc;

layout(location = 0) out vec3 v_normal_world;
layout(location = 1) out vec3 v_tangent_world;
layout(location = 2) out vec3 v_bitangent_world;
layout(location = 3) out vec3 v_position_world;
layout(location = 4) out vec2 v_uv;
layout(location = 5) out vec3 v_color;

void main() {
    Vertex v = vertices[gl_VertexIndex];
    vec4 h_pos_world = pc.model * vec4(v.position, 1.0);
    gl_Position = pc.mvp * vec4(v.position, 1.0);

    mat3 normal_mat = mat3(pc.model);
    v_normal_world = normalize(normal_mat * v.normal);
    v_tangent_world = normalize(normal_mat * v.tangent);
    v_bitangent_world = cross(v_normal_world, v_tangent_world);
    v_position_world = h_pos_world.xyz;
    v_uv = v.uv;
    v_color = v.color.rgb;
}
"""


def adapt_fragment_shader(raw_frag: str, surface_node: mx.Node) -> str:
    """Adapt MaterialX 1.39.6 OpenPBR fragment shader to our Descriptor Heap + Push Data engine
    while preserving 100% of MaterialX's generated OpenPBR v1.1.2 BSDF library & graph evaluation.
    """
    # Normalize line endings
    src = raw_frag.replace("\r\n", "\n")

    # Extract the MaterialX generated library + NG_open_pbr_surface_surfaceshader body:
    # starts at "#define M_FLOAT_EPS" and ends right before "void main()"
    lib_start = src.index("#define M_FLOAT_EPS")
    main_start = src.index("\nvoid main()\n")
    mtlx_body = src[lib_start:main_start]

    # 1. Remove unused combined-sampler helpers (our engine uses Descriptor Heap texture2D + sampler)
    mtlx_body = re.sub(
        r"vec3 mx_latlong_map_lookup\([\s\S]*?\n\}\n",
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

    # 2. Replace legacy LightData_pixel UBO with a 2-light physical studio rig
    #    (warm key light + cool cyan/indigo rim fill light)
    mtlx_body = re.sub(
        r"layout \(std140, binding=\d+\) uniform LightData_pixel\s*\{[\s\S]*?\};",
        """LightData mx_get_light(int idx)
{
    if (idx == 0) {
        return LightData(normalize(vec3(-0.55, -0.72, -0.82)), vec3(1.0, 0.96, 0.90), 1, 5.2, 0.0, 0.0);
    }
    return LightData(normalize(vec3(0.78, -0.25, -0.45)), vec3(0.50, 0.78, 1.0), 1, 2.4, 0.0, 0.0);
}""",
        mtlx_body,
    )
    mtlx_body = mtlx_body.replace("u_lightData[activeLightIndex]", "mx_get_light(activeLightIndex)")

    # 3. Fill in MaterialX's analytical environment hooks so metallic surfaces & clearcoat
    #    reflect a crisp procedural studio environment instead of returning black.
    mtlx_body = mtlx_body.replace(
        """vec3 mx_environment_radiance(vec3 N, vec3 V, vec3 X, vec2 roughness, int distribution, FresnelData fd)
{
    return vec3(0.0);
}""",
        """vec3 mx_studio_sky(vec3 dir, float rough)
{
    float up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ground = vec3(0.05, 0.06, 0.10);
    vec3 horizon = vec3(0.24, 0.30, 0.44);
    vec3 zenith = vec3(0.38, 0.52, 0.82);
    vec3 sky = mix(ground, horizon, smoothstep(0.0, 0.52, up));
    sky = mix(sky, zenith, smoothstep(0.48, 1.0, up));
    // Soft overhead studio softbox + subtle warm accent strip blurred by roughness
    float softbox = pow(max(dot(dir, normalize(vec3(0.35, 0.85, 0.45))), 0.0), mix(42.0, 3.0, rough));
    float strip = pow(max(dot(dir, normalize(vec3(-0.75, 0.25, 0.60))), 0.0), mix(24.0, 2.0, rough));
    return sky * 0.85 + vec3(1.15, 1.08, 0.98) * softbox * mix(1.4, 0.25, rough)
         + vec3(0.40, 0.75, 1.20) * strip * mix(0.9, 0.15, rough);
}

vec3 mx_environment_radiance(vec3 N, vec3 V, vec3 X, vec2 roughness, int distribution, FresnelData fd)
{
    N = mx_forward_facing_normal(N, V);
    float NdotV = clamp(dot(N, V), M_FLOAT_EPS, 1.0);
    float avgAlpha = mx_average_alpha(roughness);
    vec3 R = reflect(-V, N);
    vec3 F = mx_compute_fresnel(NdotV, fd);
    vec3 comp = mx_ggx_energy_compensation(NdotV, avgAlpha, fd);
    return mx_studio_sky(R, clamp(avgAlpha, 0.0, 1.0)) * F * comp;
}""",
    )

    mtlx_body = mtlx_body.replace(
        """vec3 mx_environment_irradiance(vec3 N)
{
    return vec3(0.0);
}""",
        """vec3 mx_environment_irradiance(vec3 N)
{
    float up = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ground = vec3(0.14, 0.16, 0.24);
    vec3 sky = vec3(0.58, 0.68, 0.88);
    return mix(ground, sky, up);
}""",
    )

    # 4. Rewire MaterialX's `vd.*` interface block references to our individual stage varyings
    mtlx_body = (
        mtlx_body.replace("vd.positionWorld", "v_position_world")
        .replace("vd.normalWorld", "v_normal_world")
        .replace("vd.tangentWorld", "v_tangent_world")
        .replace("vd.bitangentWorld", "v_bitangent_world")
        .replace("vd.texcoord_0", "v_uv")
    )

    # 5. Read authored OpenPBR parameters straight from materials/neon_cube.mtlx
    base_weight = read_mtlx_float(surface_node, "base_weight", 1.0)
    specular_weight = read_mtlx_float(surface_node, "specular_weight", 1.0)
    specular_ior = read_mtlx_float(surface_node, "specular_ior", 1.5)
    coat_weight = read_mtlx_float(surface_node, "coat_weight", 0.65)
    coat_roughness = read_mtlx_float(surface_node, "coat_roughness", 0.08)
    coat_ior = read_mtlx_float(surface_node, "coat_ior", 1.5)

    header = """#version 460

// Adapted from MaterialX 1.39.6 OpenPBR Surface v1.1.2 (materials/generated/open_pbr_cube.frag.glsl)
// for Neonataku's Vulkan 1.4 architecture:
//   - Direct ResourceHeapEXT / SamplerHeapEXT indexing via SPV_EXT_descriptor_heap + SPV_KHR_untyped_pointers
//     (zero VkShaderDescriptorSetAndBindingMappingInfoEXT, zero UBOs, zero VkPipelineLayout)
//   - Frame data & heap indices pushed via vkCmdPushDataEXT
//   - Preserves MaterialX's full generated OpenPBR BSDF evaluation verbatim

struct BSDF { vec3 response; vec3 throughput; };
#define EDF vec3
struct VDF { vec3 response; vec3 throughput; };
struct surfaceshader { vec3 color; vec3 transparency; };
struct volumeshader { vec3 color; vec3 transparency; };
struct displacementshader { vec3 offset; float scale; };
struct lightshader { vec3 intensity; vec3 direction; };
#define material surfaceshader

// Lowered in build.rs to SPV_EXT_descriptor_heap + SPV_KHR_untyped_pointers (ResourceHeapEXT / SamplerHeapEXT)
layout(set = 0, binding = 1) uniform texture2D u_albedo;
layout(set = 0, binding = 2) uniform texture2D u_arm;
layout(set = 0, binding = 3) uniform texture2D u_normal;
layout(set = 0, binding = 4) uniform sampler u_sampler;

layout(push_constant) uniform FrameConstants {
    mat4 mvp;
    mat4 model;
    float time;
    uint vertex_desc_idx;
    uint albedo_desc_idx;
    uint arm_desc_idx;
    uint normal_desc_idx;
    uint sampler_desc_idx;
    uint _pad0;
    uint _pad1;
} pc;

layout(location = 0) in vec3 v_normal_world;
layout(location = 1) in vec3 v_tangent_world;
layout(location = 2) in vec3 v_bitangent_world;
layout(location = 3) in vec3 v_position_world;
layout(location = 4) in vec2 v_uv;
layout(location = 5) in vec3 v_color;

layout(location = 0) out vec4 f_color;

const vec3 u_viewPosition = vec3(0.0, 0.0, 2.8);
const int u_numActiveLightSources = 2;
const bool u_refractionTwoSided = false;

"""

    main_footer = f"""
vec3 aces_filmic(vec3 x)
{{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}}

void main()
{{
    vec3 N_geom = normalize(v_normal_world);
    vec3 T_geom = normalize(v_tangent_world);
    vec3 B_geom = normalize(v_bitangent_world);

    vec3 albedo_tex = texture(sampler2D(u_albedo, u_sampler), v_uv).rgb;
    vec3 arm_tex = texture(sampler2D(u_arm, u_sampler), v_uv).rgb;
    vec3 normal_tex = texture(sampler2D(u_normal, u_sampler), v_uv).rgb;

    float ao = arm_tex.r;
    float roughness = clamp(arm_tex.g, 0.04, 1.0);
    float metalness = clamp(arm_tex.b, 0.0, 1.0);
    vec3 base_color = albedo_tex * mix(vec3(0.88), v_color * 1.12, 0.38);

    vec3 mapped_normal = vec3(0.0);
    mx_normalmap_float(normal_tex, 1.0, N_geom, T_geom, B_geom, mapped_normal);

    surfaceshader openpbr_out = surfaceshader(vec3(0.0), vec3(0.0));
    NG_open_pbr_surface_surfaceshader(
        {base_weight:.6f},          // base_weight
        base_color,                 // base_color
        0.0,                        // base_diffuse_roughness
        metalness,                  // base_metalness
        {specular_weight:.6f},      // specular_weight
        vec3(1.0),                  // specular_color
        roughness,                  // specular_roughness
        {specular_ior:.6f},         // specular_ior
        0.0,                        // specular_roughness_anisotropy
        0.0,                        // transmission_weight
        vec3(1.0),                  // transmission_color
        0.0,                        // transmission_depth
        vec3(0.0),                  // transmission_scatter
        0.0,                        // transmission_scatter_anisotropy
        0.0,                        // transmission_dispersion_scale
        20.0,                       // transmission_dispersion_abbe_number
        0.0,                        // subsurface_weight
        vec3(0.8),                  // subsurface_color
        1.0,                        // subsurface_radius
        vec3(1.0, 0.5, 0.25),       // subsurface_radius_scale
        0.0,                        // subsurface_scatter_anisotropy
        0.0,                        // fuzz_weight
        vec3(1.0),                  // fuzz_color
        0.5,                        // fuzz_roughness
        {coat_weight:.6f},          // coat_weight
        vec3(1.0),                  // coat_color
        {coat_roughness:.6f},       // coat_roughness
        0.0,                        // coat_roughness_anisotropy
        {coat_ior:.6f},             // coat_ior
        1.0,                        // coat_darkening
        0.0,                        // thin_film_weight
        0.5,                        // thin_film_thickness
        1.4,                        // thin_film_ior
        0.0,                        // emission_luminance
        vec3(1.0),                  // emission_color
        1.0,                        // geometry_opacity
        false,                      // geometry_thin_walled
        mapped_normal,              // geometry_normal
        N_geom,                     // geometry_coat_normal
        T_geom,                     // geometry_tangent
        T_geom,                     // geometry_coat_tangent
        openpbr_out
    );

    // Apply micro-cavity AO from ARM.r and ACES filmic tone mapping (output linear into B8G8R8A8_SRGB)
    vec3 hdr = openpbr_out.color * mix(0.35, 1.0, ao);
    f_color = vec4(aces_filmic(hdr), 1.0);
}}
"""
    return header + mtlx_body + main_footer


def main() -> None:
    print(f"MaterialX version: {mx.__version__}")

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

    generator = mx_glsl.VkShaderGenerator.create()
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

    raw_vert = shader.getSourceCode("vertex")
    raw_frag = shader.getSourceCode("pixel")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "open_pbr_cube.vert.glsl").write_text(raw_vert, encoding="utf-8")
    (RAW_DIR / "open_pbr_cube.frag.glsl").write_text(raw_frag, encoding="utf-8")

    surface_node = doc.getNode("SR_neon_cube")
    adapted_vert = adapt_vertex_shader()
    adapted_frag = adapt_fragment_shader(raw_frag, surface_node)

    SHADERS_DIR.mkdir(parents=True, exist_ok=True)
    (SHADERS_DIR / "cube.vert").write_text(adapted_vert, encoding="utf-8")
    (SHADERS_DIR / "cube.frag").write_text(adapted_frag, encoding="utf-8")

    print(
        f"Generated raw MaterialX OpenPBR baseline ({len(raw_frag)} B) "
        f"and adapted shaders/cube.vert ({len(adapted_vert)} B) + shaders/cube.frag ({len(adapted_frag)} B)"
    )


if __name__ == "__main__":
    main()
