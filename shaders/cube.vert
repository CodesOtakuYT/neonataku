#version 460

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
