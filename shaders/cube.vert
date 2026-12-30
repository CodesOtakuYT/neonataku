#version 460

struct Vertex {
    vec3 position;
    float _pad0;
    vec3 normal;
    float _pad1;
    vec2 uv;
    vec2 _pad2;
    vec4 color;
};

layout(set = 0, binding = 0) readonly buffer VertexBuffer {
    Vertex vertices[];
};

layout(push_constant) uniform FrameConstants {
    mat4 mvp;
    mat4 model;
    float time;
    float _pad0;
    float _pad1;
    float _pad2;
} pc;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out vec3 v_color;

void main() {
    Vertex v = vertices[gl_VertexIndex];
    vec4 world_pos = pc.model * vec4(v.position, 1.0);
    gl_Position = pc.mvp * vec4(v.position, 1.0);
    v_world_pos = world_pos.xyz;
    v_world_normal = normalize(mat3(pc.model) * v.normal);
    v_uv = v.uv;
    v_color = v.color.rgb;
}
