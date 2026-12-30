#version 460

struct Vertex {
    vec2 position;
    vec2 uv;
    vec4 color;
};

layout(set = 0, binding = 0) readonly buffer VertexBuffer {
    Vertex vertices[];
};

layout(push_constant) uniform FrameConstants {
    float angle;
    float aspect;
    float time;
    float _pad;
} pc;

layout(location = 0) out vec3 v_color;
layout(location = 1) out vec2 v_uv;

void main() {
    Vertex v = vertices[gl_VertexIndex];
    float c = cos(pc.angle);
    float s = sin(pc.angle);
    vec2 rotated = vec2(
        v.position.x * c - v.position.y * s,
        v.position.x * s + v.position.y * c
    );
    rotated.x /= pc.aspect;
    gl_Position = vec4(rotated, 0.0, 1.0);
    v_color = v.color.rgb;
    v_uv = v.uv;
}
