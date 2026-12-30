#version 460

layout(set = 0, binding = 1) uniform texture2D u_albedo;
layout(set = 0, binding = 2) uniform texture2D u_detail;
layout(set = 0, binding = 3) uniform sampler u_sampler;

layout(push_constant) uniform FrameConstants {
    float angle;
    float aspect;
    float time;
    float _pad;
} pc;

layout(location = 0) in vec3 v_color;
layout(location = 1) in vec2 v_uv;
layout(location = 0) out vec4 f_color;

void main() {
    vec4 albedo = texture(sampler2D(u_albedo, u_sampler), v_uv);
    vec2 detail_uv = v_uv * 2.0 + vec2(pc.time * 0.08, -pc.time * 0.05);
    vec4 detail = texture(sampler2D(u_detail, u_sampler), detail_uv);

    vec3 base = albedo.rgb * mix(vec3(0.75), v_color * 1.25, 0.55);
    vec3 lit = base * (0.72 + 0.42 * detail.rgb) + detail.rgb * 0.14;
    f_color = vec4(lit, 1.0);
}
