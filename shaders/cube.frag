#version 460

layout(set = 0, binding = 1) uniform texture2D u_albedo;
layout(set = 0, binding = 2) uniform texture2D u_detail;
layout(set = 0, binding = 3) uniform sampler u_sampler;

layout(push_constant) uniform FrameConstants {
    mat4 mvp;
    mat4 model;
    float time;
    float _pad0;
    float _pad1;
    float _pad2;
} pc;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec3 v_color;
layout(location = 0) out vec4 f_color;

void main() {
    vec3 N = normalize(v_world_normal);
    vec3 V = normalize(vec3(0.0, 0.0, 2.8) - v_world_pos);
    vec3 L = normalize(vec3(0.55, 0.75, 0.85));
    vec3 H = normalize(L + V);

    vec4 albedo_tex = texture(sampler2D(u_albedo, u_sampler), v_uv);
    vec2 detail_uv = v_uv * 2.0 + vec2(pc.time * 0.06, -pc.time * 0.04);
    vec4 detail_tex = texture(sampler2D(u_detail, u_sampler), detail_uv);

    vec3 surface = albedo_tex.rgb * mix(vec3(0.82), v_color * 1.15, 0.45);
    surface *= 0.78 + 0.36 * detail_tex.rgb;

    // Hemisphere ambient + key directional diffuse + Blinn-Phong specular + Fresnel rim
    float ndotl = max(dot(N, L), 0.0);
    float hemi = N.y * 0.5 + 0.5;
    vec3 ambient = mix(vec3(0.06, 0.08, 0.14), vec3(0.20, 0.24, 0.34), hemi);
    float spec = pow(max(dot(N, H), 0.0), 48.0) * 0.55;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.35;

    vec3 color = surface * (ambient + vec3(1.05, 1.00, 0.96) * ndotl)
        + vec3(0.85, 0.92, 1.0) * spec
        + v_color * rim;

    f_color = vec4(color, 1.0);
}
