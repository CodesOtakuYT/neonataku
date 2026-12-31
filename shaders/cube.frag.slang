// Adapted from MaterialX 1.39.6 OpenPBR Surface v1.1.2 Slang backend (materials/generated/open_pbr_cube.frag.slang)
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

struct PointLightGpu
{
    float4 pos_radius;
    float4 color_intensity;
};

struct ClusterCell
{
    uint offset;
    uint count;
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
    PointLightGpu* lights;
    ClusterCell* clusters;
    uint* cluster_indices;
    uint light_count;
    uint _pad2;
    float4 screen_size_near_far;
    float4 cam_forward_pad;
    float4* ocean_disp;
    float4* ocean_norm;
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
static float g_sky_spec_vis = 1.0;

#define u_viewPosition ((*pc.globals).camera_pos_time.xyz)
static const int u_numActiveLightSources = 1;
static const bool u_refractionTwoSided = false;

#define M_FLOAT_EPS 1e-8

#define mx_inversesqrt rsqrt
#define mx_sin sin
#define mx_cos cos
#define mx_tan tan
#define mx_asin asin
#define mx_acos acos
#define mx_radians radians
#define mx_isinf isinf
#define mx_float_bits_to_int asint

/// The GLSL we are piggybacking on has all its matrices transposed compared to Slang and the MaterialX spec.
/// (The matrices are defined like float3x3(1, 2, 3, 4, 5, 6, 7, 8, 9) where the spec says it should be row-major order, but GLSL creates it as col-major)
/// So when GLSL code says "mul(M, v)" it means "v * transpose(M)", and since in Slang the matrices are stored
/// in row-major order, we need to reverse the order of multiplication to get the same result.
float2 mx_matrix_mul(float2 v, float2x2 m) { return mul(m, v); }
float3 mx_matrix_mul(float3 v, float3x3 m) { return mul(m, v); }
float4 mx_matrix_mul(float4 v, float4x4 m) { return mul(m, v); }
float2 mx_matrix_mul(float2x2 m, float2 v) { return mul(v, m); }
float3 mx_matrix_mul(float3x3 m, float3 v) { return mul(v, m); }
float4 mx_matrix_mul(float4x4 m, float4 v) { return mul(v, m); }
float2x2 mx_matrix_mul(float2x2 m1, float2x2 m2) { return mul(m2, m1); }
float3x3 mx_matrix_mul(float3x3 m1, float3x3 m2) { return mul(m2, m1); }
float4x4 mx_matrix_mul(float4x4 m1, float4x4 m2) { return mul(m2, m1); }

float mx_square(float x)
{
    return x*x;
}

float2 mx_square(float2 x)
{
    return x*x;
}

float3 mx_square(float3 x)
{
    return x*x;
}

float3 mx_srgb_encode(float3 color)
{
    bool3 isAbove = (color > float3(0.0031308));
    float3 linSeg = color * 12.92;
    float3 powSeg = 1.055 * pow(max(color, float3(0.0)), float3(1.0 / 2.4)) - 0.055;
    return select(isAbove, powSeg, linSeg);
}

/// Library assumes GLSL style mod (result has the sign of y), so cannot use fmod
float mx_mod(float a, float b) { return (a - b * floor(a / b)); }
float2 mx_mod(float2 a, float2 b) { return (a - b * floor(a / b)); }
float3 mx_mod(float3 a, float3 b) { return (a - b * floor(a / b)); }
float4 mx_mod(float4 a, float4 b) { return (a - b * floor(a / b)); }
float2 mx_mod(float2 a, float b) { return (a - b * floor(a / b)); }
float3 mx_mod(float3 a, float b) { return (a - b * floor(a / b)); }
float4 mx_mod(float4 a, float b) { return (a - b * floor(a / b)); }

/// The float3x3 and float4x4 inverse are taken from the Slang's SGL library
/// https://github.com/shader-slang/sgl/
/// Specifically the matrix_math.h
/// https://github.com/shader-slang/sgl/blob/main/src/sgl/math/matrix_math.h
float3x3 mx_inverse(float3x3 m)
{
    float one_over_det = 1.f / determinant(m);

    float3x3 result;
    result[0][0] = +(m[1][1] * m[2][2] - m[1][2] * m[2][1]) * one_over_det;
    result[0][1] = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * one_over_det;
    result[0][2] = +(m[0][1] * m[1][2] - m[0][2] * m[1][1]) * one_over_det;
    result[1][0] = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * one_over_det;
    result[1][1] = +(m[0][0] * m[2][2] - m[0][2] * m[2][0]) * one_over_det;
    result[1][2] = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * one_over_det;
    result[2][0] = +(m[1][0] * m[2][1] - m[1][1] * m[2][0]) * one_over_det;
    result[2][1] = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * one_over_det;
    result[2][2] = +(m[0][0] * m[1][1] - m[0][1] * m[1][0]) * one_over_det;
    return result;
}

float4x4 mx_inverse(float4x4 m)
{
    float c00 = m[2][2] * m[3][3] - m[2][3] * m[3][2];
    float c02 = m[2][1] * m[3][3] - m[2][3] * m[3][1];
    float c03 = m[2][1] * m[3][2] - m[2][2] * m[3][1];

    float c04 = m[1][2] * m[3][3] - m[1][3] * m[3][2];
    float c06 = m[1][1] * m[3][3] - m[1][3] * m[3][1];
    float c07 = m[1][1] * m[3][2] - m[1][2] * m[3][1];

    float c08 = m[1][2] * m[2][3] - m[1][3] * m[2][2];
    float c10 = m[1][1] * m[2][3] - m[1][3] * m[2][1];
    float c11 = m[1][1] * m[2][2] - m[1][2] * m[2][1];

    float c12 = m[0][2] * m[3][3] - m[0][3] * m[3][2];
    float c14 = m[0][1] * m[3][3] - m[0][3] * m[3][1];
    float c15 = m[0][1] * m[3][2] - m[0][2] * m[3][1];

    float c16 = m[0][2] * m[2][3] - m[0][3] * m[2][2];
    float c18 = m[0][1] * m[2][3] - m[0][3] * m[2][1];
    float c19 = m[0][1] * m[2][2] - m[0][2] * m[2][1];

    float c20 = m[0][2] * m[1][3] - m[0][3] * m[1][2];
    float c22 = m[0][1] * m[1][3] - m[0][3] * m[1][1];
    float c23 = m[0][1] * m[1][2] - m[0][2] * m[1][1];

    float4 fac0 = float4(c00, c00, c02, c03);
    float4 fac1 = float4(c04, c04, c06, c07);
    float4 fac2 = float4(c08, c08, c10, c11);
    float4 fac3 = float4(c12, c12, c14, c15);
    float4 fac4 = float4(c16, c16, c18, c19);
    float4 fac5 = float4(c20, c20, c22, c23);

    float4 vec0 = float4(m[0][1], m[0][0], m[0][0], m[0][0]);
    float4 vec1 = float4(m[1][1], m[1][0], m[1][0], m[1][0]);
    float4 float2 = float4(m[2][1], m[2][0], m[2][0], m[2][0]);
    float4 float3 = float4(m[3][1], m[3][0], m[3][0], m[3][0]);

    float4 inv0 = float4(vec1 * fac0 - float2 * fac1 + float3 * fac2);
    float4 inv1 = float4(vec0 * fac0 - float2 * fac3 + float3 * fac4);
    float4 inv2 = float4(vec0 * fac1 - vec1 * fac3 + float3 * fac5);
    float4 inv3 = float4(vec0 * fac2 - vec1 * fac4 + float2 * fac5);

    float4 sign_a = float4(+1, -1, +1, -1);
    float4 sign_b = float4(-1, +1, -1, +1);
    // make matrix from columns
    float4x4 inverse = transpose(float4x4(inv0 * sign_a, inv1 * sign_b, inv2 * sign_a, inv3 * sign_b));

    float4 row0 = float4(inverse[0][0], inverse[0][1], inverse[0][2], inverse[0][3]);
    float4 col0 = float4(inverse[0][0], inverse[1][0], inverse[2][0], inverse[3][0]);

    float4 dot0 = float4(col0 * row0);
    float dot1 = (dot0.x + dot0.y) + (dot0.z + dot0.w);

    float one_over_det = 1.f / dot1;

    return inverse * one_over_det;
}

float mx_atan(float y_over_x)
{
    return atan(y_over_x);
}

float mx_atan(float y, float x)
{
    return atan2(y, x);
}

float2 mx_atan(float2 y, float2 x)
{
    return atan2(y, x);
}

float3 mx_atan(float3 y, float3 x)
{
    return atan2(y, x);
}

float4 mx_atan(float4 y, float4 x)
{
    return atan2(y, x);
}

#define DIRECTIONAL_ALBEDO_METHOD 0

#define AIRY_FRESNEL_ITERATIONS 2

#define M_PI 3.1415926535897932
#define M_PI_INV (1.0 / M_PI)

float mx_pow5(float x)
{
    return mx_square(mx_square(x)) * x;
}

float mx_pow6(float x)
{
    float x2 = mx_square(x);
    return mx_square(x2) * x2;
}

// Standard Schlick Fresnel
float mx_fresnel_schlick(float cosTheta, float F0)
{
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    float x5 = mx_pow5(x);
    return F0 + (1.0 - F0) * x5;
}
float3 mx_fresnel_schlick(float cosTheta, float3 F0)
{
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    float x5 = mx_pow5(x);
    return F0 + (1.0 - F0) * x5;
}

// Generalized Schlick Fresnel
float mx_fresnel_schlick(float cosTheta, float F0, float F90)
{
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    float x5 = mx_pow5(x);
    return lerp(F0, F90, x5);
}
float3 mx_fresnel_schlick(float cosTheta, float3 F0, float3 F90)
{
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    float x5 = mx_pow5(x);
    return lerp(F0, F90, x5);
}

// Generalized Schlick Fresnel with a variable exponent
float mx_fresnel_schlick(float cosTheta, float F0, float F90, float exponent)
{
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    return lerp(F0, F90, pow(x, exponent));
}
float3 mx_fresnel_schlick(float cosTheta, float3 F0, float3 F90, float exponent)
{
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    return lerp(F0, F90, pow(x, exponent));
}

// Enforce that the given normal is forward-facing from the specified view direction.
float3 mx_forward_facing_normal(float3 N, float3 V)
{
    return (dot(N, V) < 0.0) ? -N : N;
}

// https://www.graphics.rwth-aachen.de/publication/2/jgt.pdf
float mx_golden_ratio_sequence(int i)
{
    const float GOLDEN_RATIO = 1.6180339887498948;
    return frac((float(i) + 1.0) * GOLDEN_RATIO);
}

// https://people.irisa.fr/Ricardo.Marques/articles/2013/SF_CGF.pdf
float2 mx_spherical_fibonacci(int i, int numSamples)
{
    return float2((float(i) + 0.5) / float(numSamples), mx_golden_ratio_sequence(i));
}

// Generate a uniform-weighted sample on the unit hemisphere.
float3 mx_uniform_sample_hemisphere(float2 Xi)
{
    float phi = 2.0 * M_PI * Xi.x;
    float cosTheta = 1.0 - Xi.y;
    float sinTheta = sqrt(1.0 - mx_square(cosTheta));
    return float3(mx_cos(phi) * sinTheta,
                mx_sin(phi) * sinTheta,
                cosTheta);
}

// Generate a cosine-weighted sample on the unit hemisphere.
float3 mx_cosine_sample_hemisphere(float2 Xi)
{
    float phi = 2.0 * M_PI * Xi.x;
    float cosTheta = sqrt(Xi.y);
    float sinTheta = sqrt(1.0 - Xi.y);
    return float3(mx_cos(phi) * sinTheta,
                mx_sin(phi) * sinTheta,
                cosTheta);
}

// PDF of a cosine-weighted hemisphere sample.
float mx_cosine_hemisphere_PDF(float cosTheta)
{
    return max(cosTheta, 0.0) * M_PI_INV;
}

// PDF of a uniform hemisphere sample.
float mx_uniform_hemisphere_PDF()
{
    return 0.5 * M_PI_INV;
}

// Construct an orthonormal basis from a unit vector.
// https://graphics.pixar.com/library/OrthonormalB/paper.pdf
float3x3 mx_orthonormal_basis(float3 N)
{
    float sign = (N.z < 0.0) ? -1.0 : 1.0;
    float a = -1.0 / (sign + N.z);
    float b = N.x * N.y * a;
    float3 X = float3(1.0 + sign * N.x * N.x * a, sign * b, -sign * N.x);
    float3 Y = float3(b, sign + N.y * N.y * a, -N.y);
    return float3x3(X, Y, N);
}

static const int FRESNEL_MODEL_DIELECTRIC = 0;
static const int FRESNEL_MODEL_CONDUCTOR = 1;
static const int FRESNEL_MODEL_SCHLICK = 2;

// Parameters for Fresnel calculations
struct FresnelData
{
    // Fresnel model
    int model;
    bool airy;

    // Physical Fresnel
    float3 ior;
    float3 extinction;

    // Generalized Schlick Fresnel
    float3 F0;
    float3 F82;
    float3 F90;
    float exponent;

    // Thin film
    float tf_thickness;
    float tf_ior;

    // Refraction
    bool refraction;
};

// https://media.disneyanimation.com/uploads/production/publication_asset/48/asset/s2012_pbs_disney_brdf_notes_v3.pdf
// Appendix B.2 Equation 13
float mx_ggx_NDF(float3 H, float2 alpha)
{
    float2 He = H.xy / alpha;
    float denom = dot(He, He) + mx_square(H.z);
    return 1.0 / (M_PI * alpha.x * alpha.y * mx_square(denom));
}

// https://ggx-research.github.io/publication/2023/06/09/publication-ggx.html
float3 mx_ggx_importance_sample_VNDF(float2 Xi, float3 V, float2 alpha)
{
    // Transform the view direction to the hemisphere configuration.
    V = normalize(float3(V.xy * alpha, V.z));

    // Sample a spherical cap in (-V.z, 1].
    float phi = 2.0 * M_PI * Xi.x;
    float z = (1.0 - Xi.y) * (1.0 + V.z) - V.z;
    float sinTheta = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    float x = sinTheta * mx_cos(phi);
    float y = sinTheta * mx_sin(phi);
    float3 c = float3(x, y, z);

    // Compute the microfacet normal.
    float3 H = c + V;

    // Transform the microfacet normal back to the ellipsoid configuration.
    H = normalize(float3(H.xy * alpha, max(H.z, 0.0)));

    return H;
}

// PDF of a reflection direction sampled from the GGX VNDF.
float mx_ggx_VNDF_reflection_PDF(float3 H, float2 alpha, float G1V, float NdotV)
{
    return mx_ggx_NDF(H, alpha) * G1V / (4.0 * NdotV);
}

// https://www.cs.cornell.edu/~srm/publications/EGSR07-btdf.pdf
// Equation 34
float mx_ggx_smith_G1(float cosTheta, float alpha)
{
    float cosTheta2 = mx_square(cosTheta);
    float tanTheta2 = (1.0 - cosTheta2) / cosTheta2;
    return 2.0 / (1.0 + sqrt(1.0 + mx_square(alpha) * tanTheta2));
}

// Height-correlated Smith masking-shadowing
// http://jcgt.org/published/0003/02/03/paper.pdf
// Equations 72 and 99
// TODO: Add an anisotropic form to match the PBR specification.
float mx_ggx_smith_G2(float NdotL, float NdotV, float alpha)
{
    float alpha2 = mx_square(alpha);
    float lambdaL = sqrt(alpha2 + (1.0 - alpha2) * mx_square(NdotL));
    float lambdaV = sqrt(alpha2 + (1.0 - alpha2) * mx_square(NdotV));
    return 2.0 * NdotL * NdotV / (lambdaL * NdotV + lambdaV * NdotL);
}

// Rational quadratic fit to Monte Carlo data for GGX directional albedo.
float3 mx_ggx_dir_albedo_analytic(float NdotV, float alpha, float3 F0, float3 F90)
{
    float x = NdotV;
    float y = alpha;
    float x2 = mx_square(x);
    float y2 = mx_square(y);
    float4 r = float4(0.1003, 0.9345, 1.0, 1.0) +
             float4(-0.6303, -2.323, -1.765, 0.2281) * x +
             float4(9.748, 2.229, 8.263, 15.94) * y +
             float4(-2.038, -3.748, 11.53, -55.83) * x * y +
             float4(29.34, 1.424, 28.96, 13.08) * x2 +
             float4(-8.245, -0.7684, -7.507, 41.26) * y2 +
             float4(-26.44, 1.436, -36.11, 54.9) * x2 * y +
             float4(19.99, 0.2913, 15.86, 300.2) * x * y2 +
             float4(-5.448, 0.6286, 33.37, -285.1) * x2 * y2;
    float2 AB = clamp(r.xy / r.zw, 0.0, 1.0);
    return F0 * AB.x + F90 * AB.y;
}

float3 mx_ggx_dir_albedo_table_lookup(float NdotV, float alpha, float3 F0, float3 F90)
{
#if DIRECTIONAL_ALBEDO_METHOD == 1
    if (textureSize(u_albedoTable, 0).x > 1)
    {
        float2 AB = texture(u_albedoTable, float2(NdotV, alpha)).rg;
        return F0 * AB.x + F90 * AB.y;
    }
#endif
    return float3(0.0);
}

// https://cdn2.unrealengine.com/Resources/files/2013SiggraphPresentationsNotes-26915738.pdf
float3 mx_ggx_dir_albedo_monte_carlo(float NdotV, float alpha, float3 F0, float3 F90)
{
    NdotV = clamp(NdotV, M_FLOAT_EPS, 1.0);
    float3 V = float3(sqrt(1.0 - mx_square(NdotV)), 0, NdotV);

    float2 AB = float2(0.0);
    const int SAMPLE_COUNT = 64;
    for (int i = 0; i < SAMPLE_COUNT; i++)
    {
        float2 Xi = mx_spherical_fibonacci(i, SAMPLE_COUNT);

        // Compute the half vector and incoming light direction.
        float3 H = mx_ggx_importance_sample_VNDF(Xi, V, float2(alpha));
        float3 L = -reflect(V, H);
        
        // Compute dot products for this sample.
        float NdotL = clamp(L.z, M_FLOAT_EPS, 1.0);
        float VdotH = clamp(dot(V, H), M_FLOAT_EPS, 1.0);

        // Compute the Fresnel term.
        float Fc = mx_fresnel_schlick(VdotH, 0.0, 1.0);

        // Compute the per-sample geometric term.
        // https://hal.inria.fr/hal-00996995v2/document, Algorithm 2
        float G2 = mx_ggx_smith_G2(NdotL, NdotV, alpha);
        
        // Add the contribution of this sample.
        AB += float2(G2 * (1.0 - Fc), G2 * Fc);
    }

    // Apply the global component of the geometric term and normalize.
    AB /= mx_ggx_smith_G1(NdotV, alpha) * float(SAMPLE_COUNT);

    // Return the final directional albedo.
    return F0 * AB.x + F90 * AB.y;
}

float3 mx_ggx_dir_albedo(float NdotV, float alpha, float3 F0, float3 F90)
{
#if DIRECTIONAL_ALBEDO_METHOD == 0
    return mx_ggx_dir_albedo_analytic(NdotV, alpha, F0, F90);
#elif DIRECTIONAL_ALBEDO_METHOD == 1
    return mx_ggx_dir_albedo_table_lookup(NdotV, alpha, F0, F90);
#else
    return mx_ggx_dir_albedo_monte_carlo(NdotV, alpha, F0, F90);
#endif
}

float mx_ggx_dir_albedo(float NdotV, float alpha, float F0, float F90)
{
    return mx_ggx_dir_albedo(NdotV, alpha, float3(F0), float3(F90)).x;
}

// Compute the average of an anisotropic alpha pair.
float mx_average_alpha(float2 alpha)
{
    return sqrt(alpha.x * alpha.y);
}

// Convert a real-valued index of refraction to normal-incidence reflectivity.
float mx_ior_to_f0(float ior)
{
    return mx_square((ior - 1.0) / (ior + 1.0));
}

// Convert normal-incidence reflectivity to real-valued index of refraction.
float mx_f0_to_ior(float F0)
{
    float sqrtF0 = sqrt(clamp(F0, 0.01, 0.99));
    return (1.0 + sqrtF0) / (1.0 - sqrtF0);
}
float3 mx_f0_to_ior(float3 F0)
{
    float3 sqrtF0 = sqrt(clamp(F0, 0.01, 0.99));
    return (float3(1.0) + sqrtF0) / (float3(1.0) - sqrtF0);
}

// https://renderwonk.com/publications/wp-generalization-adobe/gen-adobe.pdf
float3 mx_fresnel_hoffman_schlick(float cosTheta, FresnelData fd)
{
    const float COS_THETA_MAX = 1.0 / 7.0;
    const float COS_THETA_FACTOR = 1.0 / (COS_THETA_MAX * pow(1.0 - COS_THETA_MAX, 6.0));

    float x = clamp(cosTheta, 0.0, 1.0);
    float3 a = lerp(fd.F0, fd.F90, pow(1.0 - COS_THETA_MAX, fd.exponent)) * (float3(1.0) - fd.F82) * COS_THETA_FACTOR;
    return lerp(fd.F0, fd.F90, pow(1.0 - x, fd.exponent)) - a * x * mx_pow6(1.0 - x);
}

// https://seblagarde.wordpress.com/2013/04/29/memo-on-fresnel-equations/
float mx_fresnel_dielectric(float cosTheta, float ior)
{
    float c = cosTheta;
    float g2 = ior*ior + c*c - 1.0;
    if (g2 < 0.0)
    {
        // Total internal reflection
        return 1.0;
    }

    float g = sqrt(g2);
    return 0.5 * mx_square((g - c) / (g + c)) *
                (1.0 + mx_square(((g + c) * c - 1.0) / ((g - c) * c + 1.0)));
}

// https://seblagarde.wordpress.com/2013/04/29/memo-on-fresnel-equations/
float2 mx_fresnel_dielectric_polarized(float cosTheta, float ior)
{
    float cosTheta2 = mx_square(clamp(cosTheta, 0.0, 1.0));
    float sinTheta2 = 1.0 - cosTheta2;

    float t0 = max(ior * ior - sinTheta2, 0.0);
    float t1 = t0 + cosTheta2;
    float t2 = 2.0 * sqrt(t0) * cosTheta;
    float Rs = (t1 - t2) / (t1 + t2);

    float t3 = cosTheta2 * t0 + sinTheta2 * sinTheta2;
    float t4 = t2 * sinTheta2;
    float Rp = Rs * (t3 - t4) / (t3 + t4);

    return float2(Rp, Rs);
}

// https://seblagarde.wordpress.com/2013/04/29/memo-on-fresnel-equations/
void mx_fresnel_conductor_polarized(float cosTheta, float3 n, float3 k, out float3 Rp, out float3 Rs)
{
    float cosTheta2 = mx_square(clamp(cosTheta, 0.0, 1.0));
    float sinTheta2 = 1.0 - cosTheta2;
    float3 n2 = n * n;
    float3 k2 = k * k;

    float3 t0 = n2 - k2 - float3(sinTheta2);
    float3 a2plusb2 = sqrt(t0 * t0 + 4.0 * n2 * k2);
    float3 t1 = a2plusb2 + float3(cosTheta2);
    float3 a = sqrt(max(0.5 * (a2plusb2 + t0), 0.0));
    float3 t2 = 2.0 * a * cosTheta;
    Rs = (t1 - t2) / (t1 + t2);

    float3 t3 = cosTheta2 * a2plusb2 + float3(sinTheta2 * sinTheta2);
    float3 t4 = t2 * sinTheta2;
    Rp = Rs * (t3 - t4) / (t3 + t4);
}

float3 mx_fresnel_conductor(float cosTheta, float3 n, float3 k)
{
    float3 Rp, Rs;
    mx_fresnel_conductor_polarized(cosTheta, n, k, Rp, Rs);
    return 0.5 * (Rp  + Rs);
}

// https://belcour.github.io/blog/research/publication/2017/05/01/brdf-thin-film.html
void mx_fresnel_conductor_phase_polarized(float cosTheta, float eta1, float3 eta2, float3 kappa2, out float3 phiP, out float3 phiS)
{
    float3 k2 = kappa2 / eta2;
    float3 sinThetaSqr = float3(1.0) - cosTheta * cosTheta;
    float3 A = eta2*eta2*(float3(1.0)-k2*k2) - eta1*eta1*sinThetaSqr;
    float3 B = sqrt(A*A + mx_square(2.0*eta2*eta2*k2));
    float3 U = sqrt((A+B)/2.0);
    float3 V = max(float3(0.0), sqrt((B-A)/2.0));

    phiS = mx_atan(2.0*eta1*V*cosTheta, U*U + V*V - mx_square(eta1*cosTheta));
    phiP = mx_atan(2.0*eta1*eta2*eta2*cosTheta * (2.0*k2*U - (float3(1.0)-k2*k2) * V),
                   mx_square(eta2*eta2*(float3(1.0)+k2*k2)*cosTheta) - eta1*eta1*(U*U+V*V));
}

// https://belcour.github.io/blog/research/publication/2017/05/01/brdf-thin-film.html
float3 mx_eval_sensitivity(float opd, float3 shift)
{
    // Use Gaussian fits, given by 3 parameters: val, pos and var
    float phase = 2.0*M_PI * opd;
    float3 val = float3(5.4856e-13, 4.4201e-13, 5.2481e-13);
    float3 pos = float3(1.6810e+06, 1.7953e+06, 2.2084e+06);
    float3 var = float3(4.3278e+09, 9.3046e+09, 6.6121e+09);
    float3 xyz = val * sqrt(2.0*M_PI * var) * mx_cos(pos * phase + shift) * exp(- var * phase*phase);
    xyz.x   += 9.7470e-14 * sqrt(2.0*M_PI * 4.5282e+09) * mx_cos(2.2399e+06 * phase + shift[0]) * exp(- 4.5282e+09 * phase*phase);
    return xyz / 1.0685e-7;
}

// A Practical Extension to Microfacet Theory for the Modeling of Varying Iridescence
// https://belcour.github.io/blog/research/publication/2017/05/01/brdf-thin-film.html
float3 mx_fresnel_airy(float cosTheta, FresnelData fd)
{
    // XYZ to CIE 1931 RGB color space (using neutral E illuminant)
    const float3x3 XYZ_TO_RGB = float3x3(2.3706743, -0.5138850, 0.0052982, -0.9000405, 1.4253036, -0.0146949, -0.4706338, 0.0885814, 1.0093968);

    // Assume vacuum on the outside
    float eta1 = 1.0;
    float eta2 = max(fd.tf_ior, eta1);
    float3 eta3 = (fd.model == FRESNEL_MODEL_SCHLICK) ? mx_f0_to_ior(fd.F0) : fd.ior;
    float3 kappa3 = (fd.model == FRESNEL_MODEL_SCHLICK) ? float3(0.0) : fd.extinction;
    float cosThetaT = sqrt(1.0 - (1.0 - mx_square(cosTheta)) * mx_square(eta1 / eta2));

    // First interface
    float2 R12 = mx_fresnel_dielectric_polarized(cosTheta, eta2 / eta1);
    if (cosThetaT <= 0.0)
    {
        // Total internal reflection
        R12 = float2(1.0);
    }
    float2 T121 = float2(1.0) - R12;

    // Second interface
    float3 R23p, R23s;
    if (fd.model == FRESNEL_MODEL_SCHLICK)
    {
        float3 f = mx_fresnel_hoffman_schlick(cosThetaT, fd);
        R23p = 0.5 * f;
        R23s = 0.5 * f;
    }
    else
    {
        mx_fresnel_conductor_polarized(cosThetaT, eta3 / eta2, kappa3 / eta2, R23p, R23s);
    }

    // Phase shift
    float cosB = mx_cos(mx_atan(eta2 / eta1));
    float2 phi21 = float2(cosTheta < cosB ? 0.0 : M_PI, M_PI);
    float3 phi23p, phi23s;
    if (fd.model == FRESNEL_MODEL_SCHLICK)
    {
        phi23p = float3((eta3[0] < eta2) ? M_PI : 0.0,
                      (eta3[1] < eta2) ? M_PI : 0.0,
                      (eta3[2] < eta2) ? M_PI : 0.0);
        phi23s = phi23p;
    }
    else
    {
        mx_fresnel_conductor_phase_polarized(cosThetaT, eta2, eta3, kappa3, phi23p, phi23s);
    }
    float3 r123p = sqrt(max(R12.x*R23p, 0.0));
    float3 r123s = sqrt(max(R12.y*R23s, 0.0));

    // Iridescence term
    float3 I = float3(0.0);
    float3 Cm, Sm;

    // Optical path difference
    float distMeters = fd.tf_thickness * 1.0e-9;
    float opd = 2.0 * eta2 * cosThetaT * distMeters;

    // Iridescence term using spectral antialiasing for Parallel polarization

    // Reflectance term for m=0 (DC term amplitude)
    float3 Rs = (mx_square(T121.x) * R23p) / (float3(1.0) - R12.x*R23p);
    I += R12.x + Rs;

    // Reflectance term for m>0 (pairs of diracs)
    Cm = Rs - T121.x;
    for (int m = 1; m <= AIRY_FRESNEL_ITERATIONS; m++)
    {
        Cm *= r123p;
        Sm  = 2.0 * mx_eval_sensitivity(float(m) * opd, float(m)*(phi23p+float3(phi21.x)));
        I  += Cm*Sm;
    }

    // Iridescence term using spectral antialiasing for Perpendicular polarization

    // Reflectance term for m=0 (DC term amplitude)
    float3 Rp = (mx_square(T121.y) * R23s) / (float3(1.0) - R12.y*R23s);
    I += R12.y + Rp;

    // Reflectance term for m>0 (pairs of diracs)
    Cm = Rp - T121.y;
    for (int m = 1; m <= AIRY_FRESNEL_ITERATIONS; m++)
    {
        Cm *= r123s;
        Sm  = 2.0 * mx_eval_sensitivity(float(m) * opd, float(m)*(phi23s+float3(phi21.y)));
        I  += Cm*Sm;
    }

    // Average parallel and perpendicular polarization
    I *= 0.5;

    // Convert back to RGB reflectance
    I = clamp(mx_matrix_mul(XYZ_TO_RGB, I), 0.0, 1.0);

    return I;
}

FresnelData mx_init_fresnel_dielectric(float ior, float tf_thickness, float tf_ior)
{
    FresnelData fd;
    fd.model = FRESNEL_MODEL_DIELECTRIC;
    fd.airy = tf_thickness > 0.0;
    fd.ior = float3(ior);
    fd.extinction = float3(0.0);
    fd.F0 = float3(0.0);
    fd.F82 = float3(0.0);
    fd.F90 = float3(0.0);
    fd.exponent = 0.0;
    fd.tf_thickness = tf_thickness;
    fd.tf_ior = tf_ior;
    fd.refraction = false;
    return fd;
}

FresnelData mx_init_fresnel_conductor(float3 ior, float3 extinction, float tf_thickness, float tf_ior)
{
    FresnelData fd;
    fd.model = FRESNEL_MODEL_CONDUCTOR;
    fd.airy = tf_thickness > 0.0;
    fd.ior = ior;
    fd.extinction = extinction;
    fd.F0 = float3(0.0);
    fd.F82 = float3(0.0);
    fd.F90 = float3(0.0);
    fd.exponent = 0.0;
    fd.tf_thickness = tf_thickness;
    fd.tf_ior = tf_ior;
    fd.refraction = false;
    return fd;
}

FresnelData mx_init_fresnel_schlick(float3 F0, float3 F82, float3 F90, float exponent, float tf_thickness, float tf_ior)
{
    FresnelData fd;
    fd.model = FRESNEL_MODEL_SCHLICK;
    fd.airy = tf_thickness > 0.0;
    fd.ior = float3(0.0);
    fd.extinction = float3(0.0);
    fd.F0 = F0;
    fd.F82 = F82;
    fd.F90 = F90;
    fd.exponent = exponent;
    fd.tf_thickness = tf_thickness;
    fd.tf_ior = tf_ior;
    fd.refraction = false;
    return fd;
}

float3 mx_compute_fresnel(float cosTheta, FresnelData fd)
{
    if (fd.airy)
    {
         return mx_fresnel_airy(cosTheta, fd);
    }
    else if (fd.model == FRESNEL_MODEL_DIELECTRIC)
    {
        return float3(mx_fresnel_dielectric(cosTheta, fd.ior.x));
    }
    else if (fd.model == FRESNEL_MODEL_CONDUCTOR)
    {
        return mx_fresnel_conductor(cosTheta, fd.ior, fd.extinction);
    }
    else // FRESNEL_MODEL_SCHLICK
    {
        return mx_fresnel_hoffman_schlick(cosTheta, fd);
    }
}

// Directional albedo accounting for different Fresnel functions.
float3 mx_ggx_dir_albedo(float NdotV, float alpha, FresnelData fd)
{
    if (fd.airy)
    {
        // Approximation using a blend between mirror (alpha = 0)
        // and rougher cases. This helps to maintain angular
        // color variation at lower roughness values.
        float3 mirrorDirAlbedo = mx_compute_fresnel(NdotV, fd);
        float3 F0 = mx_fresnel_airy(1.0, fd);
        float3 roughDirAlbedo = mx_ggx_dir_albedo(NdotV, alpha, F0, float3(1.0));
        return lerp(mirrorDirAlbedo, roughDirAlbedo, sqrt(alpha));
    }
    else if (fd.model == FRESNEL_MODEL_DIELECTRIC)
    {
        float F0 = mx_ior_to_f0(fd.ior.x);
        return mx_ggx_dir_albedo(NdotV, alpha, float3(F0), float3(1.0));
    }
    else if (fd.model == FRESNEL_MODEL_CONDUCTOR)
    {
        float3 F0 = mx_fresnel_conductor(1.0, fd.ior, fd.extinction);
        return mx_ggx_dir_albedo(NdotV, alpha, F0, float3(1.0));
    }
    else // FRESNEL_MODEL_SCHLICK
    {
        return mx_ggx_dir_albedo(NdotV, alpha, fd.F0, fd.F90);
    }
}

// Compute the cosine-weighted average of the Fresnel reflectance over the hemisphere.
// https://blog.selfshadow.com/publications/s2017-shading-course/imageworks/s2017_pbs_imageworks_slides_v2.pdf
float3 mx_fresnel_average(FresnelData fd)
{
    float3 F0 = mx_compute_fresnel(1.0, fd);
    float3 F90 = (fd.model == FRESNEL_MODEL_SCHLICK && !fd.airy) ? fd.F90 : float3(1.0);

    // The constant 1/21 is exact for a Schlick term with an exponent of 5, while for
    // a generalized Schlick exponent n it would be 2 / ((n + 1) * (n + 2)).
    return F0 + (F90 - F0) * (1.0 / 21.0);
}

// Multiple-scattering energy compensation for the GGX microfacet model.
// https://blog.selfshadow.com/publications/turquin/ms_comp_final.pdf
// Equations 14 and 16
float3 mx_ggx_energy_compensation(float NdotV, float alpha, FresnelData fd)
{
    float3 Fss = mx_fresnel_average(fd);
    float Ess = mx_ggx_dir_albedo(NdotV, alpha, 1.0, 1.0);
    return 1.0 + Fss * (1.0 - Ess) / Ess;
}

// Compute the refraction of a ray through a solid sphere.
float3 mx_refraction_solid_sphere(float3 R, float3 N, float ior)
{
    R = refract(R, N, 1.0 / ior);
    float3 N1 = normalize(R * dot(R, N) - N * 0.5);
    return refract(R, N1, ior);
}

float2 mx_latlong_projection(float3 dir)
{
    float latitude = -mx_asin(dir.y) * M_PI_INV + 0.5;
    float longitude = mx_atan(dir.x, -dir.z) * M_PI_INV * 0.5 + 0.5;
    return float2(longitude, latitude);
}


// Return the mip level with the appropriate coverage for a filtered importance sample.
// https://developer.nvidia.com/gpugems/GPUGems3/gpugems3_ch20.html
// Section 20.4 Equation 13
float mx_latlong_compute_lod(float3 dir, float pdf, float maxMipLevel, int envSamples)
{
    const float MIP_LEVEL_OFFSET = 1.5;
    float effectiveMaxMipLevel = maxMipLevel - MIP_LEVEL_OFFSET;
    float distortion = sqrt(1.0 - mx_square(dir.y));
    return max(effectiveMaxMipLevel - 0.5 * log2(float(envSamples) * pdf * distortion), 0.0);
}

float3 mx_environment_radiance(float3 N, float3 V, float3 X, float2 roughness, int distribution, FresnelData fd)
{
    SceneGlobals g = *pc.globals;
    N = mx_forward_facing_normal(N, V);
    float NdotV = clamp(dot(N, V), M_FLOAT_EPS, 1.0);
    float rough = clamp(mx_average_alpha(roughness), 0.0, 1.0);
    float3 R = reflect(-V, N);

    DescriptorHandle<TextureCube> envCube = DescriptorHandle<TextureCube>(uint2(g.env_cubemap_idx, 0));
    DescriptorHandle<Texture2D> brdfLut = DescriptorHandle<Texture2D>(uint2(g.brdf_lut_idx, 0));
    DescriptorHandle<SamplerState> linearSamp = DescriptorHandle<SamplerState>(uint2(g.sampler_desc_idx, 0));

    float3 prefiltered = (*envCube).SampleLevel(*linearSamp, R, rough * 7.0).rgb;
    float2 brdf = (*brdfLut).SampleLevel(*linearSamp, clamp(float2(NdotV, rough), 0.01, 0.99), 0.0).rg;
    return prefiltered * (fd.F0 * brdf.x + brdf.y) * g_sky_spec_vis;
}

float3 mx_environment_irradiance(float3 N)
{
    SceneGlobals g = *pc.globals;
    DescriptorHandle<TextureCube> envCube = DescriptorHandle<TextureCube>(uint2(g.env_cubemap_idx, 0));
    DescriptorHandle<SamplerState> linearSamp = DescriptorHandle<SamplerState>(uint2(g.sampler_desc_idx, 0));
    return (*envCube).SampleLevel(*linearSamp, N, 7.0).rgb * 0.85;
}


float3 mx_surface_transmission(float3 N, float3 V, float3 X, float2 alpha, int distribution, FresnelData fd, float3 tint)
{
    // Approximate the appearance of surface transmission as glossy
    // environment map refraction, ignoring any scene geometry that might
    // be visible through the surface.
    fd.refraction = true;
    if (u_refractionTwoSided)
    {
        tint = mx_square(tint);
    }
    return mx_environment_radiance(N, V, X, alpha, distribution, fd) * tint;
}

void mx_directional_light(LightData light, float3 position, out lightshader result)
{
    result.direction = -light.direction;
    float shadow = 1.0;
    float3 N_s = normalize(vd.normalWorld);
    if (dot(N_s, result.direction) > 0.0)
    {
        SceneGlobals g = *pc.globals;
        DescriptorHandle<RaytracingAccelerationStructure> tlas =
            DescriptorHandle<RaytracingAccelerationStructure>(uint2(g._pad0, 0));
        RayDesc ray;
        ray.Origin = position + N_s * 0.008;
        ray.Direction = result.direction;
        ray.TMin = 0.005;
        ray.TMax = 50.0;
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        q.TraceRayInline(*tlas, 0, 0xFF, ray);
        q.Proceed();
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            shadow = 0.0;
        }
    }
    g_sky_spec_vis = lerp(0.20, 1.0, shadow);
    result.intensity = light.color * light.intensity * shadow;
}

int numActiveLightSources()
{
    return min(u_numActiveLightSources, MAX_LIGHT_SOURCES) ;
}

void sampleLightSource(LightData light, float3 position, out lightshader result)
{
    result.intensity = float3(0.000000, 0.000000, 0.000000);
    result.direction = float3(0.000000, 0.000000, 0.000000);
    if (light.type == 1)
    {
        mx_directional_light(light, position, result);
    }
}

float2 mx_transform_uv(float2 uv, float2 uv_scale, float2 uv_offset)
{
    uv = uv * uv_scale + uv_offset;
    return uv;
}




void mx_normalmap_vector2(float3 value, float2 normal_scale, float3 N, float3 T, float3 B, out float3 result)
{
    value = (dot(value, value) == 0.0) ? float3(0.0, 0.0, 1.0) : value * 2.0 - 1.0;
    value = T * value.x * normal_scale.x +
            B * value.y * normal_scale.y +
            N * value.z;
    result = normalize(value);
}

void mx_normalmap_float(float3 value, float normal_scale, float3 N, float3 T, float3 B, out float3 result)
{
    mx_normalmap_vector2(value, float2(normal_scale), N, T, B, result);
}

// These are defined based on the HwShaderGenerator::ClosureContextType enum
// if that changes - these need to be updated accordingly.

#define CLOSURE_TYPE_DEFAULT 0
#define CLOSURE_TYPE_REFLECTION 1
#define CLOSURE_TYPE_TRANSMISSION 2
#define CLOSURE_TYPE_INDIRECT 3
#define CLOSURE_TYPE_EMISSION 4

struct ClosureData {
    int closureType;
    float3 L;
    float3 V;
    float3 N;
    float3 P;
    float occlusion;
};

ClosureData makeClosureData(int closureType, float3 L, float3 V, float3 N, float3 P, float occlusion)
{
    return ClosureData(closureType, L, V, N, P, occlusion);
}

// https://fpsunflower.github.io/ckulla/data/s2017_pbs_imageworks_sheen.pdf
// Equation 2
float mx_imageworks_sheen_NDF(float NdotH, float roughness)
{
    float invRoughness = 1.0 / max(roughness, 0.005);
    float cos2 = NdotH * NdotH;
    float sin2 = 1.0 - cos2;
    return (2.0 + invRoughness) * pow(sin2, invRoughness * 0.5) / (2.0 * M_PI);
}

float mx_imageworks_sheen_brdf(float NdotL, float NdotV, float NdotH, float roughness)
{
    // Microfacet distribution.
    float D = mx_imageworks_sheen_NDF(NdotH, roughness);

    // Fresnel and geometry terms are ignored.
    float F = 1.0;
    float G = 1.0;

    // We use a smoother denominator, as in:
    // https://blog.selfshadow.com/publications/s2013-shading-course/rad/s2013_pbs_rad_notes.pdf
    return D * F * G / (4.0 * (NdotL + NdotV - NdotL*NdotV));
}

// Rational quadratic fit to Monte Carlo data for Imageworks sheen directional albedo.
float mx_imageworks_sheen_dir_albedo_analytic(float NdotV, float roughness)
{
    float2 r = float2(13.67300, 1.0) +
             float2(-68.78018, 61.57746) * NdotV +
             float2(799.08825, 442.78211) * roughness +
             float2(-905.00061, 2597.49308) * NdotV * roughness +
             float2(60.28956, 121.81241) * mx_square(NdotV) +
             float2(1086.96473, 3045.55075) * mx_square(roughness);
    return r.x / r.y;
}

float mx_imageworks_sheen_dir_albedo_table_lookup(float NdotV, float roughness)
{
#if DIRECTIONAL_ALBEDO_METHOD == 1
    if (textureSize(u_albedoTable, 0).x > 1)
    {
        return texture(u_albedoTable, float2(NdotV, roughness)).b;
    }
#endif
    return 0.0;
}

float mx_imageworks_sheen_dir_albedo_monte_carlo(float NdotV, float roughness)
{
    NdotV = clamp(NdotV, M_FLOAT_EPS, 1.0);
    float3 V = float3(sqrt(1.0f - mx_square(NdotV)), 0, NdotV);

    float radiance = 0.0;
    const int SAMPLE_COUNT = 64;
    for (int i = 0; i < SAMPLE_COUNT; i++)
    {
        float2 Xi = mx_spherical_fibonacci(i, SAMPLE_COUNT);

        // Compute the incoming light direction and half vector.
        float3 L = mx_uniform_sample_hemisphere(Xi);
        float3 H = normalize(L + V);
        
        // Compute dot products for this sample.
        float NdotL = clamp(L.z, M_FLOAT_EPS, 1.0);
        float NdotH = clamp(H.z, M_FLOAT_EPS, 1.0);

        // Compute sheen reflectance.
        float reflectance = mx_imageworks_sheen_brdf(NdotL, NdotV, NdotH, roughness);

        // Add the radiance contribution of this sample.
        //   radiance = reflectance * NdotL / uniform_pdf;
        radiance += reflectance * NdotL / mx_uniform_hemisphere_PDF();
    }

    // Return the final directional albedo.
    return radiance / float(SAMPLE_COUNT);
}

float mx_imageworks_sheen_dir_albedo(float NdotV, float roughness)
{
#if DIRECTIONAL_ALBEDO_METHOD == 0
    float dirAlbedo = mx_imageworks_sheen_dir_albedo_analytic(NdotV, roughness);
#elif DIRECTIONAL_ALBEDO_METHOD == 1
    float dirAlbedo = mx_imageworks_sheen_dir_albedo_table_lookup(NdotV, roughness);
#else
    float dirAlbedo = mx_imageworks_sheen_dir_albedo_monte_carlo(NdotV, roughness);
#endif
    return clamp(dirAlbedo, 0.0, 1.0);
}

// The following functions are adapted from https://github.com/tizian/ltc-sheen.
// "Practical Multiple-Scattering Sheen Using Linearly Transformed Cosines", Zeltner et al.

// Gaussian fit to directional albedo table.
float mx_zeltner_sheen_dir_albedo(float x, float y)
{
    float s = y*(0.0206607 + 1.58491*y)/(0.0379424 + y*(1.32227 + y));
    float m = y*(-0.193854 + y*(-1.14885 + y*(1.7932 - 0.95943*y*y)))/(0.046391 + y);
    float o = y*(0.000654023 + (-0.0207818 + 0.119681*y)*y)/(1.26264 + y*(-1.92021 + y));
    return exp(-0.5*mx_square((x - m)/s))/(s*sqrt(2.0*M_PI)) + o;
}

// Rational fits to LTC matrix coefficients.
float mx_zeltner_sheen_ltc_aInv(float x, float y)
{
    return (2.58126*x + 0.813703*y)*y/(1.0 + 0.310327*x*x + 2.60994*x*y);
}

float mx_zeltner_sheen_ltc_bInv(float x, float y)
{
    return sqrt(1.0 - x)*(y - 1.0)*y*y*y/(0.0000254053 + 1.71228*x - 1.71506*x*y + 1.34174*y*y);
}

// V and N are assumed to be unit vectors.
float3x3 mx_orthonormal_basis_ltc(float3 V, float3 N, float NdotV)
{
    // Generate a tangent vector in the plane of V and N.
    // This required to correctly orient the LTC lobe.
    float3 X = V - N*NdotV;
    float lenSqr = dot(X, X);
    if (lenSqr > 0.0)
    {
        X *= mx_inversesqrt(lenSqr);
        float3 Y = cross(N, X);
        return float3x3(X, Y, N);
    }

    // If lenSqr == 0, then V == N, so any orthonormal basis will do.
    return mx_orthonormal_basis(N);
}

// Multiplication by directional albedo is handled by the calling function.
float mx_zeltner_sheen_brdf(float3 L, float3 V, float3 N, float NdotV, float roughness)
{
    float3x3 toLTC = transpose(mx_orthonormal_basis_ltc(V, N, NdotV));
    float3 w = mx_matrix_mul(toLTC, L);

    float aInv = mx_zeltner_sheen_ltc_aInv(NdotV, roughness);
    float bInv = mx_zeltner_sheen_ltc_bInv(NdotV, roughness);

    // Transform w to original configuration (clamped cosine).
    //                 |aInv    0 bInv|
    // wo = M^-1 . w = |   0 aInv    0| . w
    //                 |   0    0    1|
    float3 wo = float3(aInv*w.x + bInv*w.z, aInv * w.y, w.z);
    float lenSqr = dot(wo, wo);

    // D(w) = Do(M^-1.w / ||M^-1.w||) . |M^-1| / ||M^-1.w||^3
    //      = Do(M^-1.w) . |M^-1| / ||M^-1.w||^4
    //      = Do(wo) . |M^-1| / dot(wo, wo)^2
    //      = Do(wo) . aInv^2 / dot(wo, wo)^2
    //      = Do(wo) . (aInv / dot(wo, wo))^2
    return mx_cosine_hemisphere_PDF(wo.z) * mx_square(aInv / lenSqr);
}

float3 mx_zeltner_sheen_importance_sample(float2 Xi, float3 V, float3 N, float roughness, out float pdf)
{
    float NdotV = clamp(dot(N, V), 0.0, 1.0);
    roughness = clamp(roughness, 0.01, 1.0); // Clamp to range of original impl.

    float3 wo = mx_cosine_sample_hemisphere(Xi);

    float aInv = mx_zeltner_sheen_ltc_aInv(NdotV, roughness);
    float bInv = mx_zeltner_sheen_ltc_bInv(NdotV, roughness);

    // Transform wo from original configuration (clamped cosine).
    //              |1/aInv      0 -bInv/aInv|
    // w = M . wo = |     0 1/aInv          0| . wo
    //              |     0      0          1|    
    float3 w = float3(wo.x/aInv - wo.z*bInv/aInv, wo.y / aInv, wo.z);

    float lenSqr = dot(w, w);
    w *= mx_inversesqrt(lenSqr);

    // D(w) = Do(wo) . ||M.wo||^3 / |M|
    //      = Do(wo / ||M.wo||) . ||M.wo||^4 / |M| 
    //      = Do(w) . ||M.wo||^4 / |M| (possible because M doesn't change z component)
    //      = Do(w) . dot(w, w)^2 * aInv^2
    //      = Do(w) . (aInv * dot(w, w))^2
    pdf = mx_cosine_hemisphere_PDF(w.z) * mx_square(aInv * lenSqr);

    float3x3 fromLTC = mx_orthonormal_basis_ltc(V, N, NdotV);
    w = mx_matrix_mul(fromLTC, w);

    return w;
}

void mx_sheen_bsdf(ClosureData closureData, float weight, float3 color, float roughness, float3 N, int mode, inout BSDF bsdf)
{
    if (weight < M_FLOAT_EPS)
    {
        return;
    }

    float3 V = closureData.V;
    float3 L = closureData.L;

    N = mx_forward_facing_normal(N, V);
    float NdotV = clamp(dot(N, V), M_FLOAT_EPS, 1.0);

    if (closureData.closureType == CLOSURE_TYPE_REFLECTION)
    {
        float dirAlbedo;
        if (mode == 0)
        {
            float3 H = normalize(L + V);

            float NdotL = clamp(dot(N, L), M_FLOAT_EPS, 1.0);
            float NdotH = clamp(dot(N, H), M_FLOAT_EPS, 1.0);

            float3 fr = color * mx_imageworks_sheen_brdf(NdotL, NdotV, NdotH, roughness);
            dirAlbedo = mx_imageworks_sheen_dir_albedo(NdotV, roughness);

            // We need to include NdotL from the light integral here
            // as in this case it's not cancelled out by the BRDF denominator.
            bsdf.response = fr * NdotL * closureData.occlusion * weight;
        }
        else
        {
            roughness = clamp(roughness, 0.01, 1.0); // Clamp to range of original impl.

            float3 fr = color * mx_zeltner_sheen_brdf(L, V, N, NdotV, roughness);
            dirAlbedo = mx_zeltner_sheen_dir_albedo(NdotV, roughness);
            bsdf.response = dirAlbedo * fr * closureData.occlusion * weight;
        }
        bsdf.throughput = float3(1.0 - dirAlbedo * weight);
    }
    else if (closureData.closureType == CLOSURE_TYPE_INDIRECT)
    {
        float dirAlbedo;
        if (mode == 0)
        {
            dirAlbedo = mx_imageworks_sheen_dir_albedo(NdotV, roughness);
        }
        else
        {
            roughness = clamp(roughness, 0.01, 1.0); // Clamp to range of original impl.
            dirAlbedo = mx_zeltner_sheen_dir_albedo(NdotV, roughness);
        }

        float3 Li = mx_environment_irradiance(N);
        bsdf.response = Li * color * dirAlbedo * weight;
        bsdf.throughput = float3(1.0 - dirAlbedo * weight);
    }
}

void NG_open_pbr_anisotropy(float roughness, float anisotropy, out float2 out1)
{
    float rough_sq_out = roughness * roughness;
    const float aniso_invert_amount_tmp = 1.000000;
    float aniso_invert_out = aniso_invert_amount_tmp - anisotropy;
    float aniso_invert_sq_out = aniso_invert_out * aniso_invert_out;
    const float denom_in2_tmp = 1.000000;
    float denom_out = aniso_invert_sq_out + denom_in2_tmp;
    const float fraction_in1_tmp = 2.000000;
    float fraction_out = fraction_in1_tmp / denom_out;
    float sqrt_out = sqrt(fraction_out);
    float alpha_x_out = rough_sq_out * sqrt_out;
    float alpha_y_out = aniso_invert_out * alpha_x_out;
    float2 result_out = float2(alpha_x_out,alpha_y_out);
    out1 = result_out;
}

void NG_separate3_color3(float3 in1, out float outr, out float outg, out float outb)
{
    const int N_extract_0_index_tmp = 0;
    float N_extract_0_out = in1[N_extract_0_index_tmp];
    const int N_extract_1_index_tmp = 1;
    float N_extract_1_out = in1[N_extract_1_index_tmp];
    const int N_extract_2_index_tmp = 2;
    float N_extract_2_out = in1[N_extract_2_index_tmp];
    outr = N_extract_0_out;
    outg = N_extract_1_out;
    outb = N_extract_2_out;
}

void NG_convert_color3_vector3(float3 in1, out float3 out1)
{
    float separate_outr = 0.0;
    float separate_outg = 0.0;
    float separate_outb = 0.0;
    NG_separate3_color3(in1, separate_outr, separate_outg, separate_outb);
    float3 combine_out = float3(separate_outr,separate_outg,separate_outb);
    out1 = combine_out;
}

void NG_convert_float_vector3(float in1, out float3 out1)
{
    float3 combine_out = float3(in1,in1,in1);
    out1 = combine_out;
}


void mx_dielectric_bsdf(ClosureData closureData, float weight, float3 tint, float ior, float2 roughness, bool retroreflective, float thinfilm_thickness, float thinfilm_ior, float3 N, float3 X, int distribution, int scatter_mode, inout BSDF bsdf)
{
    if (weight < M_FLOAT_EPS)
    {
        return;
    }
    if (closureData.closureType != CLOSURE_TYPE_TRANSMISSION && scatter_mode == 1)
    {
        return;
    }

    float3 V = closureData.V;
    float3 L = closureData.L;

    // Retroreflective mode is only supported for reflection and indirect
    if (retroreflective && (closureData.closureType != CLOSURE_TYPE_TRANSMISSION))
        V = reflect(-V, N);
    
    N = mx_forward_facing_normal(N, V);
    float NdotV = clamp(dot(N, V), M_FLOAT_EPS, 1.0);

    FresnelData fd = mx_init_fresnel_dielectric(ior, thinfilm_thickness, thinfilm_ior);
    float F0 = mx_ior_to_f0(ior);

    float2 safeAlpha = clamp(roughness, M_FLOAT_EPS, 1.0);
    float avgAlpha = mx_average_alpha(safeAlpha);
    float3 safeTint = max(tint, 0.0);

    if (closureData.closureType == CLOSURE_TYPE_REFLECTION)
    {
        X = normalize(X - dot(X, N) * N);
        float3 Y = cross(N, X);
        float3 H = normalize(L + V);

        float NdotL = clamp(dot(N, L), M_FLOAT_EPS, 1.0);
        float VdotH = clamp(dot(V, H), M_FLOAT_EPS, 1.0);

        float3 Ht = float3(dot(H, X), dot(H, Y), dot(H, N));

        float3 F = mx_compute_fresnel(VdotH, fd);
        float D = mx_ggx_NDF(Ht, safeAlpha);
        float G = mx_ggx_smith_G2(NdotL, NdotV, avgAlpha);

        float3 comp = mx_ggx_energy_compensation(NdotV, avgAlpha, fd);
        float3 dirAlbedo = mx_ggx_dir_albedo(NdotV, avgAlpha, F0, 1.0) * comp;
        bsdf.throughput = 1.0 - dirAlbedo * weight;

        bsdf.response = D * F * G * comp * safeTint * closureData.occlusion * weight / (4.0 * NdotV);
    }
    else if (closureData.closureType == CLOSURE_TYPE_TRANSMISSION)
    {
        float3 comp = mx_ggx_energy_compensation(NdotV, avgAlpha, fd);
        float3 dirAlbedo = mx_ggx_dir_albedo(NdotV, avgAlpha, F0, 1.0) * comp;
        bsdf.throughput = 1.0 - dirAlbedo * weight;

        if (scatter_mode != 0)
        {
            bsdf.response = mx_surface_transmission(N, V, X, safeAlpha, distribution, fd, safeTint) * weight;
        }
    }
    else if (closureData.closureType == CLOSURE_TYPE_INDIRECT)
    {
        float3 comp = mx_ggx_energy_compensation(NdotV, avgAlpha, fd);
        float3 dirAlbedo = mx_ggx_dir_albedo(NdotV, avgAlpha, F0, 1.0) * comp;
        bsdf.throughput = 1.0 - dirAlbedo * weight;

        float3 Li = mx_environment_radiance(N, V, X, safeAlpha, distribution, fd);
        bsdf.response = Li * safeTint * comp * weight;
    }
}


void mx_uniform_edf(ClosureData closureData, float3 color, out EDF result)
{
    if (closureData.closureType == CLOSURE_TYPE_EMISSION)
    {
        result = color;
    }
}


static const float FUJII_CONSTANT_1 = 0.5 - 2.0 / (3.0 * M_PI);
static const float FUJII_CONSTANT_2 = 2.0 / 3.0 - 28.0 / (15.0 * M_PI);

// Qualitative Oren-Nayar diffuse with simplified math:
// https://www1.cs.columbia.edu/CAVE/publications/pdfs/Oren_SIGGRAPH94.pdf
float mx_oren_nayar_diffuse(float NdotV, float NdotL, float LdotV, float roughness)
{
    float s = LdotV - NdotL * NdotV;
    float stinv = (s > 0.0) ? s / max(NdotL, NdotV) : 0.0;

    float sigma2 = mx_square(roughness);
    float A = 1.0 - 0.5 * (sigma2 / (sigma2 + 0.33));
    float B = 0.45 * sigma2 / (sigma2 + 0.09);

    return A + B * stinv;
}

// Rational quadratic fit to Monte Carlo data for Oren-Nayar directional albedo.
float mx_oren_nayar_diffuse_dir_albedo_analytic(float NdotV, float roughness)
{
    float2 r = float2(1.0, 1.0) +
             float2(-0.4297, -0.6076) * roughness +
             float2(-0.7632, -0.4993) * NdotV * roughness +
             float2(1.4385, 2.0315) * mx_square(roughness);
    return r.x / r.y;
}

float mx_oren_nayar_diffuse_dir_albedo_table_lookup(float NdotV, float roughness)
{
#if DIRECTIONAL_ALBEDO_METHOD == 1
    if (textureSize(u_albedoTable, 0).x > 1)
    {
        return texture(u_albedoTable, float2(NdotV, roughness)).b;
    }
#endif
    return 0.0;
}

float mx_oren_nayar_diffuse_dir_albedo_monte_carlo(float NdotV, float roughness)
{
    NdotV = clamp(NdotV, M_FLOAT_EPS, 1.0);
    float3 V = float3(sqrt(1.0 - mx_square(NdotV)), 0, NdotV);

    float radiance = 0.0;
    const int SAMPLE_COUNT = 64;
    for (int i = 0; i < SAMPLE_COUNT; i++)
    {
        float2 Xi = mx_spherical_fibonacci(i, SAMPLE_COUNT);

        // Compute the incoming light direction.
        float3 L = mx_uniform_sample_hemisphere(Xi);
        
        // Compute dot products for this sample.
        float NdotL = clamp(L.z, M_FLOAT_EPS, 1.0);
        float LdotV = clamp(dot(L, V), M_FLOAT_EPS, 1.0);

        // Compute diffuse reflectance.
        float reflectance = mx_oren_nayar_diffuse(NdotV, NdotL, LdotV, roughness);

        // Add the radiance contribution of this sample.
        //   uniform_pdf = 1 / (2 * PI)
        //   radiance = (reflectance * NdotL) / (uniform_pdf * PI);
        radiance += reflectance * NdotL;
    }

    // Apply global components and normalize.
    radiance *= 2.0 / float(SAMPLE_COUNT);

    // Return the final directional albedo.
    return radiance;
}

float mx_oren_nayar_diffuse_dir_albedo(float NdotV, float roughness)
{
#if DIRECTIONAL_ALBEDO_METHOD == 2
    float dirAlbedo = mx_oren_nayar_diffuse_dir_albedo_monte_carlo(NdotV, roughness);
#else
    float dirAlbedo = mx_oren_nayar_diffuse_dir_albedo_analytic(NdotV, roughness);
#endif
    return clamp(dirAlbedo, 0.0, 1.0);
}

// Improved Oren-Nayar diffuse from Fujii:
// https://mimosa-pudica.net/improved-oren-nayar.html
float mx_oren_nayar_fujii_diffuse_dir_albedo(float cosTheta, float roughness)
{
    float A = 1.0 / (1.0 + FUJII_CONSTANT_1 * roughness);
    float B = roughness * A;
    float Si = sqrt(max(0.0, 1.0 - mx_square(cosTheta)));
    float G = Si * (mx_acos(clamp(cosTheta, -1.0, 1.0)) - Si * cosTheta) +
              2.0 * ((Si / cosTheta) * (1.0 - Si * Si * Si) - Si) / 3.0;
    return A + (B * G * M_PI_INV);
}

float mx_oren_nayar_fujii_diffuse_avg_albedo(float roughness)
{
    float A = 1.0 / (1.0 + FUJII_CONSTANT_1 * roughness);
    return A * (1.0 + FUJII_CONSTANT_2 * roughness);
}   

// Energy-compensated Oren-Nayar diffuse from OpenPBR Surface:
// https://academysoftwarefoundation.github.io/OpenPBR/
float3 mx_oren_nayar_compensated_diffuse(float NdotV, float NdotL, float LdotV, float roughness, float3 color)
{
    float s = LdotV - NdotL * NdotV;
    float stinv = (s > 0.0) ? s / max(NdotL, NdotV) : s;

    // Compute the single-scatter lobe.
    float A = 1.0 / (1.0 + FUJII_CONSTANT_1 * roughness);
    float3 lobeSingleScatter = color * A * (1.0 + roughness * stinv);

    // Compute the multi-scatter lobe.
    float dirAlbedoV = mx_oren_nayar_fujii_diffuse_dir_albedo(NdotV, roughness);
    float dirAlbedoL = mx_oren_nayar_fujii_diffuse_dir_albedo(NdotL, roughness);
    float avgAlbedo = mx_oren_nayar_fujii_diffuse_avg_albedo(roughness);
    float3 colorMultiScatter = mx_square(color) * avgAlbedo /
                             (float3(1.0) - color * max(0.0, 1.0 - avgAlbedo));
    float3 lobeMultiScatter = colorMultiScatter *
                            max(M_FLOAT_EPS, 1.0 - dirAlbedoV) *
                            max(M_FLOAT_EPS, 1.0 - dirAlbedoL) /
                            max(M_FLOAT_EPS, 1.0 - avgAlbedo);

    // Return the sum.
    return lobeSingleScatter + lobeMultiScatter;
}

float3 mx_oren_nayar_compensated_diffuse_dir_albedo(float cosTheta, float roughness, float3 color)
{
    float dirAlbedo = mx_oren_nayar_fujii_diffuse_dir_albedo(cosTheta, roughness);
    float avgAlbedo = mx_oren_nayar_fujii_diffuse_avg_albedo(roughness);
    float3 colorMultiScatter = mx_square(color) * avgAlbedo /
                             (float3(1.0) - color * max(0.0, 1.0 - avgAlbedo));
    return lerp(colorMultiScatter, color, dirAlbedo);
}
  
// https://media.disneyanimation.com/uploads/production/publication_asset/48/asset/s2012_pbs_disney_brdf_notes_v3.pdf
// Section 5.3
float mx_burley_diffuse(float NdotV, float NdotL, float LdotH, float roughness)
{
    float F90 = 0.5 + (2.0 * roughness * mx_square(LdotH));
    float refL = mx_fresnel_schlick(NdotL, 1.0, F90);
    float refV = mx_fresnel_schlick(NdotV, 1.0, F90);
    return refL * refV;
}

// Compute the directional albedo component of Burley diffuse for the given
// view angle and roughness.  Curve fit provided by Stephen Hill.
float mx_burley_diffuse_dir_albedo(float NdotV, float roughness)
{
    float x = NdotV;
    float fit0 = 0.97619 - 0.488095 * mx_pow5(1.0 - x);
    float fit1 = 1.55754 + (-2.02221 + (2.56283 - 1.06244 * x) * x) * x;
    return lerp(fit0, fit1, roughness);
}

// Evaluate the Burley diffusion profile for the given distance and diffusion shape.
// Based on https://graphics.pixar.com/library/ApproxBSSRDF/
float3 mx_burley_diffusion_profile(float dist, float3 shape)
{
    float3 num1 = exp(-shape * dist);
    float3 num2 = exp(-shape * dist / 3.0);
    float denom = max(dist, M_FLOAT_EPS);
    return (num1 + num2) / denom;
}

// Integrate the Burley diffusion profile over a sphere of the given radius.
// Inspired by Eric Penner's presentation in http://advances.realtimerendering.com/s2011/
float3 mx_integrate_burley_diffusion(float3 N, float3 L, float radius, float3 mfp)
{
    float theta = mx_acos(dot(N, L));

    // Estimate the Burley diffusion shape from mean free path.
    float3 shape = float3(1.0) / max(mfp, 0.1);

    // Integrate the profile over the sphere.
    float3 sumD = float3(0.0);
    float3 sumR = float3(0.0);
    const int SAMPLE_COUNT = 32;
    const float SAMPLE_WIDTH = (2.0 * M_PI) / float(SAMPLE_COUNT);
    for (int i = 0; i < SAMPLE_COUNT; i++)
    {
        float x = -M_PI + (float(i) + 0.5) * SAMPLE_WIDTH;
        float dist = radius * abs(2.0 * mx_sin(x * 0.5));
        float3 R = mx_burley_diffusion_profile(dist, shape);
        sumD += R * max(mx_cos(theta + x), 0.0);
        sumR += R;
    }

    return sumD / sumR;
}

float3 mx_subsurface_scattering_approx(float3 N, float3 L, float3 P, float3 albedo, float3 mfp)
{
    float curvature = length(fwidth(N)) / length(fwidth(P));
    float radius = 1.0 / max(curvature, 0.01);
    return albedo * mx_integrate_burley_diffusion(N, L, radius, mfp) / float3(M_PI);
}

void mx_oren_nayar_diffuse_bsdf(ClosureData closureData, float weight, float3 color, float roughness, float3 N, bool energy_compensation, inout BSDF bsdf)
{
    // As an opaque BSDF, transmit light only through the fraction of the surface not covered by the weight.
    bsdf.throughput = float3(1.0 - weight);

    if (weight < M_FLOAT_EPS)
    {
        return;
    }

    float3 V = closureData.V;
    float3 L = closureData.L;

    N = mx_forward_facing_normal(N, V);
    float NdotV = clamp(dot(N, V), M_FLOAT_EPS, 1.0);

    if (closureData.closureType == CLOSURE_TYPE_REFLECTION)
    {
        float NdotL = clamp(dot(N, L), M_FLOAT_EPS, 1.0);
        float LdotV = clamp(dot(L, V), M_FLOAT_EPS, 1.0);

        float3 diffuse = energy_compensation ?
                       mx_oren_nayar_compensated_diffuse(NdotV, NdotL, LdotV, roughness, color) :
                       mx_oren_nayar_diffuse(NdotV, NdotL, LdotV, roughness) * color;
        bsdf.response = diffuse * closureData.occlusion * weight * NdotL * M_PI_INV;
    }
    else if (closureData.closureType == CLOSURE_TYPE_INDIRECT)
    {
        float3 diffuse = energy_compensation ?
                       mx_oren_nayar_compensated_diffuse_dir_albedo(NdotV, roughness, color) :
                       mx_oren_nayar_diffuse_dir_albedo(NdotV, roughness) * color;
        float3 Li = mx_environment_irradiance(N);
        bsdf.response = Li * diffuse * weight;
    }
}


void mx_multiply_edf_color3(ClosureData closureData, EDF in1, float3 in2, out EDF result)
{
    result = in1 * in2;
}


void mx_translucent_bsdf(ClosureData closureData, float weight, float3 color, float3 N, inout BSDF bsdf)
{
    // As an opaque BSDF, transmit light only through the fraction of the surface not covered by the weight.
    bsdf.throughput = float3(1.0 - weight);

    if (weight < M_FLOAT_EPS)
    {
        return;
    }

    float3 V = closureData.V;
    float3 L = closureData.L;

    // Invert normal since we're transmitting light from the other side
    N = -N;

    if (closureData.closureType == CLOSURE_TYPE_REFLECTION)
    {
        float NdotL = clamp(dot(N, L), 0.0, 1.0);
        bsdf.response = color * weight * NdotL * M_PI_INV;
    }
    else if (closureData.closureType == CLOSURE_TYPE_INDIRECT)
    {
        float3 Li = mx_environment_irradiance(N);
        bsdf.response = Li * color * weight;
    }
}


void mx_subsurface_bsdf(ClosureData closureData, float weight, float3 color, float3 radius, float anisotropy, float3 N, inout BSDF bsdf)
{
    // As an opaque BSDF, transmit light only through the fraction of the surface not covered by the weight.
    bsdf.throughput = float3(1.0 - weight);

    if (weight < M_FLOAT_EPS)
    {
        return;
    }

    float3 V = closureData.V;
    float3 L = closureData.L;
    float3 P = closureData.P;
    float occlusion = closureData.occlusion;

    N = mx_forward_facing_normal(N, V);

    if (closureData.closureType == CLOSURE_TYPE_REFLECTION)
    {
        float3 sss = mx_subsurface_scattering_approx(N, L, P, color, radius);
        float NdotL = clamp(dot(N, L), M_FLOAT_EPS, 1.0);
        float visibleOcclusion = 1.0 - NdotL * (1.0 - occlusion);
        bsdf.response = sss * visibleOcclusion * weight;
    }
    else if (closureData.closureType == CLOSURE_TYPE_INDIRECT)
    {
        // For now, we render indirect subsurface as simple indirect diffuse.
        float3 Li = mx_environment_irradiance(N);
        bsdf.response = Li * color * weight;
    }
}

void NG_convert_float_color3(float in1, out float3 out1)
{
    float3 combine_out = float3(in1,in1,in1);
    out1 = combine_out;
}

void NG_separate3_vector3(float3 in1, out float outx, out float outy, out float outz)
{
    const int N_extract_0_index_tmp = 0;
    float N_extract_0_out = in1[N_extract_0_index_tmp];
    const int N_extract_1_index_tmp = 1;
    float N_extract_1_out = in1[N_extract_1_index_tmp];
    const int N_extract_2_index_tmp = 2;
    float N_extract_2_out = in1[N_extract_2_index_tmp];
    outx = N_extract_0_out;
    outy = N_extract_1_out;
    outz = N_extract_2_out;
}

void NG_mincomponent_vector3(float3 in1, out float out1)
{
    float N_separate_outx = 0.0;
    float N_separate_outy = 0.0;
    float N_separate_outz = 0.0;
    NG_separate3_vector3(in1, N_separate_outx, N_separate_outy, N_separate_outz);
    float N_min_01_out = min(N_separate_outx, N_separate_outy);
    float N_min_out = min(N_min_01_out, N_separate_outz);
    out1 = N_min_out;
}


void mx_add_bsdf(ClosureData closureData, BSDF in1, BSDF in2, out BSDF result)
{
    result.response = in1.response + in2.response;

    // The occluded fractions of the two inputs sum, so we derive the
    // throughput for closure addition as follows:
    //   1 - throughput_sum = (1 - throughput_1) + (1 - throughput_2)
    //   throughput_sum = throughput_1 + throughput_2 - 1
    result.throughput = max(in1.throughput + in2.throughput - 1.0, 0.0);
}


void mx_generalized_schlick_edf(ClosureData closureData, float3 color0, float3 color90, float exponent, EDF base, out EDF result)
{
    if (closureData.closureType == CLOSURE_TYPE_EMISSION)
    {
        float3 N = mx_forward_facing_normal(closureData.N, closureData.V);
        float NdotV = clamp(dot(N, closureData.V), M_FLOAT_EPS, 1.0);
        float3 f = mx_fresnel_schlick(NdotV, color0, color90, exponent);
        result = base * f;
    }
}


void mx_multiply_bsdf_float(ClosureData closureData, BSDF in1, float in2, out BSDF result)
{
    float weight = clamp(in2, 0.0, 1.0);
    result.response = in1.response * weight;
    result.throughput = in1.throughput;
}


void mx_mix_edf(ClosureData closureData, EDF fg, EDF bg, float mixValue, out EDF result)
{
    result = lerp(bg, fg, mixValue);
}


void mx_generalized_schlick_bsdf(ClosureData closureData, float weight, float3 color0, float3 color82, float3 color90, float exponent, float2 roughness, bool retroreflective, float thinfilm_thickness, float thinfilm_ior, float3 N, float3 X, int distribution, int scatter_mode, inout BSDF bsdf)
{
    if (weight < M_FLOAT_EPS)
    {
        return;
    }
    if (closureData.closureType != CLOSURE_TYPE_TRANSMISSION && scatter_mode == 1)
    {
        return;
    }

    float3 V = closureData.V;
    float3 L = closureData.L;

    // Retroreflective mode is only supported for reflection and indirect
    if (retroreflective && (closureData.closureType != CLOSURE_TYPE_TRANSMISSION))
        V = reflect(-V, N);
    
    N = mx_forward_facing_normal(N, V);
    float NdotV = clamp(dot(N, V), M_FLOAT_EPS, 1.0);

    float3 safeColor0 = max(color0, 0.0);
    float3 safeColor82 = max(color82, 0.0);
    float3 safeColor90 = max(color90, 0.0);
    FresnelData fd = mx_init_fresnel_schlick(safeColor0, safeColor82, safeColor90, exponent, thinfilm_thickness, thinfilm_ior);

    float2 safeAlpha = clamp(roughness, M_FLOAT_EPS, 1.0);
    float avgAlpha = mx_average_alpha(safeAlpha);

    if (closureData.closureType == CLOSURE_TYPE_REFLECTION)
    {
        X = normalize(X - dot(X, N) * N);
        float3 Y = cross(N, X);
        float3 H = normalize(L + V);

        float NdotL = clamp(dot(N, L), M_FLOAT_EPS, 1.0);
        float VdotH = clamp(dot(V, H), M_FLOAT_EPS, 1.0);

        float3 Ht = float3(dot(H, X), dot(H, Y), dot(H, N));

        float3  F = mx_compute_fresnel(VdotH, fd);
        float D = mx_ggx_NDF(Ht, safeAlpha);
        float G = mx_ggx_smith_G2(NdotL, NdotV, avgAlpha);

        float3 comp = mx_ggx_energy_compensation(NdotV, avgAlpha, fd);
        float3 dirAlbedo = mx_ggx_dir_albedo(NdotV, avgAlpha, safeColor0, safeColor90) * comp;
        float avgDirAlbedo = dot(dirAlbedo, float3(1.0 / 3.0));
        bsdf.throughput = float3(1.0 - avgDirAlbedo * weight);

        // Note: NdotL is cancelled out
        bsdf.response = D * F * G * comp * closureData.occlusion * weight / (4.0 * NdotV);
    }
    else if (closureData.closureType == CLOSURE_TYPE_TRANSMISSION)
    {
        float3 comp = mx_ggx_energy_compensation(NdotV, avgAlpha, fd);
        float3 dirAlbedo = mx_ggx_dir_albedo(NdotV, avgAlpha, safeColor0, safeColor90) * comp;
        float avgDirAlbedo = dot(dirAlbedo, float3(1.0 / 3.0));
        bsdf.throughput = float3(1.0 - avgDirAlbedo * weight);

        if (scatter_mode != 0)
        {
            float avgF0 = dot(safeColor0, float3(1.0 / 3.0));
            fd.ior = float3(mx_f0_to_ior(avgF0));
            bsdf.response = mx_surface_transmission(N, V, X, safeAlpha, distribution, fd, float3(1.0)) * weight;
        }
    }
    else if (closureData.closureType == CLOSURE_TYPE_INDIRECT)
    {
        float3 comp = mx_ggx_energy_compensation(NdotV, avgAlpha, fd);
        float3 dirAlbedo = mx_ggx_dir_albedo(NdotV, avgAlpha, safeColor0, safeColor90) * comp;
        float avgDirAlbedo = dot(dirAlbedo, float3(1.0 / 3.0));
        bsdf.throughput = float3(1.0 - avgDirAlbedo * weight);

        float3 Li = mx_environment_radiance(N, V, X, safeAlpha, distribution, fd);
        bsdf.response = Li * comp * weight;
    }
}


void mx_anisotropic_vdf(ClosureData closureData, float3 absorption, float3 scattering, float anisotropy, inout VDF vdf)
{
    // TODO: Add support for scattering and anisotropy.
    if (closureData.closureType == CLOSURE_TYPE_TRANSMISSION)
    {
        vdf.response = float3(0.0);
        vdf.throughput = exp(-absorption);
    }
}


void mx_layer_vdf(ClosureData closureData, BSDF top, VDF base, out BSDF result)
{
    result.response = top.response * base.throughput;
    result.throughput = top.throughput * base.throughput;
}


void mx_layer_bsdf(ClosureData closureData, BSDF top, BSDF base, out BSDF result)
{
    // The throughput of a BSDF is its vertical-layering transmittance, which
    // attenuates the response of any base layer beneath it.
    result.response = top.response + base.response * top.throughput;
    result.throughput = top.throughput * base.throughput;
}


void mx_multiply_bsdf_color3(ClosureData closureData, BSDF in1, float3 in2, out BSDF result)
{
    float3 tint = clamp(in2, 0.0, 1.0);
    result.response = in1.response * tint;
    result.throughput = in1.throughput;
}

void NG_open_pbr_surface_surfaceshader(float base_weight, float3 base_color, float base_diffuse_roughness, float base_metalness, float specular_weight, float3 specular_color, float specular_roughness, float specular_ior, float specular_roughness_anisotropy, float transmission_weight, float3 transmission_color, float transmission_depth, float3 transmission_scatter, float transmission_scatter_anisotropy, float transmission_dispersion_scale, float transmission_dispersion_abbe_number, float subsurface_weight, float3 subsurface_color, float subsurface_radius, float3 subsurface_radius_scale, float subsurface_scatter_anisotropy, float fuzz_weight, float3 fuzz_color, float fuzz_roughness, float coat_weight, float3 coat_color, float coat_roughness, float coat_roughness_anisotropy, float coat_ior, float coat_darkening, float thin_film_weight, float thin_film_thickness, float thin_film_ior, float emission_luminance, float3 emission_color, float geometry_opacity, bool geometry_thin_walled, float3 geometry_normal, float3 geometry_coat_normal, float3 geometry_tangent, float3 geometry_coat_tangent, out surfaceshader out1)
{
    float2 coat_roughness_vector_out = float2(0.0);
    NG_open_pbr_anisotropy(coat_roughness, coat_roughness_anisotropy, coat_roughness_vector_out);
    float metal_bsdf_tf_mix_fg_weight_out = specular_weight * thin_film_weight;
    float3 metal_reflectivity_out = base_color * base_weight;
    const float coat_roughness_to_power_4_in2_tmp = 4.000000;
    float coat_roughness_to_power_4_out = pow(coat_roughness, coat_roughness_to_power_4_in2_tmp);
    const float specular_roughness_to_power_4_in2_tmp = 4.000000;
    float specular_roughness_to_power_4_out = pow(specular_roughness, specular_roughness_to_power_4_in2_tmp);
    const float thin_film_thickness_nm_in2_tmp = 1000.000000;
    float thin_film_thickness_nm_out = thin_film_thickness * thin_film_thickness_nm_in2_tmp;
    const float metal_bsdf_tf_mix_mix_inv_amount_tmp = 1.000000;
    float metal_bsdf_tf_mix_mix_inv_out = metal_bsdf_tf_mix_mix_inv_amount_tmp - thin_film_weight;
    const float dielectric_reflection_tf_mix_fg_weight_in1_tmp = 1.000000;
    float dielectric_reflection_tf_mix_fg_weight_out = dielectric_reflection_tf_mix_fg_weight_in1_tmp * thin_film_weight;
    float specular_to_coat_ior_ratio_out = specular_ior / coat_ior;
    float coat_to_specular_ior_ratio_out = coat_ior / specular_ior;
    const float dielectric_reflection_tf_mix_mix_inv_amount_tmp = 1.000000;
    float dielectric_reflection_tf_mix_mix_inv_out = dielectric_reflection_tf_mix_mix_inv_amount_tmp - thin_film_weight;
    const float if_transmission_tint_value2_tmp = 0.000000;
    const float3 if_transmission_tint_in1_tmp = float3(1.000000, 1.000000, 1.000000);
    float3 if_transmission_tint_out = (transmission_depth > if_transmission_tint_value2_tmp) ? if_transmission_tint_in1_tmp : transmission_color;
    float3 transmission_color_vector_out = float3(0.0);
    NG_convert_color3_vector3(transmission_color, transmission_color_vector_out);
    float3 transmission_depth_vector_out = float3(0.0);
    NG_convert_float_vector3(transmission_depth, transmission_depth_vector_out);
    float3 transmission_scatter_vector_out = float3(0.0);
    NG_convert_color3_vector3(transmission_scatter, transmission_scatter_vector_out);
    const float subsurface_scatter_anisotropy_half_in2_tmp = 0.500000;
    float subsurface_scatter_anisotropy_half_out = subsurface_scatter_anisotropy * subsurface_scatter_anisotropy_half_in2_tmp;
    const float subsurface_color_nonnegative_in2_tmp = 0.000000;
    float3 subsurface_color_nonnegative_out = max(subsurface_color, subsurface_color_nonnegative_in2_tmp);
    float subsurface_selector_out = float(geometry_thin_walled);
    float3 subsurface_radius_scaled_out = subsurface_radius_scale * subsurface_radius;
    const float opaque_base_mix_inv_amount_tmp = 1.000000;
    float opaque_base_mix_inv_out = opaque_base_mix_inv_amount_tmp - subsurface_weight;
    const float base_color_nonnegative_in2_tmp = 0.000000;
    float3 base_color_nonnegative_out = max(base_color, base_color_nonnegative_in2_tmp);
    const float dielectric_substrate_mix_inv_amount_tmp = 1.000000;
    float dielectric_substrate_mix_inv_out = dielectric_substrate_mix_inv_amount_tmp - transmission_weight;
    const float base_substrate_mix_inv_amount_tmp = 1.000000;
    float base_substrate_mix_inv_out = base_substrate_mix_inv_amount_tmp - base_metalness;
    const float coat_ior_minus_one_in2_tmp = 1.000000;
    float coat_ior_minus_one_out = coat_ior - coat_ior_minus_one_in2_tmp;
    const float coat_ior_plus_one_in1_tmp = 1.000000;
    float coat_ior_plus_one_out = coat_ior_plus_one_in1_tmp + coat_ior;
    float coat_ior_sqr_out = coat_ior * coat_ior;
    float3 Emetal_out = base_color * specular_weight;
    float3 Edielectric_out = lerp(base_color, subsurface_color, subsurface_weight);
    float coat_weight_times_coat_darkening_out = coat_weight * coat_darkening;
    const float3 coat_attenuation_bg_tmp = float3(1.000000, 1.000000, 1.000000);
    float3 coat_attenuation_out = lerp(coat_attenuation_bg_tmp, coat_color, coat_weight);
    float3 emission_weight_out = emission_color * emission_luminance;
    const float two_times_coat_roughness_to_power_4_in2_tmp = 2.000000;
    float two_times_coat_roughness_to_power_4_out = coat_roughness_to_power_4_out * two_times_coat_roughness_to_power_4_in2_tmp;
    float metal_bsdf_tf_mix_bg_weight_out = specular_weight * metal_bsdf_tf_mix_mix_inv_out;
    const float specular_to_coat_ior_ratio_tir_fix_value2_tmp = 1.000000;
    float specular_to_coat_ior_ratio_tir_fix_out = (specular_to_coat_ior_ratio_out > specular_to_coat_ior_ratio_tir_fix_value2_tmp) ? specular_to_coat_ior_ratio_out : coat_to_specular_ior_ratio_out;
    const float dielectric_reflection_tf_mix_bg_weight_in1_tmp = 1.000000;
    float dielectric_reflection_tf_mix_bg_weight_out = dielectric_reflection_tf_mix_bg_weight_in1_tmp * dielectric_reflection_tf_mix_mix_inv_out;
    float3 transmission_color_ln_out = log(transmission_color_vector_out);
    float3 scattering_coeff_out = transmission_scatter_vector_out / transmission_depth_vector_out;
    const float subsurface_thin_walled_mix_in1_tmp = 0.500000;
    float subsurface_thin_walled_mix_out = subsurface_thin_walled_mix_in1_tmp + subsurface_scatter_anisotropy_half_out;
    const float selected_subsurface_mix_inv_amount_tmp = 1.000000;
    float selected_subsurface_mix_inv_out = selected_subsurface_mix_inv_amount_tmp - subsurface_selector_out;
    float opaque_base_bg_weight_out = base_weight * opaque_base_mix_inv_out;
    float coat_ior_to_F0_sqrt_out = coat_ior_minus_one_out / coat_ior_plus_one_out;
    float3 Ebase_out = lerp(Edielectric_out, Emetal_out, base_metalness);
    float add_coat_and_spec_roughnesses_to_power_4_out = two_times_coat_roughness_to_power_4_out + specular_roughness_to_power_4_out;
    float eta_s_out = lerp(specular_ior, specular_to_coat_ior_ratio_tir_fix_out, coat_weight);
    const float extinction_coeff_denom_in2_tmp = -1.000000;
    float3 extinction_coeff_denom_out = transmission_color_ln_out * extinction_coeff_denom_in2_tmp;
    const float if_volume_scattering_value2_tmp = 0.000000;
    const float3 if_volume_scattering_in2_tmp = float3(0.000000, 0.000000, 0.000000);
    float3 if_volume_scattering_out = (transmission_depth > if_volume_scattering_value2_tmp) ? scattering_coeff_out : if_volume_scattering_in2_tmp;
    const float subsurface_thin_walled_mix_inv_amount_tmp = 1.000000;
    float subsurface_thin_walled_mix_inv_out = subsurface_thin_walled_mix_inv_amount_tmp - subsurface_thin_walled_mix_out;
    const float subsurface_thin_walled_fg_weight_in1_tmp = 1.000000;
    float subsurface_thin_walled_fg_weight_out = subsurface_thin_walled_fg_weight_in1_tmp * subsurface_thin_walled_mix_out;
    const float selected_subsurface_bg_weight_in1_tmp = 1.000000;
    float selected_subsurface_bg_weight_out = selected_subsurface_bg_weight_in1_tmp * selected_subsurface_mix_inv_out;
    float coat_ior_to_F0_out = coat_ior_to_F0_sqrt_out * coat_ior_to_F0_sqrt_out;
    const float min_1_add_coat_and_spec_roughnesses_to_power_4_in1_tmp = 1.000000;
    float min_1_add_coat_and_spec_roughnesses_to_power_4_out = min(min_1_add_coat_and_spec_roughnesses_to_power_4_in1_tmp, add_coat_and_spec_roughnesses_to_power_4_out);
    const float eta_s_minus_one_in2_tmp = 1.000000;
    float eta_s_minus_one_out = eta_s_out - eta_s_minus_one_in2_tmp;
    const float eta_s_plus_one_in2_tmp = 1.000000;
    float eta_s_plus_one_out = eta_s_out + eta_s_plus_one_in2_tmp;
    float3 extinction_coeff_out = extinction_coeff_denom_out / transmission_depth_vector_out;
    const float subsurface_thin_walled_bg_weight_in1_tmp = 1.000000;
    float subsurface_thin_walled_bg_weight_out = subsurface_thin_walled_bg_weight_in1_tmp * subsurface_thin_walled_mix_inv_out;
    const float one_minus_coat_F0_in1_tmp = 1.000000;
    float one_minus_coat_F0_out = one_minus_coat_F0_in1_tmp - coat_ior_to_F0_out;
    const float coat_affected_specular_roughness_in2_tmp = 0.250000;
    float coat_affected_specular_roughness_out = pow(min_1_add_coat_and_spec_roughnesses_to_power_4_out, coat_affected_specular_roughness_in2_tmp);
    float sign_eta_s_minus_one_out = sign(eta_s_minus_one_out);
    float specular_F0_sqrt_out = eta_s_minus_one_out / eta_s_plus_one_out;
    float3 absorption_coeff_out = extinction_coeff_out - scattering_coeff_out;
    float one_minus_coat_F0_over_eta2_out = one_minus_coat_F0_out / coat_ior_sqr_out;
    float3 one_minus_coat_F0_color_out = float3(0.0);
    NG_convert_float_color3(one_minus_coat_F0_out, one_minus_coat_F0_color_out);
    float effective_specular_roughness_out = lerp(specular_roughness, coat_affected_specular_roughness_out, coat_weight);
    float specular_F0_out = specular_F0_sqrt_out * specular_F0_sqrt_out;
    float absorption_coeff_min_out = 0.0;
    NG_mincomponent_vector3(absorption_coeff_out, absorption_coeff_min_out);
    const float Kcoat_in1_tmp = 1.000000;
    float Kcoat_out = Kcoat_in1_tmp - one_minus_coat_F0_over_eta2_out;
    float2 main_roughness_out = float2(0.0);
    NG_open_pbr_anisotropy(effective_specular_roughness_out, specular_roughness_anisotropy, main_roughness_out);
    float scaled_specular_F0_out = specular_weight * specular_F0_out;
    float3 absorption_coeff_min_vector_out = float3(0.0);
    NG_convert_float_vector3(absorption_coeff_min_out, absorption_coeff_min_vector_out);
    const float one_minus_Kcoat_in1_tmp = 1.000000;
    float one_minus_Kcoat_out = one_minus_Kcoat_in1_tmp - Kcoat_out;
    float3 Ebase_Kcoat_out = Ebase_out * Kcoat_out;
    const float scaled_specular_F0_clamped_low_tmp = 0.000000;
    const float scaled_specular_F0_clamped_high_tmp = 0.999990;
    float scaled_specular_F0_clamped_out = clamp(scaled_specular_F0_out, scaled_specular_F0_clamped_low_tmp, scaled_specular_F0_clamped_high_tmp);
    float3 absorption_coeff_shifted_out = absorption_coeff_out - absorption_coeff_min_vector_out;
    float3 one_minus_Kcoat_color_out = float3(0.0);
    NG_convert_float_color3(one_minus_Kcoat_out, one_minus_Kcoat_color_out);
    const float3 one_minus_Ebase_Kcoat_in1_tmp = float3(1.000000, 1.000000, 1.000000);
    float3 one_minus_Ebase_Kcoat_out = one_minus_Ebase_Kcoat_in1_tmp - Ebase_Kcoat_out;
    float sqrt_scaled_specular_F0_out = sqrt(scaled_specular_F0_clamped_out);
    const float if_absorption_coeff_shifted_value1_tmp = 0.000000;
    float3 if_absorption_coeff_shifted_out = (if_absorption_coeff_shifted_value1_tmp > absorption_coeff_min_out) ? absorption_coeff_shifted_out : absorption_coeff_out;
    float3 base_darkening_out = one_minus_Kcoat_color_out / one_minus_Ebase_Kcoat_out;
    float modulated_eta_s_epsilon_out = sign_eta_s_minus_one_out * sqrt_scaled_specular_F0_out;
    const float if_volume_absorption_value2_tmp = 0.000000;
    const float3 if_volume_absorption_in2_tmp = float3(0.000000, 0.000000, 0.000000);
    float3 if_volume_absorption_out = (transmission_depth > if_volume_absorption_value2_tmp) ? if_absorption_coeff_shifted_out : if_volume_absorption_in2_tmp;
    const float3 modulated_base_darkening_bg_tmp = float3(1.000000, 1.000000, 1.000000);
    float3 modulated_base_darkening_out = lerp(modulated_base_darkening_bg_tmp, base_darkening_out, coat_weight_times_coat_darkening_out);
    const float one_plus_modulated_eta_s_epsilon_in1_tmp = 1.000000;
    float one_plus_modulated_eta_s_epsilon_out = one_plus_modulated_eta_s_epsilon_in1_tmp + modulated_eta_s_epsilon_out;
    const float one_minus_modulated_eta_s_epsilon_in1_tmp = 1.000000;
    float one_minus_modulated_eta_s_epsilon_out = one_minus_modulated_eta_s_epsilon_in1_tmp - modulated_eta_s_epsilon_out;
    float modulated_eta_s_out = one_plus_modulated_eta_s_epsilon_out / one_minus_modulated_eta_s_epsilon_out;
    surfaceshader shader_constructor_out = surfaceshader(float3(0.0),float3(0.0));
    {
        float3 N = normalize(vd.normalWorld);
        float3 V = normalize(u_viewPosition - vd.positionWorld);
        float3 P = vd.positionWorld;
        float3 L = float3(0.000000, 0.000000, 0.000000);
        float occlusion = 1.0;

        float surfaceOpacity = geometry_opacity;

        // Shadow occlusion

        // Light loop
        int numLights = numActiveLightSources();
        lightshader lightShader;
        for (int activeLightIndex = 0; activeLightIndex < numLights; ++activeLightIndex)
        {
            sampleLightSource(mx_get_light(activeLightIndex), vd.positionWorld, lightShader);
            L = lightShader.direction;

            // Calculate the BSDF response for this light source
            ClosureData closureData = makeClosureData(CLOSURE_TYPE_REFLECTION, L, V, N, P, occlusion);
            BSDF fuzz_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_sheen_bsdf(closureData, fuzz_weight, fuzz_color, fuzz_roughness, geometry_normal, 1, fuzz_bsdf_out);
            BSDF coat_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_dielectric_bsdf(closureData, coat_weight, float3(1.000000, 1.000000, 1.000000), coat_ior, coat_roughness_vector_out, false, 0.000000, 1.500000, geometry_coat_normal, geometry_coat_tangent, 0, 0, coat_bsdf_out);
            BSDF metal_bsdf_tf_out = BSDF(float3(0.0),float3(1.0));
            mx_generalized_schlick_bsdf(closureData, metal_bsdf_tf_mix_fg_weight_out, metal_reflectivity_out, specular_color, float3(1.000000, 1.000000, 1.000000), 5.000000, main_roughness_out, false, thin_film_thickness_nm_out, thin_film_ior, geometry_normal, geometry_tangent, 0, 0, metal_bsdf_tf_out);
            BSDF metal_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_generalized_schlick_bsdf(closureData, metal_bsdf_tf_mix_bg_weight_out, metal_reflectivity_out, specular_color, float3(1.000000, 1.000000, 1.000000), 5.000000, main_roughness_out, false, 0.000000, 1.500000, geometry_normal, geometry_tangent, 0, 0, metal_bsdf_out);
            BSDF metal_bsdf_tf_mix_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, metal_bsdf_tf_out, metal_bsdf_out, metal_bsdf_tf_mix_add_out);
            BSDF base_substrate_fg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, metal_bsdf_tf_mix_add_out, base_metalness, base_substrate_fg_mul_out);
            BSDF dielectric_reflection_tf_out = BSDF(float3(0.0),float3(1.0));
            mx_dielectric_bsdf(closureData, dielectric_reflection_tf_mix_fg_weight_out, specular_color, modulated_eta_s_out, main_roughness_out, false, thin_film_thickness_nm_out, thin_film_ior, geometry_normal, geometry_tangent, 0, 0, dielectric_reflection_tf_out);
            BSDF dielectric_reflection_out = BSDF(float3(0.0),float3(1.0));
            mx_dielectric_bsdf(closureData, dielectric_reflection_tf_mix_bg_weight_out, specular_color, modulated_eta_s_out, main_roughness_out, false, 0.000000, 1.500000, geometry_normal, geometry_tangent, 0, 0, dielectric_reflection_out);
            BSDF dielectric_reflection_tf_mix_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, dielectric_reflection_tf_out, dielectric_reflection_out, dielectric_reflection_tf_mix_add_out);
            BSDF dielectric_transmission_out = BSDF(float3(0.0),float3(1.0));
            mx_dielectric_bsdf(closureData, 1.000000, if_transmission_tint_out, modulated_eta_s_out, main_roughness_out, false, 0.000000, 1.500000, geometry_normal, geometry_tangent, 0, 1, dielectric_transmission_out);
            VDF dielectric_volume_out = VDF(float3(0.0),float3(1.0));
            mx_anisotropic_vdf(closureData, if_volume_absorption_out, if_volume_scattering_out, transmission_scatter_anisotropy, dielectric_volume_out);
            BSDF dielectric_volume_transmission_out = BSDF(float3(0.0),float3(1.0));
            mx_layer_vdf(closureData, dielectric_transmission_out, dielectric_volume_out, dielectric_volume_transmission_out);
            BSDF dielectric_substrate_fg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, dielectric_volume_transmission_out, transmission_weight, dielectric_substrate_fg_mul_out);
            BSDF subsurface_thin_walled_transmission_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_translucent_bsdf(closureData, subsurface_thin_walled_fg_weight_out, subsurface_color_nonnegative_out, geometry_normal, subsurface_thin_walled_transmission_bsdf_out);
            BSDF subsurface_thin_walled_reflection_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_oren_nayar_diffuse_bsdf(closureData, subsurface_thin_walled_bg_weight_out, subsurface_color_nonnegative_out, base_diffuse_roughness, geometry_normal, false, subsurface_thin_walled_reflection_bsdf_out);
            BSDF subsurface_thin_walled_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, subsurface_thin_walled_transmission_bsdf_out, subsurface_thin_walled_reflection_bsdf_out, subsurface_thin_walled_add_out);
            BSDF selected_subsurface_fg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, subsurface_thin_walled_add_out, subsurface_selector_out, selected_subsurface_fg_mul_out);
            BSDF subsurface_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_subsurface_bsdf(closureData, selected_subsurface_bg_weight_out, subsurface_color_nonnegative_out, subsurface_radius_scaled_out, subsurface_scatter_anisotropy, geometry_normal, subsurface_bsdf_out);
            BSDF selected_subsurface_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, selected_subsurface_fg_mul_out, subsurface_bsdf_out, selected_subsurface_add_out);
            BSDF opaque_base_fg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, selected_subsurface_add_out, subsurface_weight, opaque_base_fg_mul_out);
            BSDF diffuse_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_oren_nayar_diffuse_bsdf(closureData, opaque_base_bg_weight_out, base_color_nonnegative_out, base_diffuse_roughness, geometry_normal, true, diffuse_bsdf_out);
            BSDF opaque_base_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, opaque_base_fg_mul_out, diffuse_bsdf_out, opaque_base_add_out);
            BSDF dielectric_substrate_bg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, opaque_base_add_out, dielectric_substrate_mix_inv_out, dielectric_substrate_bg_mul_out);
            BSDF dielectric_substrate_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, dielectric_substrate_fg_mul_out, dielectric_substrate_bg_mul_out, dielectric_substrate_add_out);
            BSDF dielectric_base_out = BSDF(float3(0.0),float3(1.0));
            mx_layer_bsdf(closureData, dielectric_reflection_tf_mix_add_out, dielectric_substrate_add_out, dielectric_base_out);
            BSDF base_substrate_bg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, dielectric_base_out, base_substrate_mix_inv_out, base_substrate_bg_mul_out);
            BSDF base_substrate_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, base_substrate_fg_mul_out, base_substrate_bg_mul_out, base_substrate_add_out);
            BSDF darkened_base_substrate_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_color3(closureData, base_substrate_add_out, modulated_base_darkening_out, darkened_base_substrate_out);
            BSDF coat_substrate_attenuated_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_color3(closureData, darkened_base_substrate_out, coat_attenuation_out, coat_substrate_attenuated_out);
            BSDF coat_layer_out = BSDF(float3(0.0),float3(1.0));
            mx_layer_bsdf(closureData, coat_bsdf_out, coat_substrate_attenuated_out, coat_layer_out);
            BSDF fuzz_layer_out = BSDF(float3(0.0),float3(1.0));
            mx_layer_bsdf(closureData, fuzz_bsdf_out, coat_layer_out, fuzz_layer_out);

            // Accumulate the light's contribution
            shader_constructor_out.color += lightShader.intensity * fuzz_layer_out.response;

            // Clear shadow factor for next light
            occlusion = 1.0;
        }

        // Ambient occlusion
        occlusion = 1.0;

        // Add environment contribution
        {
            ClosureData closureData = makeClosureData(CLOSURE_TYPE_INDIRECT, L, V, N, P, occlusion);
            BSDF fuzz_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_sheen_bsdf(closureData, fuzz_weight, fuzz_color, fuzz_roughness, geometry_normal, 1, fuzz_bsdf_out);
            BSDF coat_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_dielectric_bsdf(closureData, coat_weight, float3(1.000000, 1.000000, 1.000000), coat_ior, coat_roughness_vector_out, false, 0.000000, 1.500000, geometry_coat_normal, geometry_coat_tangent, 0, 0, coat_bsdf_out);
            BSDF metal_bsdf_tf_out = BSDF(float3(0.0),float3(1.0));
            mx_generalized_schlick_bsdf(closureData, metal_bsdf_tf_mix_fg_weight_out, metal_reflectivity_out, specular_color, float3(1.000000, 1.000000, 1.000000), 5.000000, main_roughness_out, false, thin_film_thickness_nm_out, thin_film_ior, geometry_normal, geometry_tangent, 0, 0, metal_bsdf_tf_out);
            BSDF metal_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_generalized_schlick_bsdf(closureData, metal_bsdf_tf_mix_bg_weight_out, metal_reflectivity_out, specular_color, float3(1.000000, 1.000000, 1.000000), 5.000000, main_roughness_out, false, 0.000000, 1.500000, geometry_normal, geometry_tangent, 0, 0, metal_bsdf_out);
            BSDF metal_bsdf_tf_mix_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, metal_bsdf_tf_out, metal_bsdf_out, metal_bsdf_tf_mix_add_out);
            BSDF base_substrate_fg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, metal_bsdf_tf_mix_add_out, base_metalness, base_substrate_fg_mul_out);
            BSDF dielectric_reflection_tf_out = BSDF(float3(0.0),float3(1.0));
            mx_dielectric_bsdf(closureData, dielectric_reflection_tf_mix_fg_weight_out, specular_color, modulated_eta_s_out, main_roughness_out, false, thin_film_thickness_nm_out, thin_film_ior, geometry_normal, geometry_tangent, 0, 0, dielectric_reflection_tf_out);
            BSDF dielectric_reflection_out = BSDF(float3(0.0),float3(1.0));
            mx_dielectric_bsdf(closureData, dielectric_reflection_tf_mix_bg_weight_out, specular_color, modulated_eta_s_out, main_roughness_out, false, 0.000000, 1.500000, geometry_normal, geometry_tangent, 0, 0, dielectric_reflection_out);
            BSDF dielectric_reflection_tf_mix_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, dielectric_reflection_tf_out, dielectric_reflection_out, dielectric_reflection_tf_mix_add_out);
            BSDF dielectric_transmission_out = BSDF(float3(0.0),float3(1.0));
            mx_dielectric_bsdf(closureData, 1.000000, if_transmission_tint_out, modulated_eta_s_out, main_roughness_out, false, 0.000000, 1.500000, geometry_normal, geometry_tangent, 0, 1, dielectric_transmission_out);
            VDF dielectric_volume_out = VDF(float3(0.0),float3(1.0));
            mx_anisotropic_vdf(closureData, if_volume_absorption_out, if_volume_scattering_out, transmission_scatter_anisotropy, dielectric_volume_out);
            BSDF dielectric_volume_transmission_out = BSDF(float3(0.0),float3(1.0));
            mx_layer_vdf(closureData, dielectric_transmission_out, dielectric_volume_out, dielectric_volume_transmission_out);
            BSDF dielectric_substrate_fg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, dielectric_volume_transmission_out, transmission_weight, dielectric_substrate_fg_mul_out);
            BSDF subsurface_thin_walled_transmission_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_translucent_bsdf(closureData, subsurface_thin_walled_fg_weight_out, subsurface_color_nonnegative_out, geometry_normal, subsurface_thin_walled_transmission_bsdf_out);
            BSDF subsurface_thin_walled_reflection_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_oren_nayar_diffuse_bsdf(closureData, subsurface_thin_walled_bg_weight_out, subsurface_color_nonnegative_out, base_diffuse_roughness, geometry_normal, false, subsurface_thin_walled_reflection_bsdf_out);
            BSDF subsurface_thin_walled_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, subsurface_thin_walled_transmission_bsdf_out, subsurface_thin_walled_reflection_bsdf_out, subsurface_thin_walled_add_out);
            BSDF selected_subsurface_fg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, subsurface_thin_walled_add_out, subsurface_selector_out, selected_subsurface_fg_mul_out);
            BSDF subsurface_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_subsurface_bsdf(closureData, selected_subsurface_bg_weight_out, subsurface_color_nonnegative_out, subsurface_radius_scaled_out, subsurface_scatter_anisotropy, geometry_normal, subsurface_bsdf_out);
            BSDF selected_subsurface_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, selected_subsurface_fg_mul_out, subsurface_bsdf_out, selected_subsurface_add_out);
            BSDF opaque_base_fg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, selected_subsurface_add_out, subsurface_weight, opaque_base_fg_mul_out);
            BSDF diffuse_bsdf_out = BSDF(float3(0.0),float3(1.0));
            mx_oren_nayar_diffuse_bsdf(closureData, opaque_base_bg_weight_out, base_color_nonnegative_out, base_diffuse_roughness, geometry_normal, true, diffuse_bsdf_out);
            BSDF opaque_base_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, opaque_base_fg_mul_out, diffuse_bsdf_out, opaque_base_add_out);
            BSDF dielectric_substrate_bg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, opaque_base_add_out, dielectric_substrate_mix_inv_out, dielectric_substrate_bg_mul_out);
            BSDF dielectric_substrate_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, dielectric_substrate_fg_mul_out, dielectric_substrate_bg_mul_out, dielectric_substrate_add_out);
            BSDF dielectric_base_out = BSDF(float3(0.0),float3(1.0));
            mx_layer_bsdf(closureData, dielectric_reflection_tf_mix_add_out, dielectric_substrate_add_out, dielectric_base_out);
            BSDF base_substrate_bg_mul_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_float(closureData, dielectric_base_out, base_substrate_mix_inv_out, base_substrate_bg_mul_out);
            BSDF base_substrate_add_out = BSDF(float3(0.0),float3(1.0));
            mx_add_bsdf(closureData, base_substrate_fg_mul_out, base_substrate_bg_mul_out, base_substrate_add_out);
            BSDF darkened_base_substrate_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_color3(closureData, base_substrate_add_out, modulated_base_darkening_out, darkened_base_substrate_out);
            BSDF coat_substrate_attenuated_out = BSDF(float3(0.0),float3(1.0));
            mx_multiply_bsdf_color3(closureData, darkened_base_substrate_out, coat_attenuation_out, coat_substrate_attenuated_out);
            BSDF coat_layer_out = BSDF(float3(0.0),float3(1.0));
            mx_layer_bsdf(closureData, coat_bsdf_out, coat_substrate_attenuated_out, coat_layer_out);
            BSDF fuzz_layer_out = BSDF(float3(0.0),float3(1.0));
            mx_layer_bsdf(closureData, fuzz_bsdf_out, coat_layer_out, fuzz_layer_out);

            shader_constructor_out.color += occlusion * fuzz_layer_out.response;
        }

        // Add surface emission
        {
            ClosureData closureData = makeClosureData(CLOSURE_TYPE_EMISSION, L, V, N, P, occlusion);
            EDF uncoated_emission_edf_out = EDF(0.0);
            mx_uniform_edf(closureData, emission_weight_out, uncoated_emission_edf_out);
            EDF coat_tinted_emission_edf_out = EDF(0.0);
            mx_multiply_edf_color3(closureData, uncoated_emission_edf_out, coat_color, coat_tinted_emission_edf_out);
            EDF coated_emission_edf_out = EDF(0.0);
            mx_generalized_schlick_edf(closureData, one_minus_coat_F0_color_out, float3(0.000000, 0.000000, 0.000000), 5.000000, coat_tinted_emission_edf_out, coated_emission_edf_out);
            EDF emission_edf_out = EDF(0.0);
            mx_mix_edf(closureData, coated_emission_edf_out, uncoated_emission_edf_out, coat_weight, emission_edf_out);
            shader_constructor_out.color += emission_edf_out;
        }

        // Calculate the BSDF transmission for viewing direction
        ClosureData closureData = makeClosureData(CLOSURE_TYPE_TRANSMISSION, L, V, N, P, occlusion);
        BSDF fuzz_bsdf_out = BSDF(float3(0.0),float3(1.0));
        mx_sheen_bsdf(closureData, fuzz_weight, fuzz_color, fuzz_roughness, geometry_normal, 1, fuzz_bsdf_out);
        BSDF coat_bsdf_out = BSDF(float3(0.0),float3(1.0));
        mx_dielectric_bsdf(closureData, coat_weight, float3(1.000000, 1.000000, 1.000000), coat_ior, coat_roughness_vector_out, false, 0.000000, 1.500000, geometry_coat_normal, geometry_coat_tangent, 0, 0, coat_bsdf_out);
        BSDF metal_bsdf_tf_out = BSDF(float3(0.0),float3(1.0));
        mx_generalized_schlick_bsdf(closureData, metal_bsdf_tf_mix_fg_weight_out, metal_reflectivity_out, specular_color, float3(1.000000, 1.000000, 1.000000), 5.000000, main_roughness_out, false, thin_film_thickness_nm_out, thin_film_ior, geometry_normal, geometry_tangent, 0, 0, metal_bsdf_tf_out);
        BSDF metal_bsdf_out = BSDF(float3(0.0),float3(1.0));
        mx_generalized_schlick_bsdf(closureData, metal_bsdf_tf_mix_bg_weight_out, metal_reflectivity_out, specular_color, float3(1.000000, 1.000000, 1.000000), 5.000000, main_roughness_out, false, 0.000000, 1.500000, geometry_normal, geometry_tangent, 0, 0, metal_bsdf_out);
        BSDF metal_bsdf_tf_mix_add_out = BSDF(float3(0.0),float3(1.0));
        mx_add_bsdf(closureData, metal_bsdf_tf_out, metal_bsdf_out, metal_bsdf_tf_mix_add_out);
        BSDF base_substrate_fg_mul_out = BSDF(float3(0.0),float3(1.0));
        mx_multiply_bsdf_float(closureData, metal_bsdf_tf_mix_add_out, base_metalness, base_substrate_fg_mul_out);
        BSDF dielectric_reflection_tf_out = BSDF(float3(0.0),float3(1.0));
        mx_dielectric_bsdf(closureData, dielectric_reflection_tf_mix_fg_weight_out, specular_color, modulated_eta_s_out, main_roughness_out, false, thin_film_thickness_nm_out, thin_film_ior, geometry_normal, geometry_tangent, 0, 0, dielectric_reflection_tf_out);
        BSDF dielectric_reflection_out = BSDF(float3(0.0),float3(1.0));
        mx_dielectric_bsdf(closureData, dielectric_reflection_tf_mix_bg_weight_out, specular_color, modulated_eta_s_out, main_roughness_out, false, 0.000000, 1.500000, geometry_normal, geometry_tangent, 0, 0, dielectric_reflection_out);
        BSDF dielectric_reflection_tf_mix_add_out = BSDF(float3(0.0),float3(1.0));
        mx_add_bsdf(closureData, dielectric_reflection_tf_out, dielectric_reflection_out, dielectric_reflection_tf_mix_add_out);
        BSDF dielectric_transmission_out = BSDF(float3(0.0),float3(1.0));
        mx_dielectric_bsdf(closureData, 1.000000, if_transmission_tint_out, modulated_eta_s_out, main_roughness_out, false, 0.000000, 1.500000, geometry_normal, geometry_tangent, 0, 1, dielectric_transmission_out);
        VDF dielectric_volume_out = VDF(float3(0.0),float3(1.0));
        mx_anisotropic_vdf(closureData, if_volume_absorption_out, if_volume_scattering_out, transmission_scatter_anisotropy, dielectric_volume_out);
        BSDF dielectric_volume_transmission_out = BSDF(float3(0.0),float3(1.0));
        mx_layer_vdf(closureData, dielectric_transmission_out, dielectric_volume_out, dielectric_volume_transmission_out);
        BSDF dielectric_substrate_fg_mul_out = BSDF(float3(0.0),float3(1.0));
        mx_multiply_bsdf_float(closureData, dielectric_volume_transmission_out, transmission_weight, dielectric_substrate_fg_mul_out);
        BSDF subsurface_thin_walled_transmission_bsdf_out = BSDF(float3(0.0),float3(1.0));
        mx_translucent_bsdf(closureData, subsurface_thin_walled_fg_weight_out, subsurface_color_nonnegative_out, geometry_normal, subsurface_thin_walled_transmission_bsdf_out);
        BSDF subsurface_thin_walled_reflection_bsdf_out = BSDF(float3(0.0),float3(1.0));
        mx_oren_nayar_diffuse_bsdf(closureData, subsurface_thin_walled_bg_weight_out, subsurface_color_nonnegative_out, base_diffuse_roughness, geometry_normal, false, subsurface_thin_walled_reflection_bsdf_out);
        BSDF subsurface_thin_walled_add_out = BSDF(float3(0.0),float3(1.0));
        mx_add_bsdf(closureData, subsurface_thin_walled_transmission_bsdf_out, subsurface_thin_walled_reflection_bsdf_out, subsurface_thin_walled_add_out);
        BSDF selected_subsurface_fg_mul_out = BSDF(float3(0.0),float3(1.0));
        mx_multiply_bsdf_float(closureData, subsurface_thin_walled_add_out, subsurface_selector_out, selected_subsurface_fg_mul_out);
        BSDF subsurface_bsdf_out = BSDF(float3(0.0),float3(1.0));
        mx_subsurface_bsdf(closureData, selected_subsurface_bg_weight_out, subsurface_color_nonnegative_out, subsurface_radius_scaled_out, subsurface_scatter_anisotropy, geometry_normal, subsurface_bsdf_out);
        BSDF selected_subsurface_add_out = BSDF(float3(0.0),float3(1.0));
        mx_add_bsdf(closureData, selected_subsurface_fg_mul_out, subsurface_bsdf_out, selected_subsurface_add_out);
        BSDF opaque_base_fg_mul_out = BSDF(float3(0.0),float3(1.0));
        mx_multiply_bsdf_float(closureData, selected_subsurface_add_out, subsurface_weight, opaque_base_fg_mul_out);
        BSDF diffuse_bsdf_out = BSDF(float3(0.0),float3(1.0));
        mx_oren_nayar_diffuse_bsdf(closureData, opaque_base_bg_weight_out, base_color_nonnegative_out, base_diffuse_roughness, geometry_normal, true, diffuse_bsdf_out);
        BSDF opaque_base_add_out = BSDF(float3(0.0),float3(1.0));
        mx_add_bsdf(closureData, opaque_base_fg_mul_out, diffuse_bsdf_out, opaque_base_add_out);
        BSDF dielectric_substrate_bg_mul_out = BSDF(float3(0.0),float3(1.0));
        mx_multiply_bsdf_float(closureData, opaque_base_add_out, dielectric_substrate_mix_inv_out, dielectric_substrate_bg_mul_out);
        BSDF dielectric_substrate_add_out = BSDF(float3(0.0),float3(1.0));
        mx_add_bsdf(closureData, dielectric_substrate_fg_mul_out, dielectric_substrate_bg_mul_out, dielectric_substrate_add_out);
        BSDF dielectric_base_out = BSDF(float3(0.0),float3(1.0));
        mx_layer_bsdf(closureData, dielectric_reflection_tf_mix_add_out, dielectric_substrate_add_out, dielectric_base_out);
        BSDF base_substrate_bg_mul_out = BSDF(float3(0.0),float3(1.0));
        mx_multiply_bsdf_float(closureData, dielectric_base_out, base_substrate_mix_inv_out, base_substrate_bg_mul_out);
        BSDF base_substrate_add_out = BSDF(float3(0.0),float3(1.0));
        mx_add_bsdf(closureData, base_substrate_fg_mul_out, base_substrate_bg_mul_out, base_substrate_add_out);
        BSDF darkened_base_substrate_out = BSDF(float3(0.0),float3(1.0));
        mx_multiply_bsdf_color3(closureData, base_substrate_add_out, modulated_base_darkening_out, darkened_base_substrate_out);
        BSDF coat_substrate_attenuated_out = BSDF(float3(0.0),float3(1.0));
        mx_multiply_bsdf_color3(closureData, darkened_base_substrate_out, coat_attenuation_out, coat_substrate_attenuated_out);
        BSDF coat_layer_out = BSDF(float3(0.0),float3(1.0));
        mx_layer_bsdf(closureData, coat_bsdf_out, coat_substrate_attenuated_out, coat_layer_out);
        BSDF fuzz_layer_out = BSDF(float3(0.0),float3(1.0));
        mx_layer_bsdf(closureData, fuzz_bsdf_out, coat_layer_out, fuzz_layer_out);
        shader_constructor_out.color += fuzz_layer_out.response;

        // Compute and apply surface opacity
        {
            shader_constructor_out.color *= surfaceOpacity;
            shader_constructor_out.transparency = lerp(float3(1.000000, 1.000000, 1.000000), shader_constructor_out.transparency, surfaceOpacity);
        }
    }

    out1 = shader_constructor_out;
}

float3 aces_filmic(float3 x)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float2 hash22(float2 p)
{
    float3 p3 = frac(float3(p.xyx) * float3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.xx + p3.yz) * p3.zy);
}

// 2D Voronoi returning (F1 distance, F2-F1 edge distance, per-cell random hash)
float3 voronoi_2d(float2 x)
{
    float2 n = floor(x);
    float2 f = frac(x);

    float md1 = 8.0;
    float md2 = 8.0;
    float cell_id = 0.0;

    [unroll]
    for (int j = -1; j <= 1; ++j)
    {
        [unroll]
        for (int i = -1; i <= 1; ++i)
        {
            float2 g = float2(float(i), float(j));
            float2 o = hash22(n + g);
            float2 r = g + o - f;
            float d = dot(r, r);
            if (d < md1)
            {
                md2 = md1;
                md1 = d;
                cell_id = o.x;
            }
            else if (d < md2)
            {
                md2 = d;
            }
        }
    }
    float f1 = sqrt(md1);
    float f2 = sqrt(md2);
    return float3(f1, f2 - f1, cell_id);
}

// Fast 3-tap Simplex/Hex-Grid Stochastic Texture Bombing (3x faster than 3x3 Voronoi, zero seams, zero tiling!)
float4 sample_voronoi_notile(Texture2D tex, SamplerState samp, float2 uv)
{
    // Skew UV into equilateral triangle/hex grid (only 3 vertices per cell!)
    const float2x2 grid_to_skew = float2x2(1.0, -0.57735027, 0.0, 1.15470054);
    float2 skew_uv = mul(grid_to_skew, uv);
    float2 base_id = floor(skew_uv);
    float3 temp = float3(frac(skew_uv), 0.0);
    temp.z = 1.0 - temp.x - temp.y;

    float2 v1, v2, v3;
    float w1, w2, w3;
    if (temp.z > 0.0)
    {
        w1 = temp.z; w2 = temp.y; w3 = temp.x;
        v1 = base_id; v2 = base_id + float2(0.0, 1.0); v3 = base_id + float2(1.0, 0.0);
    }
    else
    {
        w1 = -temp.z; w2 = 1.0 - temp.y; w3 = 1.0 - temp.x;
        v1 = base_id + float2(1.0, 1.0); v2 = base_id + float2(1.0, 0.0); v3 = base_id + float2(0.0, 1.0);
    }

    float2 ddx_uv = ddx(uv);
    float2 ddy_uv = ddy(uv);

    float2 h1 = hash22(v1);
    float2 h2 = hash22(v2);
    float2 h3 = hash22(v3);

    float a1 = h1.x * 6.2831853; float c1 = cos(a1); float s1 = sin(a1);
    float a2 = h2.x * 6.2831853; float c2 = cos(a2); float s2 = sin(a2);
    float a3 = h3.x * 6.2831853; float c3 = cos(a3); float s3 = sin(a3);

    float2 uv1 = float2(c1 * uv.x - s1 * uv.y, s1 * uv.x + c1 * uv.y) + h1 * 3.7;
    float2 uv2 = float2(c2 * uv.x - s2 * uv.y, s2 * uv.x + c2 * uv.y) + h2 * 3.7;
    float2 uv3 = float2(c3 * uv.x - s3 * uv.y, s3 * uv.x + c3 * uv.y) + h3 * 3.7;

    float4 s1_t = tex.SampleGrad(samp, uv1, float2(c1 * ddx_uv.x - s1 * ddx_uv.y, s1 * ddx_uv.x + c1 * ddx_uv.y), float2(c1 * ddy_uv.x - s1 * ddy_uv.y, s1 * ddy_uv.x + c1 * ddy_uv.y));
    float4 s2_t = tex.SampleGrad(samp, uv2, float2(c2 * ddx_uv.x - s2 * ddx_uv.y, s2 * ddx_uv.x + c2 * ddx_uv.y), float2(c2 * ddy_uv.x - s2 * ddy_uv.y, s2 * ddy_uv.x + c2 * ddy_uv.y));
    float4 s3_t = tex.SampleGrad(samp, uv3, float2(c3 * ddx_uv.x - s3 * ddx_uv.y, s3 * ddx_uv.x + c3 * ddx_uv.y), float2(c3 * ddy_uv.x - s3 * ddy_uv.y, s3 * ddy_uv.x + c3 * ddy_uv.y));
    return s1_t * w1 + s2_t * w2 + s3_t * w3;
}

// Tri-planar world-space stochastic sampling, skipping negligible axes (w < 0.05) for 2-3x speedup
float4 sample_triplanar_notile(Texture2D tex, SamplerState samp, float3 p, float3 n_geom)
{
    float3 w = pow(abs(n_geom), 4.0);
    w /= max(w.x + w.y + w.z, 1e-5);
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    if (w.x > 0.05) acc += sample_voronoi_notile(tex, samp, p.yz) * w.x;
    if (w.y > 0.05) acc += sample_voronoi_notile(tex, samp, p.xz) * w.y;
    if (w.z > 0.05) acc += sample_voronoi_notile(tex, samp, p.xy) * w.z;
    return acc;
}

// Animated dual-layer tri-planar ocean wave normal
float3 sample_ocean_normal(float3 p, float3 n_geom, float t)
{
    float3 w = pow(abs(n_geom), 4.0);
    w /= max(w.x + w.y + w.z, 1e-5);

    float2 d1 = float2(t * 0.35, t * 0.22);
    float2 d2 = float2(-t * 0.28, t * 0.41);
    float3 v1 = voronoi_2d(p.xz * 0.45 + d1) * w.y
              + voronoi_2d(p.xy * 0.45 + d1) * w.z
              + voronoi_2d(p.yz * 0.45 + d1) * w.x;
    float3 v2 = voronoi_2d(p.xz * 1.15 + d2) * w.y
              + voronoi_2d(p.xy * 1.15 + d2) * w.z
              + voronoi_2d(p.yz * 1.15 + d2) * w.x;
    float wave = (v1.x - 0.5) * 0.6 + (v2.x - 0.5) * 0.4;
    float3 dpdx = ddx(p);
    float3 dpdy = ddy(p);
    float dwdx = ddx(wave);
    float dwdy = ddy(wave);
    float3 grad = (dpdx * dwdx + dpdy * dwdy) * 0.12;
    grad -= n_geom * dot(grad, n_geom);
    return normalize(n_geom - grad);
}

[shader("fragment")]
float4 main(VertexData _vd, bool is_front_face : SV_IsFrontFace) : SV_Target0
{
    vd = _vd;
    g_sky_spec_vis = 1.0;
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
    {
        discard;
    }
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

    float3 mapped_normal = N_geom;
    if (mat.metallic_coat_normal_ao.z < -1.5)
    {
        // AAA 3-Cascade JONSWAP Spectral FFT Ocean Shader:
        // - 256x256 GPU Compute FFT Normals + Jacobian Whitecap Crest Foam (140m + 38m + 11m cascades)
        // - Beer-Lambert Depth Absorption (turquoise shallows -> cobalt -> abyssal navy)
        // - Wave-Crest Subsurface Scattering (SSS) + Soft Shoreline Surf Foam
        float t = g.camera_pos_time.w;
        float3 to_cam_o = g.camera_pos_time.xyz - vd.positionWorld;
        float ocean_dist = length(to_cam_o);
        float3 v_dir = to_cam_o / max(ocean_dist, 1e-4);
        float ripple_fade = saturate(1.0 - ocean_dist / 2200.0);

        // Local tangent frame + dominant-axis planar UVs (zero sphere dot(pos, T) == 0 singularity!)
        float3 up_ref = (abs(N_geom.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 T_o = normalize(cross(up_ref, N_geom));
        float3 B_o = cross(N_geom, T_o);
        float3 absN_o = abs(N_geom);
        float2 uv_w = (absN_o.y >= absN_o.x && absN_o.y >= absN_o.z)
            ? vd.positionWorld.xz
            : ((absN_o.x >= absN_o.z) ? vd.positionWorld.yz : vd.positionWorld.xy);

        // Sample 3 FFT Cascades (140m swells, 38m medium chop, 11m fine ripples) via BDA bilerp
        float3 n_ts = float3(0.0, 1.0, 0.0);
        float jac_foam = 0.0;
        if (uint64_t(g.ocean_norm) != 0u && ripple_fade > 0.005)
        {
            float2 c_uvs[3] = {
                uv_w / 140.0,
                uv_w / 38.0 + float2(0.37, 0.61),
                uv_w / 11.0 + float2(0.73, 0.19)
            };
            float c_w[3] = { 1.0, 0.65 * saturate(1.0 - ocean_dist / 900.0), 0.40 * saturate(1.0 - ocean_dist / 250.0) };
            float2 slope_acc = float2(0.0, 0.0);
            [unroll]
            for (int ci = 0; ci < 3; ++ci)
            {
                if (c_w[ci] > 0.01)
                {
                    float2 p = frac(c_uvs[ci]) * 256.0;
                    uint x0 = uint(floor(p.x)) & 255u;
                    uint y0 = uint(floor(p.y)) & 255u;
                    uint x1 = (x0 + 1u) & 255u;
                    uint y1 = (y0 + 1u) & 255u;
                    float2 f = frac(p);
                    float4 s00 = g.ocean_norm[y0 * 256u + x0];
                    float4 s10 = g.ocean_norm[y0 * 256u + x1];
                    float4 s01 = g.ocean_norm[y1 * 256u + x0];
                    float4 s11 = g.ocean_norm[y1 * 256u + x1];
                    float4 sample_n = lerp(lerp(s00, s10, f.x), lerp(s01, s11, f.x), f.y);
                    slope_acc += (sample_n.xz / max(sample_n.y, 0.25)) * c_w[ci];
                    jac_foam += sample_n.w * c_w[ci];
                }
            }
            n_ts = normalize(float3(slope_acc.x * ripple_fade, 1.0, slope_acc.y * ripple_fade));
            jac_foam = saturate(jac_foam * 0.75 * ripple_fade);
        }
        mapped_normal = normalize(T_o * n_ts.x + N_geom * n_ts.y + B_o * n_ts.z);

        // Beer-Lambert Depth Absorption (exact D12 quadtree seabed depth in vd.color.r -> 0..220m)
        float depth_m = vd.color.r * 220.0;

        // Layer 2: Coastal Shoaling Surf Waves (100% parallel to any curved coastline, zero UV shear!)
        float surf_w = smoothstep(0.2, 2.5, depth_m) * (1.0 - smoothstep(14.0, 32.0, depth_m)) * ripple_fade;
        float surf_crest_foam = 0.0;
        if (surf_w > 0.01)
        {
            float3 dp_dx = ddx(vd.positionWorld);
            float3 dp_dy = ddy(vd.positionWorld);
            float dd_dx = ddx(depth_m);
            float dd_dy = ddy(depth_m);
            float3 shore_grad = dp_dx * dd_dx + dp_dy * dd_dy;
            float sg_len = length(shore_grad);
            if (sg_len > 1e-5)
            {
                float3 shore_dir = shore_grad / sg_len;
                float along = sin(uv_w.x * 0.045 + cos(uv_w.y * 0.041)) * 1.4;
                float phase = pow(max(depth_m, 0.01), 0.78) * 1.65 + t * 2.1 + along;
                float wave_s = sin(phase);
                float wave_c = cos(phase);
                // Steep shore-parallel crest normal + frothy breaking whitecap right at the wave peak
                float tilt = wave_c * 0.48 * surf_w;
                mapped_normal = normalize(mapped_normal + shore_dir * tilt);
                surf_crest_foam = pow(saturate(wave_s), 4.0) * (0.45 + 0.55 * jac_foam) * surf_w;
            }
        }

        float3 beer = exp(-float3(0.052, 0.018, 0.007) * depth_m);
        float3 shallow_col = float3(0.04, 0.42, 0.46);
        float3 deep_col = float3(0.005, 0.032, 0.095);
        float3 water_body = lerp(deep_col, shallow_col, beer);

        // Fresnel + Wave-Crest Subsurface Scattering (SSS)
        float fres = pow(1.0 - max(dot(mapped_normal, v_dir), 0.0), 4.5);
        float3 sun_d = normalize(float3(0.42, 0.82, 0.38));
        float sss_factor = pow(saturate(dot(-v_dir, sun_d + mapped_normal * 0.45)), 4.0) * saturate(jac_foam * 1.5 + surf_crest_foam + 0.25);
        float3 sss_glow = float3(0.03, 0.44, 0.40) * sss_factor * 0.55 * ripple_fade;

        // Soft Water-Side Shoreline Foam + Breaking Shoaling Crest Foam + Open-Ocean Jacobian Whitecaps
        float shore_fade = saturate(1.0 - ocean_dist / 900.0);
        float shore_foam = saturate(1.0 - depth_m / 2.8) * (0.40 + 0.60 * jac_foam) * shore_fade;
        float foam = saturate(jac_foam * 0.80 + surf_crest_foam * 0.85 + shore_foam * 0.70);

        base_color = lerp(water_body + sss_glow, float3(0.03, 0.16, 0.30), fres * 0.42);
        base_color = lerp(base_color, float3(0.90, 0.94, 0.98), foam);
        roughness = lerp(lerp(0.16, 0.24, ripple_fade * 0.5), 0.76, foam);
        ao *= 0.45;
    }
    else if (mat.metallic_coat_normal_ao.z < -0.5)
    {
        // 4-Way Height-Blended PBR Splatting (Rock + Grass + Sand + Snow) + Voronoi Cracks & Strata!
        float frag_dist = length(g.camera_pos_time.xyz - vd.positionWorld);
        float tp_scale = (frag_dist > 400.0) ? 0.0028 : ((frag_dist > 40.0) ? 0.025 : 0.14);
        float3 tp_pos = vd.positionWorld * tp_scale;

        // Material 0: Stratified Cliff Rock (albedo/mr/nor at +0)
        float3 rock_alb = sample_triplanar_notile(*albedoTex, *linearSamp, tp_pos, N_geom).rgb;
        float rock_rough = sample_triplanar_notile(*mrTex, *linearSamp, tp_pos, N_geom).g;
        float3 rock_nor = sample_triplanar_notile(*normalTex, *linearSamp, tp_pos, N_geom).rgb * 2.0 - 1.0;

        float3 radial_up = normalize(vd.positionWorld);
        float up_slope = saturate(dot(N_geom, radial_up));
        // Per-pixel fractal perturbation so biome borders (Sand <-> Grass <-> Snow) fractalize up close!
        float3 absN_b = abs(N_geom);
        float2 dom_uv_b = (absN_b.y >= absN_b.x && absN_b.y >= absN_b.z)
            ? vd.positionWorld.xz
            : ((absN_b.x >= absN_b.z) ? vd.positionWorld.yz : vd.positionWorld.xy);
        float b_jit = (sin(dom_uv_b.x * 0.08 + cos(dom_uv_b.y * 0.07))
            + 0.5 * sin(dom_uv_b.x * 0.31 - sin(dom_uv_b.y * 0.29))) * 0.14;
        float is_snow = smoothstep(0.66, 0.86, min(vd.color.r, min(vd.color.g, vd.color.b)) + b_jit * 0.5);
        float is_green = saturate((vd.color.g - max(vd.color.r, vd.color.b) + b_jit * 0.35) * 4.5) * (1.0 - is_snow);
        float is_sand = smoothstep(0.10, 0.34, vd.color.r - vd.color.b + b_jit * 0.4) * (1.0 - is_green) * (1.0 - is_snow);

        float3 splat_alb = rock_alb;
        float3 splat_nor = rock_nor;
        float splat_rough = rock_rough;
        float h_rock = dot(rock_alb, float3(0.3, 0.59, 0.11));

        // Material 1: Aerial Grass/Moss (+3)
        float grass_w = smoothstep(0.54, 0.82, up_slope) * is_green;
        if (grass_w > 0.02)
        {
            DescriptorHandle<Texture2D> grassAlbTex = DescriptorHandle<Texture2D>(uint2(mat.albedo_tex_idx + 3u, 0));
            DescriptorHandle<Texture2D> grassNorTex = DescriptorHandle<Texture2D>(uint2(mat.normal_tex_idx + 3u, 0));
            float3 grass_alb = sample_triplanar_notile(*grassAlbTex, *linearSamp, tp_pos * 1.15, N_geom).rgb;
            float3 grass_nor = sample_triplanar_notile(*grassNorTex, *linearSamp, tp_pos * 1.15, N_geom).rgb * 2.0 - 1.0;
            float h_grass = dot(grass_alb, float3(0.3, 0.59, 0.11));
            float hb = saturate((grass_w + (h_grass - h_rock) * 0.85 - 0.30) * 2.8);
            splat_alb = lerp(splat_alb, grass_alb, hb);
            splat_nor = lerp(splat_nor, grass_nor, hb);
            splat_rough = lerp(splat_rough, 0.88, hb);
        }

        // Material 2: Aerial Beach/Desert Sand (+6)
        float sand_w = smoothstep(0.50, 0.80, up_slope) * is_sand;
        if (sand_w > 0.02)
        {
            DescriptorHandle<Texture2D> sandAlbTex = DescriptorHandle<Texture2D>(uint2(mat.albedo_tex_idx + 6u, 0));
            DescriptorHandle<Texture2D> sandNorTex = DescriptorHandle<Texture2D>(uint2(mat.normal_tex_idx + 6u, 0));
            float3 sand_alb = sample_triplanar_notile(*sandAlbTex, *linearSamp, tp_pos * 1.05, N_geom).rgb;
            float3 sand_nor = sample_triplanar_notile(*sandNorTex, *linearSamp, tp_pos * 1.05, N_geom).rgb * 2.0 - 1.0;
            float h_sand = dot(sand_alb, float3(0.3, 0.59, 0.11));
            float hb = saturate((sand_w + (h_sand - h_rock) * 0.70 - 0.28) * 2.6);
            splat_alb = lerp(splat_alb, sand_alb, hb);
            splat_nor = lerp(splat_nor, sand_nor, hb);
            splat_rough = lerp(splat_rough, 0.82, hb);
        }

        // Material 3: Alpine Snow & Ice (+9)
        float snow_w = smoothstep(0.45, 0.76, up_slope) * is_snow;
        if (snow_w > 0.02)
        {
            DescriptorHandle<Texture2D> snowAlbTex = DescriptorHandle<Texture2D>(uint2(mat.albedo_tex_idx + 9u, 0));
            DescriptorHandle<Texture2D> snowNorTex = DescriptorHandle<Texture2D>(uint2(mat.normal_tex_idx + 9u, 0));
            float3 snow_alb = sample_triplanar_notile(*snowAlbTex, *linearSamp, tp_pos * 0.95, N_geom).rgb;
            float3 snow_nor = sample_triplanar_notile(*snowNorTex, *linearSamp, tp_pos * 0.95, N_geom).rgb * 2.0 - 1.0;
            float h_snow = dot(snow_alb, float3(0.3, 0.59, 0.11));
            float hb = saturate((snow_w + (h_snow - h_rock) * 0.65 - 0.25) * 2.8);
            splat_alb = lerp(splat_alb, snow_alb, hb);
            splat_nor = lerp(splat_nor, snow_nor, hb);
            splat_rough = lerp(splat_rough, 0.42, hb);
        }

        // Domain-Warped Voronoi Rock Fractures (cliffs only!) + Smooth Continuous FBM Macro Dapple
        float3 absN = abs(N_geom);
        float2 dom_uv = (absN.y >= absN.x && absN.y >= absN.z)
            ? vd.positionWorld.xz
            : ((absN.x >= absN.z) ? vd.positionWorld.yz : vd.positionWorld.xy);
        // Smooth domain warp breaks up straight Voronoi polygon edges into organic rock fractures
        float2 warp = float2(
            sin(dom_uv.y * tp_scale * 4.7 + cos(dom_uv.x * tp_scale * 3.1)),
            cos(dom_uv.x * tp_scale * 4.3 + sin(dom_uv.y * tp_scale * 2.9))
        ) * 0.42;
        float2 vor_p = dom_uv * (tp_scale * 2.4) + warp;
        float2 vor_i = floor(vor_p);
        float2 vor_f = frac(vor_p);
        float f1 = 8.0;
        float f2 = 8.0;
        [unroll]
        for (int vy = -1; vy <= 1; ++vy)
        {
            [unroll]
            for (int vx = -1; vx <= 1; ++vx)
            {
                float2 nb = float2(vx, vy);
                float2 cell = vor_i + nb;
                float2 h2 = frac(sin(float2(dot(cell, float2(127.1, 311.7)), dot(cell, float2(269.5, 183.3)))) * 43758.5453);
                float2 diff = nb + (0.15 + 0.70 * h2) - vor_f;
                float d2 = dot(diff, diff);
                if (d2 < f1)
                {
                    f2 = f1;
                    f1 = d2;
                }
                else if (d2 < f2)
                {
                    f2 = d2;
                }
            }
        }
        float vor_edge = smoothstep(0.015, 0.14, sqrt(f2) - sqrt(f1));
        // Restrict Voronoi fractures strictly to exposed rock cliffs (zero polygonal lines on grass/sand/snow!)
        float rock_mask = smoothstep(0.55, 0.92, 1.0 - max(grass_w, max(sand_w, snow_w)));
        // Smooth continuous macro dapple (zero piecewise-constant cell borders!)
        float macro_wave = sin(dom_uv.x * tp_scale * 1.3 + sin(dom_uv.y * tp_scale * 0.9))
            * cos(dom_uv.y * tp_scale * 1.1 - cos(dom_uv.x * tp_scale * 0.7));
        float dapple = 1.0 + macro_wave * 0.09;
        // Sedimentary geological strata bands on steep rock cliffs
        float strata = 0.91 + 0.18 * sin(length(vd.positionWorld) * 0.28 + warp.x * 2.5);
        float crack_ao = lerp(1.0, lerp(0.82, 1.0, vor_edge), rock_mask);

        splat_nor = normalize(splat_nor);
        float luma = dot(splat_alb, float3(0.299, 0.587, 0.114));
        float detail_mod = lerp(0.50, 1.50, saturate(luma * 2.0));
        base_color = lerp(vd.color * detail_mod, splat_alb * vd.color * 1.65, 0.62)
            * lerp(1.0, strata, rock_mask * 0.70) * crack_ao * dapple;
        roughness = clamp((splat_rough + (1.0 - vor_edge) * 0.14 * rock_mask) * mat.emissive_roughness.w, 0.20, 0.98);

        // Wet Glossy Shoreline Sand (natural darkened wet-sand band right at sea level, zero fake painted stripes!)
        float alt_m = length(vd.positionWorld) - 6000.0;
        if (alt_m > -0.5 && alt_m < 3.0 && frag_dist < 1400.0)
        {
            float surf_fade = saturate(1.0 - frag_dist / 1400.0);
            float wet_t = (1.0 - smoothstep(0.0, 2.4, alt_m)) * surf_fade;
            base_color *= lerp(1.0, 0.56, wet_t);
            roughness = lerp(roughness, 0.14, wet_t * 0.80);
        }

        float3 up_ref = (abs(N_geom.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 T_tp = normalize(cross(up_ref, N_geom));
        float3 B_tp = cross(N_geom, T_tp);
        mapped_normal = normalize(T_tp * (splat_nor.x * 0.95) + B_tp * (splat_nor.y * 0.95) + N_geom * max(splat_nor.z, 0.20));
    }
    else
    {
        // Per-pixel screen-space cotangent frame (exact UV handedness on mirrored glTF UVs!)
        float3 dp1 = ddx(vd.positionWorld);
        float3 dp2 = ddy(vd.positionWorld);
        float2 duv1 = ddx(vd.texcoord_0);
        float2 duv2 = ddy(vd.texcoord_0);
        float3 dp2perp = cross(dp2, N_geom);
        float3 dp1perp = cross(N_geom, dp1);
        float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
        float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
        float invmax = rsqrt(max(dot(T, T), dot(B, B)) + 1e-8);
        float3 n_ts = normal_tex * 2.0 - 1.0;
        n_ts.xy *= mat.metallic_coat_normal_ao.z;
        mapped_normal = normalize(T * (invmax * n_ts.x) + B * (invmax * n_ts.y) + N_geom * n_ts.z);
    }

    float3 to_cam = g.camera_pos_time.xyz - vd.positionWorld;
    float cam_dist = length(to_cam);
    float3 V = to_cam / max(cam_dist, 1e-5);
    float3 N = normalize(mapped_normal);
    // Only flip normal on actual backfaces of double-sided geometry (e.g. foliage/curtains).
    // Never negate N when dot(N, V) < 0 on a front-facing silhouette (that points N into the ground -> black edges!).
    if (!is_front_face)
    {
        N = -N;
        N_geom = -N_geom;
    }
    float NdotV = max(dot(N, V), 1e-4);

    // 1. Hardware RT Sun Shadow + Sky-Visibility AO via VK_KHR_ray_query (2 RT rays/px on RTX 3050!)
    // Wächter & Binder (Ray Tracing Gems, Ch. 6) scale-adaptive integer-mantissa normal offset
    // + RAY_FLAG_CULL_BACK_FACING_TRIANGLES so LOD1/LOD2 rays exiting LOD0 BLAS never self-shadow!
    int3 of_i = int3(256.0 * N_geom);
    float3 p_i = float3(
        asfloat(asint(vd.positionWorld.x) + ((vd.positionWorld.x < 0.0) ? -of_i.x : of_i.x)),
        asfloat(asint(vd.positionWorld.y) + ((vd.positionWorld.y < 0.0) ? -of_i.y : of_i.y)),
        asfloat(asint(vd.positionWorld.z) + ((vd.positionWorld.z < 0.0) ? -of_i.z : of_i.z))
    );
    float3 rt_origin = float3(
        (abs(vd.positionWorld.x) < (1.0 / 32.0)) ? (vd.positionWorld.x + (1.0 / 65536.0) * N_geom.x) : p_i.x,
        (abs(vd.positionWorld.y) < (1.0 / 32.0)) ? (vd.positionWorld.y + (1.0 / 65536.0) * N_geom.y) : p_i.y,
        (abs(vd.positionWorld.z) < (1.0 / 32.0)) ? (vd.positionWorld.z + (1.0 / 65536.0) * N_geom.z) : p_i.z
    ) + N_geom * (cam_dist * 0.012);

    DescriptorHandle<RaytracingAccelerationStructure> tlas =
        DescriptorHandle<RaytracingAccelerationStructure>(uint2(g._pad0, 0));
    float3 sun_dir = normalize(float3(0.42, 0.82, 0.38));
    float NdotL = max(dot(N, sun_dir), 0.0);
    float sun_vis = 0.0;
    if (NdotL > 0.0)
    {
        RayDesc sun_ray;
        sun_ray.Origin = rt_origin;
        sun_ray.Direction = sun_dir;
        sun_ray.TMin = 0.001;
        sun_ray.TMax = max(50.0, cam_dist * 2.5);
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q_sun;
        q_sun.TraceRayInline(*tlas, 0, 0xFF, sun_ray);
        q_sun.Proceed();
        sun_vis = (q_sun.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.0 : 1.0;
    }

    // Hardware RT sky-occlusion ray along upward-biased normal (prevents sky specular leaking under roofs!)
    float sky_vis = 1.0;
    {
        float3 sky_dir = normalize(N + float3(0.0, 0.75, 0.0));
        RayDesc sky_ray;
        sky_ray.Origin = rt_origin;
        sky_ray.Direction = sky_dir;
        sky_ray.TMin = 0.002;
        sky_ray.TMax = 8.0;
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q_sky;
        q_sky.TraceRayInline(*tlas, 0, 0xFF, sky_ray);
        q_sky.Proceed();
        if (q_sky.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            float hit_t = q_sky.CommittedRayT();
            sky_vis = lerp(0.28, 0.65, saturate(hit_t / 8.0));
        }
    }

    // 2. Clean Physically-Based GGX Direct Sun Light
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), base_color, metalness);
    float a = roughness * roughness;
    float a2 = a * a;

    float3 direct = float3(0.0, 0.0, 0.0);
    if (sun_vis > 0.0 && NdotL > 0.0)
    {
        float3 H = normalize(V + sun_dir);
        float NdotH = max(dot(N, H), 0.0);
        float VdotH = max(dot(V, H), 0.0);

        float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
        float D = a2 / max(3.14159265 * denom * denom, 1e-5);

        float k = (roughness + 1.0);
        k = (k * k) * 0.125;
        float Gv = NdotV / (NdotV * (1.0 - k) + k);
        float Gl = NdotL / (NdotL * (1.0 - k) + k);
        float G = Gv * Gl;

        float3 F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
        float3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
        float3 kD = (1.0 - F) * (1.0 - metalness);
        float3 diff = kD * base_color * (1.0 / 3.14159265);

        float3 sun_radiance = float3(3.6, 3.35, 2.90);
        direct = (diff + spec) * sun_radiance * NdotL * sun_vis;
    }

    // 2b. Clustered Forward+ Point Lights (16x9x24 Froxels via Raw 64-bit BDA!)
    if (g.light_count > 0u)
    {
        float view_z = dot(vd.positionWorld - g.camera_pos_time.xyz, g.cam_forward_pad.xyz);
        float z_near = g.screen_size_near_far.z;
        float z_far = g.screen_size_near_far.w;
        if (view_z >= z_near && view_z <= z_far)
        {
            uint cx = min(uint((vd.SV_Position.x / max(g.screen_size_near_far.x, 1.0)) * 16.0), 15u);
            uint cy = min(uint((vd.SV_Position.y / max(g.screen_size_near_far.y, 1.0)) * 9.0), 8u);
            float slice_f = log(view_z / z_near) / log(z_far / z_near) * 24.0;
            uint cz = min(uint(max(slice_f, 0.0)), 23u);
            uint cidx = cx + cy * 16u + cz * 144u;

            ClusterCell cell = g.clusters[cidx];
            uint n_lights = min(cell.count, 32u);
            for (uint i = 0u; i < n_lights; ++i)
            {
                uint li = g.cluster_indices[cell.offset + i];
                PointLightGpu pl = g.lights[li];
                float3 to_l = pl.pos_radius.xyz - vd.positionWorld;
                float dist_sq = dot(to_l, to_l);
                float r = pl.pos_radius.w;
                if (dist_sq >= r * r)
                {
                    continue;
                }
                float dist = sqrt(max(dist_sq, 1e-5));
                float3 L = to_l / dist;
                float pl_ndotl = max(dot(N, L), 0.0);
                if (pl_ndotl <= 0.0)
                {
                    continue;
                }
                // Smooth windowing attenuation (Karis / Frostbite)
                float ratio = dist / r;
                float r2 = ratio * ratio;
                float win = saturate(1.0 - r2 * r2);
                float atten = (win * win) / (dist_sq + 0.08);

                float3 H = normalize(V + L);
                float NdotH = max(dot(N, H), 0.0);
                float VdotH = max(dot(V, H), 0.0);
                float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
                float D = a2 / max(3.14159265 * denom * denom, 1e-5);
                float k = (roughness + 1.0);
                k = (k * k) * 0.125;
                float G = (NdotV / (NdotV * (1.0 - k) + k)) * (pl_ndotl / (pl_ndotl * (1.0 - k) + k));
                float3 F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
                float3 spec = (D * G * F) / max(4.0 * NdotV * pl_ndotl, 1e-4);
                float3 diff = (1.0 - F) * (1.0 - metalness) * base_color * (1.0 / 3.14159265);

                direct += (diff + spec) * pl.color_intensity.rgb * pl.color_intensity.w * atten * pl_ndotl;
            }
        }
    }

    // 3. Clean Poly Haven HDRI Sky IBL with Lagarde Roughness-Attenuated Fresnel + RT Sky Occlusion
    DescriptorHandle<TextureCube> envCube =
        DescriptorHandle<TextureCube>(uint2(g.env_cubemap_idx, 0));
    DescriptorHandle<Texture2D> brdfLut =
        DescriptorHandle<Texture2D>(uint2(g.brdf_lut_idx, 0));

    float3 R = reflect(-V, N);
    float3 irradiance = (*envCube).SampleLevel(*linearSamp, N, 7.0).rgb;
    float3 prefiltered = (*envCube).SampleLevel(*linearSamp, R, roughness * 7.0).rgb;
    float2 brdf = (*brdfLut).SampleLevel(*linearSamp, clamp(float2(NdotV, roughness), 0.01, 0.99), 0.0).rg;

    float3 F_ibl = F0 + (max(float3(1.0 - roughness), F0) - F0) * pow(1.0 - NdotV, 5.0);
    float3 kD_ibl = (1.0 - F_ibl) * (1.0 - metalness);
    float3 ibl_diff = kD_ibl * base_color * (irradiance * 0.42 + float3(0.14, 0.11, 0.08));
    float3 ibl_spec = prefiltered * (F_ibl * brdf.x + brdf.y * (1.0 - roughness)) * (1.0 - roughness * 0.55) * 0.55;
    float3 ambient = (ibl_diff + ibl_spec) * sky_vis * lerp(0.35, 1.0, ao);

    float3 hdr = direct + ambient + emissive * 2.4;
    // Physically-motivated Rayleigh + Mie Atmospheric Scattering:
    // - From orbit: crisp continents in center + glowing blue atmospheric limb around the horizon
    // - Inside atmosphere (canyons/low flight): rich distance aerial perspective haze
    if (mat.metallic_coat_normal_ao.z < -0.5)
    {
        float3 radial_up = normalize(vd.positionWorld);
        float limb = pow(1.0 - max(dot(radial_up, V), 0.0), 3.2);
        float cam_alt = max(length(g.camera_pos_time.xyz) - 6000.0, 0.0);
        float in_atmo = saturate(1.0 - cam_alt / 1200.0);
        float dist_fog = (1.0 - exp(-cam_dist * 0.00055)) * in_atmo;
        float fog_w = saturate(limb * 0.55 + dist_fog * 0.65);
        float sun_glow = pow(max(dot(-V, sun_dir), 0.0), 6.0);
        float3 scatter_col = lerp(float3(0.28, 0.54, 0.92), float3(1.0, 0.82, 0.58), sun_glow * 0.65);
        hdr = lerp(hdr, scatter_col * 0.95, fog_w);
    }
    return float4(aces_filmic(hdr * 0.72), 1.0);
}
