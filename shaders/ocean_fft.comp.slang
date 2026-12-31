// Vulkan 1.4 Real-Time 256x256 JONSWAP Spectral FFT Ocean Simulation Compute Shader
// 3-Pass GPU Pipeline (all BDA, zero storage-image layout overhead):
//   Pass 0: JONSWAP Directional Spectrum + Time Evolution + Horizontal 256-pt Radix-2 IFFT (groupshared)
//   Pass 1: Vertical 256-pt Radix-2 IFFT (groupshared) -> Spatial Displacement (Dx, Dy, Dz)
//   Pass 2: Spatial Derivatives -> Exact Surface Normal (Nx, Ny, Nz) + Jacobian Crest Foam

struct OceanFftPushConstants
{
    float2* ping;   // 3 * 256 * 256 complex intermediate (H, Dx, Dz)
    float4* disp;   // 256 * 256 spatial (Dx, Dy, Dz, 0)
    float4* norm;   // 256 * 256 spatial (Nx, Ny, Nz, JacobianFoam)
    float time;
    uint pass_idx;
};

[[vk::push_constant]]
OceanFftPushConstants pc;

static const uint N = 256u;
static const uint LOG2_N = 8u;
static const float PI = 3.14159265359;
static const float TWO_PI = 6.28318530718;
static const float G = 9.81;
static const float PATCH_L = 140.0; // Base cascade physical wavelength in meters

float2 cmul(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

float2 cexp(float theta)
{
    return float2(cos(theta), sin(theta));
}

// Deterministic Box-Muller Gaussian random pair in N(0, 1) from integer wavevector (ix, iy)
float2 gauss2(int2 p)
{
    uint h1 = uint(p.x * 374761393 + p.y * 668265263 + 1442695041);
    h1 = (h1 ^ (h1 >> 13)) * 1274126177u;
    float u1 = max(float(h1 ^ (h1 >> 16)) / 4294967295.0, 1e-6);

    uint h2 = uint(p.x * 1597334677 + p.y * 3812015801 + 2654435761);
    h2 = (h2 ^ (h2 >> 13)) * 1274126177u;
    float u2 = float(h2 ^ (h2 >> 16)) / 4294967295.0;

    float r = sqrt(-2.0 * log(u1));
    return float2(r * cos(TWO_PI * u2), r * sin(TWO_PI * u2));
}

// Empirical JONSWAP + Directional Spreading Ocean Spectrum h0(k)
float2 jonswap_h0(int2 n_idx)
{
    if (n_idx.x == 0 && n_idx.y == 0)
        return float2(0.0, 0.0);

    float2 k = float2(n_idx) * (TWO_PI / PATCH_L);
    float k_len = length(k);
    float omega = sqrt(G * k_len);

    // Wind parameters: 18 m/s wind, 120 km fetch, peak enhancement gamma = 3.3
    float wind_speed = 18.0;
    float fetch = 120000.0;
    float alpha = 0.076 * pow((wind_speed * wind_speed) / (fetch * G), 0.22);
    float omega_p = 22.0 * pow((G * G) / (wind_speed * fetch), 1.0 / 3.0);
    float sigma = (omega <= omega_p) ? 0.07 : 0.09;
    float r_exp = exp(-0.5 * pow((omega - omega_p) / (sigma * omega_p), 2.0));
    float gamma_factor = pow(3.3, r_exp);

    // JONSWAP S(omega)
    float s_omega = (alpha * G * G / pow(omega, 5.0))
        * exp(-1.25 * pow(omega_p / omega, 4.0))
        * gamma_factor;

    // Convert S(omega) -> S(k) via Jacobian d(omega)/dk / k = G / (2 * omega * k)
    float d_omega_dk = 0.5 * sqrt(G / k_len);
    float s_k = s_omega * (d_omega_dk / k_len);

    // Directional spreading along primary wind direction
    float2 wind_dir = normalize(float2(0.82, 0.57));
    float cos_theta = dot(k / k_len, wind_dir);
    float spread = max(cos_theta, 0.0);
    spread = lerp(0.18, spread * spread, 0.85);

    // Short-wave capillary damping + physical Beaufort-8 swell calibration (~3.5m significant wave height)
    float damp = exp(-k_len * k_len * 0.008);
    float dk = TWO_PI / PATCH_L;
    float amp = sqrt(max(2.0 * s_k * spread * damp * dk * dk, 0.0)) * 14.0;

    return gauss2(n_idx) * amp;
}

uint bit_reverse_8(uint x)
{
    x = ((x & 0x55u) << 1u) | ((x & 0xAAu) >> 1u);
    x = ((x & 0x33u) << 2u) | ((x & 0xCCu) >> 2u);
    return ((x & 0x0Fu) << 4u) | ((x & 0xF0u) >> 4u);
}

groupshared float2 s_h[N];
groupshared float2 s_dx[N];
groupshared float2 s_dz[N];

void run_ifft_256(uint tid)
{
    [unroll]
    for (uint stage = 0u; stage < LOG2_N; ++stage)
    {
        uint half_len = 1u << stage;
        uint full_len = half_len << 1u;
        uint group = tid / full_len;
        uint j = tid % full_len;
        uint pair_idx = (j < half_len) ? (tid + half_len) : (tid - half_len);
        uint k_tw = j % half_len;

        // Inverse FFT twiddle factor: exp(+2*pi*i*k / full_len)
        float angle = TWO_PI * float(k_tw) / float(full_len);
        float2 w = cexp(angle);

        float2 h_a = s_h[tid];
        float2 h_b = s_h[pair_idx];
        float2 dx_a = s_dx[tid];
        float2 dx_b = s_dx[pair_idx];
        float2 dz_a = s_dz[tid];
        float2 dz_b = s_dz[pair_idx];
        GroupMemoryBarrierWithGroupSync();

        if (j < half_len)
        {
            s_h[tid]  = h_a  + cmul(w, h_b);
            s_dx[tid] = dx_a + cmul(w, dx_b);
            s_dz[tid] = dz_a + cmul(w, dz_b);
        }
        else
        {
            s_h[tid]  = h_b  - cmul(w, h_a);
            s_dx[tid] = dx_b - cmul(w, dx_a);
            s_dz[tid] = dz_b - cmul(w, dz_a);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint tid = gtid.x;
    uint stride = N * N;

    if (pc.pass_idx == 0u)
    {
        // Pass 0: Row `y = gid.y` — Evaluate JONSWAP h(k, t) + Horizontal 256-pt IFFT
        uint y = gid.y;
        uint rev_x = bit_reverse_8(tid);
        int2 n_idx = int2(int(rev_x) - int(N / 2u), int(y) - int(N / 2u));

        float2 k = float2(n_idx) * (TWO_PI / PATCH_L);
        float k_len = max(length(k), 1e-5);
        float omega = sqrt(G * k_len);
        float phase = omega * pc.time;

        float2 h0_p = jonswap_h0(n_idx);
        float2 h0_m = jonswap_h0(-n_idx);
        h0_m.y = -h0_m.y; // complex conjugate h0*(-k)

        float2 h_kt = cmul(h0_p, cexp(phase)) + cmul(h0_m, cexp(-phase));
        // Horizontal chop displacement spectra: -i * (k / |k|) * h(k, t)
        float2 minus_i_h = float2(h_kt.y, -h_kt.x);
        float2 dx_kt = minus_i_h * (k.x / k_len);
        float2 dz_kt = minus_i_h * (k.y / k_len);

        s_h[tid] = h_kt;
        s_dx[tid] = dx_kt;
        s_dz[tid] = dz_kt;
        GroupMemoryBarrierWithGroupSync();

        run_ifft_256(tid);

        uint out_idx = y * N + tid;
        pc.ping[out_idx] = s_h[tid];
        pc.ping[stride + out_idx] = s_dx[tid];
        pc.ping[2u * stride + out_idx] = s_dz[tid];
    }
    else if (pc.pass_idx == 1u)
    {
        // Pass 1: Column `x = gid.x` — Vertical 256-pt IFFT -> Spatial Displacement
        uint x = gid.x;
        uint rev_y = bit_reverse_8(tid);
        uint in_idx = rev_y * N + x;

        s_h[tid] = pc.ping[in_idx];
        s_dx[tid] = pc.ping[stride + in_idx];
        s_dz[tid] = pc.ping[2u * stride + in_idx];
        GroupMemoryBarrierWithGroupSync();

        run_ifft_256(tid);

        // Checkerboard sign (-1)^(x + y) to unshift centered DC frequency
        float sign = (((x + tid) & 1u) != 0u) ? -1.0 : 1.0;
        float chop = 1.35;
        float dy = s_h[tid].x * sign;
        float dx = s_dx[tid].x * sign * chop;
        float dz = s_dz[tid].x * sign * chop;

        pc.disp[tid * N + x] = float4(dx, dy, dz, 0.0);
    }
    else
    {
        // Pass 2: Extract Exact Surface Normal + Jacobian Crest Foam (dispatch (1, 256, 1))
        uint y = gid.y;
        uint x = tid;
        uint xm = (x + N - 1u) & (N - 1u);
        uint xp = (x + 1u) & (N - 1u);
        uint ym = (y + N - 1u) & (N - 1u);
        uint yp = (y + 1u) & (N - 1u);

        float3 dL = pc.disp[y * N + xm].xyz;
        float3 dR = pc.disp[y * N + xp].xyz;
        float3 dD = pc.disp[ym * N + x].xyz;
        float3 dU = pc.disp[yp * N + x].xyz;

        float two_cell = 2.0 * (PATCH_L / float(N));
        float3 d_dx = (dR - dL) / two_cell;
        float3 d_dz = (dU - dD) / two_cell;

        float3 T = float3(1.0 + d_dx.x, d_dx.y, d_dx.z);
        float3 B = float3(d_dz.x, d_dz.y, 1.0 + d_dz.z);
        float3 norm = normalize(cross(B, T));

        // Jacobian determinant of horizontal displacement: J < 0 => breaking wave crest!
        float jxx = 1.0 + d_dx.x;
        float jzz = 1.0 + d_dz.z;
        float jxz = d_dz.x;
        float jzx = d_dx.z;
        float jacobian = jxx * jzz - jxz * jzx;
        float foam = smoothstep(0.62, -0.15, jacobian);

        pc.norm[y * N + x] = float4(norm, foam);
    }
}
