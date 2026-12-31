# Neonataku (نيوناتاكو)

An ultra-modern **Vulkan 1.4 GPU-Driven 3D Renderer & Procedural Solar System** written in Rust (`jay-ash`, `winit`, `taffy`, `cosmic-text`, `gltf`, Slang SPIR-V 1.6).

## Preview

https://github.com/CodesOtakuYT/neonataku/releases/download/v0.1.0/preview.mp4

> *[Download / Watch Full Preview (`preview.mp4`)](https://github.com/CodesOtakuYT/neonataku/releases/download/v0.1.0/preview.mp4)*

## Highlights

- **Vulkan 1.4 GPU-Driven Pipeline**
  - **Device Generated Commands (`VK_EXT_device_generated_commands`)** with `VkIndirectExecutionSetEXT` multi-shader dispatch (8 execution-set shader slots, 18 disk-cached `VK_EXT_shader_object` binaries).
  - **Mesh Shaders (`VK_EXT_mesh_shader`)** with meshlet frustum & backface cone culling (`<= 64` vertices / `<= 124` triangles per meshlet).
  - **Bindless Descriptor Heaps (`VK_EXT_descriptor_heap`)** via an engine-lifetime persistent `GlobalDescriptorHeaps` allocator (512 image slots + 4-slot TLAS ring) and Buffer Device Address (`BDA`) data pulling.
  - **Thin Declarative `RenderGraph`** with automatic `Synchronization2` barriers and GPU debug labels.
  - **Reverse-Z Hi-Z Occlusion Culling** (`R32_SFLOAT` mip pyramid downsampled via compute and tested in `cull.comp.slang`).
  - **Hardware Ray-Query Sun Shadows (`VK_KHR_ray_query`)** with FNV-1a quadtree leaf hashing for `0 ms` resident BLAS/TLAS reuse.
  - **Clustered Forward+ Lighting** (`16×9×24` froxel grid) + **MaterialX OpenPBR** + **HDR IBL**.

- **Procedural 5-Planet Solar System & Playable Jet**
  - **Terra** (`12 km` diameter): Adaptive watertight cube-sphere quadtree terrain (`D2`–`D12`), 4-way 1K PBR tri-planar splatting (rock, grass, sand, snow), Voronoi cliff fractures, sedimentary strata, wet shoreline sand, and GPU-driven instanced forests/boulders/grass with LOD0/LOD1 impostors.
  - **256×256 GPU Compute JONSWAP Spectral FFT Ocean**: 3-pass Radix-2 IFFT in `groupshared` memory (`~92 µs`), 3D mesh-shader vertex displacement, 3-cascade normals, Jacobian whitecaps, Beer-Lambert depth absorption, and depth-SDF coastal shoaling surf waves with watertight patch skirts.
  - **Analytical Orbital Cloud Layer**: Rotating domain-warped 3D FBM jet-stream/cyclone clouds rendered in a dedicated transparent pass with exact Reverse-Z `SV_Depth`.
  - **Solar System Worlds**: **Luna** (cratered moon), **Ares** (Martian canyons & polar caps), **Cryo** (fissured ice world), and **Aurelia** (banded golden gas giant with tilted planetary rings).
  - **Quaternion Planetary Camera & Playable 3D Delta-Wing Jet (`[P]`)**: Singularity-free parallel transport across planet surfaces, nearest-planet gravity handoff, altitude-relative speed scaling (`35 m/s` atmospheric → `15,000 m/s` interplanetary warp with automatic orbital braking), dynamic FOV warp (`55° → 77°`), and supersonic radial corner motion blur.

- **Bilingual RTL HUD & Observability**
  - Taffy flexbox layout + `cosmic-text` (English + Arabic RTL) uploaded via `VK_EXT_host_image_copy`.
  - Live `VK_KHR_calibrated_timestamps`, `VK_KHR_present_wait2`, `VK_EXT_present_timing`, VRAM budget telemetry, and planetary navigation readout.

## Controls

| Key / Input | Action |
| :--- | :--- |
| **Left Click** | Lock mouse cursor |
| **`Esc`** | Unlock mouse cursor (press again to exit) |
| **`W` / `A` / `S` / `D`** | Fly / Steer & Throttle |
| **`Q` / `E`** | Descend / Ascend (or Pitch Down / Up in Jet Mode) |
| **`Shift`** | Sprint / Supersonic Interplanetary Boost (FOV warp + corner blur) |
| **`P`** | Toggle **3D Delta-Wing Jet Flight Mode** |
| **`Tab`** / **`[` `]`** | Async switch between scenes (Solar System, Sponza, glTF models) |
| **`M`** | Cycle shading / debug inspection modes |
| **`V`** | Toggle present mode (`FIFO_LATEST_READY` / `IMMEDIATE` / `FIFO`) |
| **`R`** | Reset camera |
| **`1`–`4`** | Instance count presets |

## Building & Running

### Requirements
- **GPU**: Vulkan 1.4 capable GPU with Mesh Shaders, Device Generated Commands, Descriptor Heap, and Ray Query support (tested on NVIDIA RTX 3050).
- **Toolchain**: Rust (`nightly`), MSVC Build Tools (Windows), and `slangc` (Slang shader compiler in `PATH` or `SLANG_DIR`).

### Commands
```bash
# Run the 5-planet solar system
cargo run --release -- --octree-planet

# Run the default glTF scene (Sponza / samples)
cargo run --release

# Run headless GPU self-test & verification
cargo run -- --octree-planet --verify
```

## Project Layout

```text
src/
├── main.rs                 # winit event loop & input routing
├── camera.rs               # Quaternion planetary camera + 3D Jet flight controller
├── octree_planet.rs        # Adaptive quadtree planet, patch cache, scatter, 5-planet solar system, jet mesh
├── gltf_loader.rs          # Parallel glTF 2.0/2.1 importer + meshletizer
├── ibl.rs                  # Radiance .hdr loader & GGX prefilter
├── ui.rs                   # Taffy + cosmic-text RTL HUD
└── vulkan/
    ├── mod.rs              # VulkanRenderer lifecycle, async streaming, frame loop
    ├── passes.rs           # RenderGraph pass recorder (FFT, Cull, Clusters, DGC, Sky, Clouds, Hi-Z, Post, UI)
    ├── descriptor_heap.rs  # Engine-lifetime GlobalDescriptorHeaps (VK_EXT_descriptor_heap)
    ├── dgc.rs              # IndirectExecutionSetEXT + IndirectCommandsLayoutEXT
    ├── hiz.rs              # Reverse-Z Hi-Z mip pyramid + post-processing target
    ├── raytracing.rs       # Hardware RT BLAS/TLAS builder
    ├── render_graph.rs     # Thin declarative Synchronization2 barrier graph
    ├── shaders.rs          # VK_EXT_shader_object loader + disk binary cache
    └── verify.rs           # Headless GPU verification harness

shaders/
├── common.slang            # Shared GPU structs & ACES tonemap
├── rt_common.slang         # Shared inline VK_KHR_ray_query sun shadow helper
├── cull.comp.slang         # Frustum + Hi-Z + LOD + DGC command emission
├── ocean_fft.comp.slang    # 3-pass 256x256 JONSWAP FFT compute
├── hiz.comp.slang          # Conservative Reverse-Z Hi-Z downsample
├── cluster_cull.comp.slang # 16x9x24 froxel light binning
├── scene.task.slang        # Meshlet frustum + backface cone culling
├── scene.mesh.slang        # BDA vertex pull + FFT ocean displacement
├── cube.frag.slang         # DGC Slot 2: MaterialX OpenPBR + Clustered Forward+
├── foliage.frag.slang      # DGC Slot 5: Lean foliage, impostors, planets & jet
├── ocean.frag.slang        # DGC Slot 6: 3-cascade JONSWAP FFT + shoaling surf ocean
├── terrain.frag.slang      # DGC Slot 7: 4-way PBR splatting + Voronoi cliffs + wet sand
├── cloud.frag.slang        # Dedicated analytical orbital cloud layer
└── speed_blur.frag.slang   # Supersonic radial corner motion blur & chromatic warp
```
