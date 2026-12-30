# 1. Architecture and frame budget

The slice is a custom Vulkan 1.3 renderer in C++20 with HLSL shaders. Everything described here is built and
runs in `aether_slice`. Two kinds of number appear below, and they are not equally strong:

- **Measured:** draw calls, triangles, instances, shader invocations and memory. They come from the profiling
  runs in `docs/data` and do not depend on the GPU.
- **Planned:** GPU milliseconds. No physical GPU was available, so these are estimates to be replaced by
  `tools/report.py run` on real hardware. Timings from the software Vulkan driver are never used as budgets.

## Decisions

| Question | Decision | Reason |
|---|---|---|
| Engine | Custom Vulkan 1.3, C++20, HLSL compiled to SPIR-V and to DXIL | It can be compiled, validated and regression-tested in the environment this was written in; UE 5 cannot. [Document 5](05_vertical_slice_plan.md) maps the design to UE 5 settings. |
| Geometry | GPU-driven indirect instancing with two-phase Hi-Z culling | The CPU cost does not grow with prop count, and no mesh-shader hardware is needed. |
| Shading | Deferred G-buffer with clustered lights; holograms and rain drawn forward | One shaded sample per pixel however dense the clutter, and up to 256 lights. |
| Reflections | One planar mirror for the hero surface, then screen-space tracing, then a local cube probe | Planar is the only non-ray-traced method that shows what is off screen. The other two hide the places it does not cover. |
| Atmosphere | Froxel volume, 160 x 90 x 64 | Searchlights, headlights and smog share one lighting model with the surfaces. |
| Light units | cd/m², cd and lux everywhere; stored values are pre-exposed | Lamps can be compared with real ones, and 16-bit targets keep their precision from trench to orbital dock. |
| Anti-aliasing | Own temporal resolve, also used to upscale 1440p to 4K | Depth, motion and reactivity inputs are the ones vendor upscalers expect, so one can replace it later. |

## Hardware contract

The device layer checks this at start-up and names the first missing feature (`missingFeature` in
`src/rhi/device.cpp`).

| Feature | Status | Used for |
|---|---|---|
| Vulkan 1.3: dynamic rendering, synchronization2, maintenance4, demote | Required | Pass setup and barriers |
| Bindless descriptors (descriptor indexing, partially bound, update after bind) | Required | Every texture and buffer is addressed by index |
| `drawIndirectCount`, multi-draw indirect with first instance | Required | One draw call per view and pipeline |
| Min/max reduction samplers | Required | Hi-Z pyramids, probe hit distance |
| `shaderClipDistance` | Required | Mirror-plane clipping |
| Format-less storage writes, scalar block layout, independent blend, depth clamp | Required | Compute post-processing, shared structs, shadows |
| Pipeline statistics queries | Optional | Overdraw checks; without them the counters read zero |
| Mesh shaders | Not used | Reported only. Meshlet culling could replace the vertex path later; see [document 2](02_procedural_instancing.md#open-ends) |
| Ray query / RT cores | Not used | Reported only. The natural next step for reflections of moving objects off screen |

The D3D12 equivalent is feature level 12_1, resource binding tier 3 and shader model 6.8 (`SV_StartInstanceLocation`).
The shaders compile to DXIL; a D3D12 backend is not part of the slice.

## Conventions

Right-handed world, Z up, metres. View space is x right, y down, z forward. Depth is reverse-Z with an infinite far
plane (near 0.1 m, cleared to 0). Everything on the GPU is relative to the camera: cell origins are subtracted on the
CPU in double precision, so the world can be planet-sized without vertex jitter.

## Frame overview

```mermaid
flowchart LR
  subgraph CPU
    direction TB
    A[Stream cells] --> B[Score lights]
    B --> C[Rank mirror planes]
    C --> D[Build cull batches]
  end
  subgraph Geometry
    direction TB
    E[Cull and depth, early] --> F[Hi-Z] --> G[Cull and depth, late] --> H[G-buffer]
  end
  subgraph Views
    direction TB
    I[Shadow cascades and spots] --> J[Planar mirror and blur]
    I --> K[Probe, one face per frame]
  end
  subgraph Light
    direction TB
    L[Light clusters] --> M[Fog volume]
    N[AO] --> O[Screen-space reflections]
    M --> P[Lighting]
    O --> P
  end
  subgraph Image
    direction TB
    Q[Holograms, rain] --> R[TAA] --> S[Exposure, HUD] --> T[Bloom and streaks] --> U[Tone map]
  end
  CPU --> Geometry --> Views --> Light --> Image
```

The passes in execution order, as recorded by the frame graph. "async" marks work that touches no graphics state and
could move to an async compute queue; the slice still submits everything to one queue.

<!-- begin:passes -->
| # | Pass | What it does | Writes | Queue |
| ---: | --- | --- | --- | --- |
| 1 | `upload` | Copy streamed cells, lights and per-frame tables from the ring buffer | buffers |  |
| 2 | `cull.early` | Cull every active view; the main view tests last frame's Hi-Z | buffers |  |
| 3 | `prepass.early` | Depth of what survived | `depth` |  |
| 4 | `hiz.early` | Furthest-depth pyramid from that depth | `hi-z` |  |
| 5 | `cull.late` | Re-test everything the early phase called occluded | buffers |  |
| 6 | `prepass.late` | Depth of the disoccluded rest | `depth` |  |
| 7 | `hiz.final` | Pyramid for the next frame and for traced reflections | `hi-z` |  |
| 8 | `gbuffer` | Uber material with depth test EQUAL: one shaded sample per pixel | `gbuffer.base`, `gbuffer.normal`, `gbuffer.material`, `gbuffer.emissive`, `gbuffer.motion`, `depth` |  |
| 9 | `shadow.cascades` | Three cascades of the orbital searchlight | `shadow.cascades` |  |
| 10 | `shadow.spots` | Headlight and pursuit searchlight maps | `shadow.spots` |  |
| 11 | `planar` | Mirrored forward view of the top ranked water plane | `planar.color`, `planar.depth` |  |
| 12 | `planar.blur` | Hit-distance-aware mip chain for rough reflections | `planar.color` |  |
| 13 | `probe.capture` | One 128 px cube face of the static city per frame | `probe.capture`, `probe.depth` |  |
| 14 | `probe.filter` | Mip chain and ambient SH, only when all six faces are new | `probe.capture` |  |
| 15 | `probe.prefilter` | GGX prefilter, only when all six faces are new | `probe.prefiltered` |  |
| 16 | `lights.cluster` | Assign lights to 32 x 18 x 24 view clusters | buffers | async |
| 17 | `fog.inject` | Scattering and extinction per froxel: shadowed sun, lamps, vents, smog | `fog.injected` | async |
| 18 | `fog.temporal` | Reproject and clamp last frame's volume | `fog.scatter1` | async |
| 19 | `fog.integrate` | Front-to-back integral | `fog.integrated` | async |
| 20 | `ao` | Half-resolution horizon AO and bilateral filter | `ao.raw`, `ao` | async |
| 21 | `hiz.near` | Nearest-depth pyramid for the reflection tracer | `hi-z.near` |  |
| 22 | `ssr` | Half-resolution hierarchical trace between both pyramids | `ssr` |  |
| 23 | `lighting` | Clustered lights, shadows, ambient, reflection blend, fog | `scene.lit` |  |
| 24 | `transparent` | Holograms, rain, sparks and vapour with motion vectors | `scene.lit`, `gbuffer.motion`, `depth` |  |
| 25 | `taa` | Temporal anti-aliasing and upscaling to the output size | `taa.history1` |  |
| 26 | `scene.pyramid` | Blurred scene colour for next frame's rough reflections | `scene.pyramid` |  |
| 27 | `exposure` | 128-bin histogram and eye adaptation | buffers |  |
| 28 | `hud` | Visor symbology in scene units, before bloom | `post.hud` |  |
| 29 | `bloom.down` | Karis prefilter and dual-filter downsample | `bloom.down` | async |
| 30 | `bloom.up` | Dual-filter upsample with slight dispersion | `bloom.down`, `bloom.up` | async |
| 31 | `bloom.streak` | Horizontal-only chain for anamorphic streaks | `streak.down*`, `streak.up*` | async |
| 32 | `tonemap` | Composite, vignette, AgX or PQ, dither | `output` |  |
<!-- end -->

Three ordering choices matter:

- **Hi-Z is built twice.** The first pyramid holds only what was visible last frame and decides what the late phase
  must add. The second one is complete and serves the next frame and the reflection tracer.
- **Shadows come before the mirror**, because the mirrored view and the probe are lit with the same cascades.
- **The HUD is composited before bloom**, in scene units. The visor symbology glows and streaks like any other lamp,
  and it cannot shimmer because it is drawn after the temporal resolve.

## Render targets

<!-- begin:images -->
| Image | Format | Size at 1440p | MB 1440p | MB 2160p60 | Alive (pass) |
| --- | --- | --- | ---: | ---: | ---: |
| `gbuffer.base` | RGBA8_SRGB | 2560 x 1440 | 14.1 | 14.1 | 8-23 |
| `gbuffer.normal` | RGB10A2 | 2560 x 1440 | 14.1 | 14.1 | 8-23 |
| `gbuffer.material` | RGBA8 | 2560 x 1440 | 14.1 | 14.1 | 8-23 |
| `gbuffer.emissive` | R11G11B10F | 2560 x 1440 | 14.1 | 14.1 | 8-23 |
| `gbuffer.motion` | RG16F | 2560 x 1440 | 14.1 | 14.1 | 8-25 |
| `depth` | D32F | 2560 x 1440 | 14.1 | 14.1 | 3-25 |
| `hi-z` | R32F | 2048 x 1024, 12 mips | 10.7 | 10.7 | kept |
| `hi-z.near` | R32F | 1024 x 512, 11 mips | 2.7 | 2.7 | 21-22 |
| `shadow.cascades` | D32F | 2048 x 2048, 3 layers | 48.0 | 48.0 | 9-24 |
| `shadow.spots` | D32F | 1024 x 1024, 4 layers | 16.0 | 16.0 | 10-23 |
| `planar.color` | RGBA16F | 1280 x 736, 2 layers, 6 mips | 19.2 | 19.2 | 11-23 |
| `planar.depth` | D32F | 1280 x 736 | 3.6 | 3.6 | 11-11 |
| `probe.capture` | RGBA16F | 128 x 128, 6 layers, 8 mips | 1.0 | 1.0 | kept |
| `probe.depth` | D32F | 128 x 128 | 0.1 | 0.1 | 13-13 |
| `probe.prefiltered` | RGBA16F | 128 x 128, 6 layers, 6 mips | 1.0 | 1.0 | kept |
| `fog.scatter0` | RGBA16F | 160 x 90 x 64 | 7.2 | 7.2 | kept |
| `fog.scatter1` | RGBA16F | 160 x 90 x 64 | 7.2 | 7.2 | kept |
| `fog.injected` | RGBA16F | 160 x 90 x 64 | 7.2 | 7.2 | 17-18 |
| `fog.integrated` | RGBA16F | 160 x 90 x 64 | 7.2 | 7.2 | 19-24 |
| `ao.raw` | RG16F | 1280 x 720 | 3.5 | 3.5 | 20-20 |
| `ao` | RG16F | 1280 x 720 | 3.5 | 3.5 | 20-23 |
| `ssr` | RGBA16F | 1280 x 720 | 7.0 | 7.0 | 22-23 |
| `scene.lit` | RGBA16F | 2560 x 1440 | 28.1 | 28.1 | 23-25 |
| `taa.history0` | RGBA16F | 2560 x 1440 | 28.1 | 63.3 | kept |
| `taa.history1` | RGBA16F | 2560 x 1440 | 28.1 | 63.3 | kept |
| `scene.pyramid` | RGBA16F | 1280 x 720, 5 mips | 9.4 | 21.1 | kept |
| `post.hud` | RGBA16F | 2560 x 1440 | 28.1 | 63.3 | 28-32 |
| `bloom.down` | R11G11B10F | 1280 x 720, 8 mips | 4.7 | 10.6 | 29-30 |
| `bloom.up` | R11G11B10F | 1280 x 720, 8 mips | 4.7 | 10.6 | 30-32 |
| `output` | RGBA8 | 2560 x 1440 | 14.1 | 31.6 | kept |
| `blue noise` | R8 | 64 x 64 | 0.0 | 0.0 | kept |
| `materials.albedo_height` | RGBA8 | 1024 x 1024, 8 layers, 11 mips | 42.7 | 42.7 | kept |
| `materials.normal_rough_cavity` | RGBA8 | 1024 x 1024, 8 layers, 11 mips | 42.7 | 42.7 | kept |
| `streak.down*` | R11G11B10F | 640 x 360 | 1.8 | 4.0 | 31-31 |
| `streak.up*` | R11G11B10F | 640 x 360 | 1.8 | 4.0 | 31-32 |
<!-- end -->

Reasons for the less obvious formats:

- `gbuffer.normal` is RGB10A2: two 10-bit octahedral components plus roughness. The normal is off by 0.08 degrees on
  average and 0.24 at worst, which is invisible under the micro-normals it stores.
- `gbuffer.material` stores the square root of F0 / 0.16. Water at 0.0204 and coated paint at 0.05 stay apart in 8 bits.
- `gbuffer.emissive` and the bloom chain are R11G11B10F. Their values are pre-exposed, so 6-bit mantissas do not band.
- `scene.lit` keeps RGBA16F because its alpha channel carries the TAA reactivity of holograms and rain.
- `planar.color` stores the distance to the reflected surface in alpha. The blur needs it to keep contact reflections
  sharp while distant ones spread.
- `output` becomes RGB10A2 with a PQ curve in HDR10 mode.

## GPU time

<!-- begin:targets -->
| Target | Tier | Internal | Output | GPU class the budget assumes |
| --- | --- | --- | --- | --- |
| **1440p60** | `high` | 2560 x 1440 | 2560 x 1440 | 10-12 TFLOP, 8 GB or more, 448 GB/s (current consoles, mid-range desktop) |
| **2160p60** | `high` | 2560 x 1440 | 3840 x 2160 | 10-12 TFLOP, 8 GB or more, 448 GB/s (current consoles, mid-range desktop) |
| **2160p60-ultra** | `ultra` | 2560 x 1440 | 3840 x 2160 | 20-24 TFLOP, 16 GB, 700 GB/s |
| **1080p60-medium** | `medium` | 1920 x 1080 | 1920 x 1080 | 5-6 TFLOP, 8 GB, 220 GB/s |
| **1080p-low** | `low` | 1280 x 720 | 1920 x 1080 | 2-3 TFLOP, shared memory, 100 GB/s |
<!-- end -->

<!-- begin:times -->
| Pass | 1440p60 | 2160p60 | 2160p60-ultra | 1080p60-medium | 1080p-low | MB moved | ms at 448 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `upload` | 0.05 | 0.05 | 0.03 | 0.10 | 0.23 | 0 | 0.00 |
| `cull.early` | 0.25 | 0.25 | 0.12 | 0.50 | 1.14 | 11 | 0.02 |
| `prepass.early` | 0.45 | 0.45 | 0.23 | 0.74 | 1.43 | 14 | 0.03 |
| `hiz.early` | 0.12 | 0.12 | 0.06 | 0.14 | 0.14 | 25 | 0.06 |
| `cull.late` | 0.05 | 0.05 | 0.03 | 0.10 | 0.23 | 11 | 0.02 |
| `prepass.late` | 0.05 | 0.05 | 0.03 | 0.08 | 0.16 | 14 | 0.03 |
| `hiz.final` | 0.12 | 0.12 | 0.06 | 0.14 | 0.14 | 25 | 0.06 |
| `gbuffer` | 2.10 | 2.10 | 1.05 | 2.36 | 2.39 | 84 | 0.20 |
| `shadow.cascades` | 1.10 | 1.10 | 0.89 | 1.72 | 3.12 | 48 | 0.11 |
| `shadow.spots` | 0.35 | 0.35 | 0.17 | 0.39 | 0.85 | 16 | 0.04 |
| `planar` | 1.30 | 1.30 | 1.87 | 0.94 | - | 77 | 0.18 |
| `planar.blur` | 0.25 | 0.25 | 0.36 | 0.18 | - | 10 | 0.02 |
| `probe.capture` | 0.35 | 0.35 | 0.17 | 0.70 | 1.59 | 65 | 0.15 |
| `probe.filter` | 0.05 | 0.05 | 0.03 | 0.10 | 0.23 | 1 | 0.00 |
| `probe.prefilter` | 0.10 | 0.10 | 0.05 | 0.20 | 0.45 | 2 | 0.00 |
| `lights.cluster` | 0.10 | 0.10 | 0.05 | 0.20 | 0.45 | 0 | 0.00 |
| `fog.inject` | 1.00 | 1.00 | 1.69 | 0.96 | 1.02 | 71 | 0.17 |
| `fog.temporal` | 0.22 | 0.22 | 0.37 | 0.21 | 0.23 | 22 | 0.05 |
| `fog.integrate` | 0.12 | 0.12 | 0.20 | 0.12 | 0.12 | 14 | 0.03 |
| `ao` | 0.40 | 0.40 | 0.20 | 0.45 | - | 35 | 0.08 |
| `hiz.near` | 0.06 | 0.06 | 0.03 | 0.07 | 0.07 | 17 | 0.04 |
| `ssr` | 1.00 | 1.00 | 0.75 | 0.84 | 0.57 | 121 | 0.28 |
| `lighting` | 1.70 | 1.70 | 0.85 | 1.91 | 1.93 | 191 | 0.45 |
| `transparent` | 0.45 | 0.45 | 0.23 | 0.51 | 0.51 | 119 | 0.28 |
| `taa` | 0.70 | 1.57 | 0.79 | 0.79 | 1.79 | 112 | 0.26 |
| `scene.pyramid` | 0.12 | 0.27 | 0.14 | 0.14 | 0.31 | 37 | 0.09 |
| `exposure` | 0.08 | 0.18 | 0.09 | 0.09 | 0.20 | 9 | 0.02 |
| `hud` | 0.15 | 0.34 | 0.17 | 0.17 | 0.38 | 56 | 0.13 |
| `bloom.down` | 0.15 | 0.34 | 0.17 | 0.17 | 0.38 | 33 | 0.08 |
| `bloom.up` | 0.12 | 0.27 | 0.14 | 0.14 | 0.31 | 9 | 0.02 |
| `bloom.streak` | 0.08 | 0.18 | 0.09 | 0.09 | 0.20 | 32 | 0.07 |
| `tonemap` | 0.20 | 0.45 | 0.23 | 0.23 | 0.51 | 48 | 0.11 |
| **Sum** | **13.3** | **15.3** | **11.3** | **15.5** | **21.1** | **1,329** | **3.11** |
| Left of 16.67 ms | 3.3 | 1.3 | 5.4 | 1.2 | -4.4 |  |  |
<!-- end -->

How to read this table:

- The first column is the estimate for the reference GPU. The others are derived: each pass is scaled by its own work
  unit (internal pixels, output pixels, froxels, shadow texels, mirror texels or traced cells) and by the relative
  speed of the GPU. The rules are in `config/budgets.json` and `pass_budget` in `tools/report.py`.
- The last two columns are a plausibility check. They assume that a pass touches every image it declares exactly once.
  A pass cannot be faster than that traffic allows, and every estimate is above it with room for shading.
- The row "Left of 16.67 ms" is the reserve for content growth, UI and driver overhead. The check fails when a frame
  uses more than 90% of its interval.
- The mirror is the one pass with a governor. It lowers its own resolution above 1.6 ms and hands over to
  screen-space reflections if that is not enough ([document 4](04_reflection_bloom_volumetrics.md)).

The CPU side is small because it only handles cells, never props: it scores streaming cells, picks lights and records
one command buffer. The numbers are in [document 2](02_procedural_instancing.md#cpu-cost).

## Memory

<!-- begin:memory -->
| Target | Images | Buffers | GPU total | Limit | Transient images | ... if aliased | Host visible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1440p60 | 464 | 113 | 577 | 600 | 271 | 213 | 183 |
| 2160p60 | 614 | 16 | 631 | 750 | 323 | 213 | 44 |
| 2160p60-ultra | 751 | 16 | 767 | 900 | 425 | 298 | 44 |
| 1080p60-medium | 286 | 16 | 302 | 400 | 142 | 111 | 20 |
| 1080p-low | 219 | 16 | 235 | 320 | 79 | 53 | 20 |
<!-- end -->

All values are MB and include everything the renderer allocates, with material layers at 1024 x 1024. "If aliased"
shows how small the transient images could get if images with separate lifetimes shared memory. The frame graph
computes this but the slice does not alias yet.

The slice has procedural materials, so there is no texture streaming pool. On an 8 GB card, reserve about 3 GB for
streamed textures and 1 GB for unique geometry on top of this table.

## Quality tiers

Tiers live in `config/aether.ini`. Only settings that differ from the defaults are listed.

<!-- begin:tiers -->
| CVar | ultra | high | medium | low |
| --- | ---: | ---: | ---: | ---: |
| `r.Instancing.MinPixels` | 2 | 2 | 2 | 4 |
| `r.Instancing.LodBias` | 0 | 0 | 0.5 | 1 |
| `r.Material.PomMaxSteps` | 28 | 20 | 10 | 0 |
| `r.Planar.Enable` | 1 | 1 | 1 | 0 |
| `r.Planar.MaxActive` | 2 | 1 | 1 | 1 |
| `r.Planar.ResolutionScale` | 0.6 | 0.5 | 0.4 | 0.5 |
| `r.Planar.BudgetMs` | 2 | 1.6 | 1.2 | 1.6 |
| `r.Planar.LodBias` | 1 | 1 | 2 | 1 |
| `r.Planar.DrawDistance` | 220 | 220 | 140 | 220 |
| `r.SSR.Steps` | 96 | 64 | 48 | 32 |
| `r.SSR.MaxRoughness` | 0.45 | 0.45 | 0.45 | 0.3 |
| `r.Bloom.Mips` | 7 | 7 | 6 | 5 |
| `r.Bloom.StreakMips` | 6 | 6 | 6 | 4 |
| `r.Fog.GridX` | 240 | 160 | 128 | 96 |
| `r.Fog.GridY` | 135 | 90 | 72 | 54 |
| `r.Fog.GridZ` | 96 | 64 | 48 | 40 |
| `r.Shadow.CascadeResolution` | 3072 | 2048 | 1536 | 1024 |
| `r.Shadow.Distance` | 220 | 220 | 220 | 120 |
| `r.Shadow.SpotResolution` | 1024 | 1024 | 512 | 512 |
| `r.Shadow.MaxSpots` | 4 | 4 | 2 | 1 |
| `r.AO.Enable` | 1 | 1 | 1 | 0 |
<!-- end -->

There is no dynamic resolution. The internal scale is fixed when the renderer starts (`--scale`), and a console
version would need it to vary per frame.

## Fallback matrix

| Situation | What happens | Checked by |
|---|---|---|
| Mirror plane too far, too small, off screen, below the camera or outranked | That surface uses screen-space reflections, then the probe. Weights change over 0.25 s | `core`: planar gating, plane choice |
| Mirror over budget | Resolution falls towards 0.35; after 8 frames above twice the budget the pass pauses for 120 frames | `core`: governor |
| Mirror image runs out (screen edge, plane border, roughness, distance) | Per-pixel fade into the tracer inside a rendered guard band | `gpu_reflection`: seam |
| Traced ray leaves the screen, passes behind an object or hits a surface from behind | Confidence falls and the probe fills the rest | `gpu_reflection`: fallback comparison |
| Surface rougher than the tracer limit | Probe only | `gpu_reflection` |
| Camera cut, teleport or resize | All histories are dropped. The first frame skips Hi-Z in the early phase, the probe captures six faces per frame for two frames, and new cells appear at once | `gpu_culling`: camera cut |
| Streamed cell arrives in view | Its instances fade in with dither over 0.6 s of real time | `gpu_culling`: camera cut |
| Instance pool or a visible list is full | The commit is retried later, or the surplus is dropped and counted; never undefined behaviour | `gpu_scan`, `tools/report.py check` |
| More than 256 lights | The highest scored are kept and the last ones fade out before the cut | - |
| More than 4 shadowed spots | The highest scored keep their maps, the others light without shadows | - |
| No pipeline statistics queries | Overdraw counters are missing, the image is the same | - |
| Software Vulkan device | The governor is off and budget checks skip pass times | - |
| No HDR display | sRGB output with the same scene values | `gpu_scan`: HDR10 range |
| A required feature is missing | Start-up fails and names the feature | - |

## Known gaps

- **Single queue, no aliasing.** Both are reported by the frame graph and neither is implemented.
- **One ambient probe lights everything in view.** It is right for the hero location and wrong for a room seen from
  outside. Production needs a probe volume.
- **One internal resolution per run**, as noted above.
- **Pass times are unproven.** The first task on real hardware is one `tools/report.py run` per target.
