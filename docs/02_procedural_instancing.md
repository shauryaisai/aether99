# 2. Procedural instancing

Every prop, building, vehicle and pedestrian in the slice is a 32-byte instance record. The CPU streams cells of
records in and out. The GPU decides what is drawn, at which detail, in which of the frame's views.

One frame of the boulevard shot at 1440p looks like this:

<!-- begin:views boulevard -->
| View | Tested | Outside frustum | Too small | Occluded | Visible | Draws | Triangles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `main.early` | 11,275 | 2,696 | 2,469 | 4,432 | 1,678 | 100 | 155,796 |
| `main.late` | 4,432 | 0 | 0 | 4,416 | 16 | 11 | 1,848 |
| `planar0` | 4,838 | 1,833 | 1,002 | 0 | 2,003 | 43 | 84,706 |
| `csm0` | 2,029 | 1,869 | 0 | 0 | 160 | 22 | 28,678 |
| `csm1` | 2,780 | 1,823 | 0 | 0 | 957 | 25 | 64,932 |
| `csm2` | 10,466 | 3,478 | 1,997 | 0 | 4,991 | 27 | 168,212 |
| `spot0` | 1,478 | 985 | 359 | 0 | 134 | 28 | 18,632 |
| `spot1` | 1,398 | 1,166 | 161 | 0 | 71 | 23 | 9,600 |
| `spot2` | 1,163 | 836 | 258 | 0 | 69 | 20 | 9,728 |
| `spot3` | 1,048 | 744 | 224 | 0 | 80 | 22 | 12,176 |
| `probe3` | 8,275 | 1,913 | 1,587 | 0 | 4,775 | 31 | 144,208 |
<!-- end -->

Each row costs the CPU one cull dispatch and at most three draw calls (solid, dithered, transparent), whatever the
prop count.

## Deterministic chunks

The world is a grid of 64 m cells. Each cell is split into seven layers that stream independently:

| Layer | Content |
|---|---|
| Shell | Tower volumes, visible to the horizon |
| Structure | Streets, sidewalks, podiums, transit pylons, rail beams, skybridges, dock decks, lobby interiors |
| PropsTrench | Pipes, vents, lights and clutter of the sub-level |
| PropsStreet | Guardrails, barriers, kiosks, lamps, debris, crowd |
| PropsMid | Façade signs, neon, awnings, ledges, HVAC units |
| PropsAerial | Roof plant, masts, drones, holograms, orbital tether |
| Traffic | Vehicle lanes in 256 m runs: street, hover and mag-lev |

A cell is a pure function of the world seed, its coordinates and its layer. The seed for each purpose comes from a
hash, so no cell depends on another cell or on load order:

```cpp src/world/chunk_gen.cpp
uint64_t cellSeed(const WorldDesc& w, int x, int y, uint64_t stream) {
    uint64_t h = hashCombine(w.seed, static_cast<uint64_t>(static_cast<uint32_t>(x)));
    h = hashCombine(h, static_cast<uint64_t>(static_cast<uint32_t>(y)));
    return hashCombine(h, stream);
}
```

`stream` separates towers, façades, street props, crowd, traffic and so on, so editing one category never reshuffles
another. The rules that make the result identical on every machine:

- Random numbers come from PCG32 with integer state. No `std::` distribution is used.
- Sine, cosine and logarithm are evaluated with plain additions and multiplications, and the library is compiled
  without fused multiply-add.
- At most one random draw per function-call argument list. C++ leaves the evaluation order of arguments open, and g++
  and clang did produce two different cities until this rule was applied.

`test_core` hashes a block of the world and compares it with a stored value; g++ and clang builds both match it.

Runtime changes never touch the generator. A bullet hit writes one byte into the damage journal (`src/world/damage.h`)
and patches the resident record. The journal is applied again when the cell returns, and it is what a save game stores.

## Data structures

The structs are shared by C++ and HLSL in `shaders/shared/gpu_types.h`, with their sizes asserted at compile time.

```cpp shaders/shared/gpu_types.h
struct GpuInstance {
    float3 position;     // relative to the cell origin, metres
    uint rotation;       // smallest-three quaternion, 10:10:10:2
    uint scaleXY;        // 2 x float16
    uint scaleZArch;     // float16 | archetype << 16
    uint tintEmissive;   // RGB tint (gamma 2) | emissive code: 0 = off, else exp2((code - 128) / 16)
    uint state;          // wetness mask 8 | damage 8 | flicker phase 8 | AE_INST_* flags 8
};
```

| Per-instance variation | Encoding | Used by |
|---|---|---|
| Tint | RGB 8:8:8, gamma 2 | Base colour, paint and hologram hue |
| Wetness mask | 8 bits | 0 under awnings and bridges, 1 in the open; scales the wetness layer |
| Damage state | 8 bits | Below 85 intact, from 85 damaged, from 200 destroyed: the shader swaps the archetype |
| Emissive level | 8-bit log code | about 1/245 to 245 times the material's luminance in 1/16-stop steps |
| Flicker phase and class | 8 + 3 bits | Steady, mains buzz, broken tube, strobe, breathing. The same code runs on the CPU for the attached light |
| Motion | flags | Traffic lane, walking crowd, hover bob |

| Buffer | Entry | Capacity | Size |
|---|---:|---:|---:|
| Instances | 32 B | 262,144 + 64 dynamic objects | 8.0 MB |
| Cell table (origin, fade, lane motion) | 48 B | 8,192 + 64 | 0.4 MB per frame in flight |
| Cull batches (up to 64 instances of one cell for one view) | 16 B | 65,536 | 1.0 MB per frame in flight |
| Visible lists, all 17 views | 8 B | 335,872 | 2.6 MB |
| Indirect arguments | 20 B | 17 views x 3 groups x 256 | 0.25 MB |
| Counters | 4,352 B | 17 views | 72 KB |

Instance memory comes from a best-fit range allocator with 64-instance granularity. A released range is reused only
after the frames in flight have finished with it.

## Prop families

Counts are for the boulevard shot. Triangles are per level of detail, nearest first. Geometry is built in code
(`src/render/meshes.cpp`) and stands in for authored meshes; the vertex layout and the chain of LODs are the contract
an importer has to meet.

| Family | Instances | Triangles per LOD | Drawn to |
|---|---:|---|---:|
| Towers, podiums | 10,941 | 10 | 4,000 m, podiums 1,500 m |
| Ledges, retaining walls, panels | 4,902 | 12 | 400 to 600 m |
| Transit pylons, rail beams, skybridges | 490 | 316 / 164 / 128, 284 / 60, 424 / 216 / 168 | 900 to 1,200 m |
| Signs, holograms, neon tubes | 5,319 | 60 / 12, 4, 32 / 10 / 6 | 600 to 1,200 m |
| HVAC units, pipes, vents, awnings | 8,194 | 240 / 68 / 24 (HVAC) | 160 to 220 m |
| Guardrails, barriers, kiosks, street lamps | 958 | 276 / 84 / 48 (guardrail) | 180 to 320 m |
| Street debris | 2,920 | 36 / 20, 16, 8 | 60 to 80 m |
| Crowd silhouettes | 3,910 | 490 / 286 / 92 / 54 | 170 m |
| Traffic: ground, hover, freight, mag-lev | 1,565 | 812 / 352 / 220 (car) | 420 to 900 m |
| Ground surfaces | 471 | 2 to 10 | 400 to 1,200 m |

## Culling

Three compute shaders in `shaders/cull.hlsl` run for every view. There is no readback.

```text
for each view v:                                        // main, mirror, 3 cascades, 4 spots, probe face
  CPU: append batches of cells inside v's frustum and range     (at most 64 instances each)

  CullCS, one group per batch, one thread per instance:
    skip if the archetype's category is not wanted in v
    x = transform(instance, cell)                       // animation evaluated here, same code as the vertex shader
    reject if the oriented box is outside v's frustum
    reject if projected diameter < v.minPixels
    fade = distance fade over the last tenth of the range * cell fade-in; reject at 0
    if v uses Hi-Z:
      box = this frame's box (late phase) or last frame's box (early phase)
      uv rectangle = projection of all 8 corners, one pixel of slack
      mip = level where the rectangle covers at most 2 x 2 texels
      if nearest box depth is behind the farthest depth of those texels:
        early phase: append to the occluded list
        reject
    lod = first level whose handover size is below the projected size
    inside the crossfade band: append (lod, t) and (lod + 1, t, inverted dither)
    otherwise append (lod, 1)
    count per bucket = archetype | lod | faded

  PrefixCS: bucket counts -> offsets into v's visible list, compacted DrawIndexedIndirect arguments
  CompactCS: scatter the candidates to their offsets

main view only:
  draw early survivors -> build Hi-Z -> run CullCS again on the occluded list -> draw late survivors
```

The occlusion test, verbatim:

```hlsl shaders/cull.hlsl
    // One render pixel of slack covers TAA jitter between the two frames.
    lo = saturate(lo - gFrame.invRenderSize);
    hi = saturate(hi + gFrame.invRenderSize);
    float2 size = (hi - lo) * v.hzbSize;
    uint mip = min(uint(ceil(log2(max(max(size.x, size.y), 1.0)))), v.hzbMips - 1u);
    uint2 dim = max(uint2(v.hzbSize) >> mip, 1u);
    uint2 a = min(uint2(lo * float2(dim)), dim - 1u), c = min(uint2(hi * float2(dim)), dim - 1u);
    Texture2D<float4> hzb = TEX2D(v.hzbSrv);
    float far4 = min(min(hzb.Load(int3(a, mip)).x, hzb.Load(int3(c.x, a.y, mip)).x), min(hzb.Load(int3(a.x, c.y, mip)).x, hzb.Load(int3(c, mip)).x));
    return nearest < far4;
```

Why it never removes a visible pixel: the early phase compares last frame's box with last frame's depth, so moving
props and a moving camera are both accounted for. Whatever it rejects is tested again against this frame's depth.
`gpu_culling` renders fast camera motion with and without occlusion culling and requires identical images.

| View | Limits |
|---|---|
| Main | 2 px minimum size, archetype range, crossfade band 18% of a LOD step |
| Planar mirror | 5 px, 220 m, LOD bias +1, no debris, no crossfade, frustum cropped to the visible part of the plane, sixth frustum plane = the mirror |
| Shadow cascades | 3 texels, LOD bias +1, no debris or ground, casters up to 520 m towards the light |
| Spot shadows | 3 texels, LOD bias +0.5, no debris or ground, light range |
| Probe face | 1.2 px of 128, 700 m, LOD bias +1, static objects only, no debris or crowd |

## LOD crossfade

LODs hand over at projected diameters of 260, 85 and 26 px (0.55 times that for the crowd). Just above each handover
both levels are drawn with complementary blue-noise dither, so every pixel belongs to exactly one of them and TAA
blends the pattern. The same mechanism fades instances out at their maximum distance and fades new cells in.

Only instances inside a band pay for `discard`: they sit in their own buckets and use their own depth pipeline, so the
solid majority keeps early depth testing. After the prepass the EQUAL depth test alone resolves the dither, and the
G-buffer pass needs no `discard` at all.

## Overdraw

The depth prepass runs first and the G-buffer pass tests for EQUAL depth, so the material shader runs once per pixel
however many instances overlap. That costs a second pass over the vertices and saves the most expensive pixel work:

<!-- begin:shots -->
| Shot | Resident | Tested | Outside frustum | Too small | Occluded early | Drawn | Draws | Triangles | Draws, all views | Triangles, all views | G-buffer PS per pixel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boulevard | 40,256 | 11,275 | 2,696 | 2,469 | 4,432 | 1,694 | 111 | 157,644 | 352 | 698,516 | 0.998 |
| plaza | 30,302 | 7,782 | 1,631 | 1,529 | 4,488 | 134 | 25 | 13,368 | 248 | 463,134 | 1.000 |
| lobby | 14,864 | 4,485 | 1,602 | 522 | 2,154 | 207 | 45 | 23,108 | 274 | 419,652 | 1.000 |
| dock | 29,052 | 2,869 | 1,420 | 51 | 1,203 | 195 | 19 | 5,196 | 134 | 169,051 | 0.762 |
| skyline | 76,141 | 24,482 | 4,734 | 8,560 | 8,914 | 2,281 | 77 | 94,030 | 183 | 571,918 | 0.995 |
| trench | 40,275 | 11,602 | 3,593 | 1,984 | 4,616 | 1,412 | 67 | 58,110 | 285 | 507,348 | 0.971 |
| pursuit | 45,919 | 15,299 | 3,904 | 4,023 | 5,595 | 1,790 | 117 | 152,194 | 342 | 717,890 | 0.999 |
<!-- end -->

Without the prepass the same boulevard frame shades 2.2 to 2.3 samples per pixel. `gpu_culling` fails above 1.10, the profile check above 1.05.

## Motion without simulation

Layered traffic and the crowd are stateless. A lane instance stores its start position; the CPU sends one offset per
lane, computed in double precision, and the shader wraps the position over 256 m. The lane pattern repeats per run, so
a vehicle that wraps is replaced by an identical one and nothing pops. Culling, drawing and motion vectors all evaluate
the same function, and so does the CPU when it attaches headlights.

The crowd uses a five-part walk cycle in the vertex shader. Figures are silhouettes meant for 10 m and beyond. A hero
pedestrian next to the camera needs a skinned mesh, which is outside this slice.

## Streaming

Each traversal state has its own rings. A cell of a layer is wanted when it lies within the radius of the predicted
path and the camera is inside the layer's height band.

| Layer | On foot | Driving | Hover | Interior | Camera height |
|---|---:|---:|---:|---:|---|
| Shell | 960 m | 1,152 m | 1,728 m | 640 m | -100 to 9,000 m |
| Structure | 384 | 448 | 576 | 256 | -100 to 9,000 |
| PropsTrench | 110 | 110 | 64 | - | -100 to 45 |
| PropsStreet | 192 | 208 | 144 | 96 | -30 to 150 |
| PropsMid | 224 | 224 | 288 | 128 | -30 to 400 |
| PropsAerial | 256 | 256 | 448 | 128 | 4 to 9,000 |
| Traffic | 300 | 384 | 512 | 256 | -30 to 260, hover 420 |
| Velocity look-ahead | 1.0 s | 2.5 s | 3.0 s | 0.5 s | |

Rules per frame, in `src/world/streaming.cpp`:

1. **Evict first.** A resident cell leaves when it is outside its radius plus one cell, or outside its height band plus
   12 m. Standing on a boundary therefore never thrashes.
2. **Score what is wanted.** `distance / radius x layer priority`, plus 0.35 for cells behind the camera. Structure
   scores lowest, so silhouettes and collision arrive before clutter.
3. **Request the best** until 24 jobs are in flight. Worker threads generate; in production they would read from disk.
4. **Commit finished cells** up to 2 MB of instances per frame. The first cell always goes through, so one oversized
   cell cannot block the queue.
5. **Fade in** over 0.6 s of real time, also while the world is paused.

Changing state, for example stepping into the lobby or lifting off, only changes the rings. The ground and buildings
around the player are wanted in every state. `test_core` flies a hover pursuit at 140 m/s over 1,120 m and finds no
hole among 23,040 cell checks.

## CPU cost

Thread CPU time on one 2.1 GHz Xeon cloud core. Recording includes the software Vulkan driver's share.

| Shot | Resident cells | Cull batches | Streaming update | Recording the frame |
|---|---:|---:|---:|---:|
| Lobby | 470 | 1,121 | 0.2 ms | 1.2 ms |
| Boulevard | 1,471 | 1,728 | 0.5 ms | 2.1 ms |
| Pursuit | 1,627 | 2,003 | 0.7 ms | 2.3 ms |
| Skyline | 3,253 | 2,488 | 1.2 ms | 3.2 ms |

Generating a cell takes 2 to 22 microseconds on average depending on the layer, on worker threads.

## Budgets

Limits are in `config/budgets.json`; `tools/report.py check` compares any profiling run with them. The columns on the
right are the worst shot of the stored runs. The three lower targets were profiled with the boulevard only.

<!-- begin:counters -->
| Counter | Meaning | Limit | 1440p60 | 2160p60 | 2160p60-ultra | 1080p60-medium | 1080p-low |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resident_instances` | instances streamed in around the camera | 131,072 | 76,141 | 40,256 | 40,256 | 40,256 | 40,256 |
| `cull_batches` | 64-instance batches dispatched per culling phase | 4,096 | 2,448 | 1,727 | 1,727 | 1,580 | 1,239 |
| `main_draws` | indirect draws in the main view, both phases | 200 | 117 | 111 | 111 | 97 | 84 |
| `all_draws` | indirect draws in every view of the frame | 600 | 352 | 352 | 356 | 281 | 210 |
| `main_triangles` | triangles submitted to the main view after culling | 400,000 | 157,644 | 157,644 | 157,644 | 128,852 | 93,970 |
| `all_triangles` | triangles submitted in every view of the frame | 1,500,000 | 717,890 | 698,516 | 738,798 | 574,128 | 392,368 |
| `gbuffer_ps_per_pixel` | G-buffer pixel-shader invocations per pixel (instancing overdraw) | 1.05 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 |
| `planar_ps_per_pixel` | reflection pixel-shader invocations per reflection pixel | 2 | 1.50 | 1.04 | 1.08 | 0.87 | 0 |
| `overflow` | instances dropped because a visible list was full | 0 | 0 | 0 | 0 | 0 | 0 |
| `lights` | lights uploaded after scoring | 256 | 256 | 256 | 256 | 256 | 256 |
| `spot_shadows` | shadow-casting spot lights | 4 | 4 | 4 | 4 | 2 | 1 |
| `instance_stream_mb` | resident instance data | 4 | 2.32 | 1.23 | 1.23 | 1.23 | 1.23 |
| `device_memory_mb` | GPU memory of every renderer resource, without streamed texture content | per target | 576.94 | 630.67 | 766.84 | 302.28 | 235.08 |
<!-- end -->

The indirect draw count is what a GPU has to process, not what the CPU submits. The CPU issues at most three
`vkCmdDrawIndexedIndirectCount` calls per view, about 30 per frame.

## Settings

<!-- begin:cvars r.Instancing r.Stream -->
| CVar | Default | Range | Meaning |
| --- | ---: | --- | --- |
| `r.Instancing.HiZ` | 1 | 0 .. 1 | Hi-Z occlusion culling |
| `r.Instancing.TwoPhase` | 1 | 0 .. 1 | Re-test phase-1 rejects against the current frame's Hi-Z |
| `r.Instancing.MinPixels` | 2 | 0 .. 32 | Cull instances whose bounding sphere is smaller than this many pixels |
| `r.Instancing.LodBias` | 0 | -2 .. 4 | Added to the selected LOD (fractional) |
| `r.Instancing.FadeBand` | 0.18 | 0 .. 0.5 | Width of the dithered LOD crossfade, as a fraction of a LOD step |
| `r.Instancing.DepthPrepass` | 1 | 0 .. 1 | Depth-only pass before the G-buffer so the uber pixel shader runs once per pixel |
| `r.Stream.UploadKBPerFrame` | 2048 | 64 .. 65536 | Instance upload budget per frame |
| `r.Stream.MaxInFlight` | 24 | 1 .. 256 | Concurrent cell generation/IO jobs |
| `r.Stream.HysteresisCells` | 1 | 0 .. 4 | Extra cells kept past the load radius before eviction |
<!-- end -->

## Open ends

- **Mesh shaders.** Instances here are small, so culling whole instances already removes most hidden triangles.
  Meshlets pay off once authored assets exceed about 5,000 triangles. The visible list would then feed a task shader
  instead of the vertex shader; the culling and streaming above it stay the same.
- **Impostors.** The crowd's last LOD is 54 triangles. An octahedral impostor would be cheaper beyond 100 m.
