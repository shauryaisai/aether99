# 3. Materials and wetness

| Rain on, wetness layer active | Same frame, `r.Wet.Enable=0` |
|---|---|
| ![Wet boulevard](images/wet_on.jpg) | ![Dry boulevard](images/wet_off.jpg) |
| **Base colour:** worn paint, oxide tints, soot | **Roughness:** puddles near black, film mid grey, dry walls light |
| ![Base colour](images/view_base.jpg) | ![Roughness](images/view_rough.jpg) |

A material is 96 bytes of parameters plus one layer of a shared texture array. All detail is evaluated in one shader
(`shaders/materials.hlsli`), so any material works with any instance and the whole G-buffer pass is one pipeline.

## Parameter contract

`GpuMaterial` in `shaders/shared/gpu_types.h`. The library is `src/render/materials.cpp`, with 68 entries.

| Parameter | Range | Meaning |
|---|---|---|
| `baseColor` | 0.02 to 0.90 dielectric, 0.40 and up for pure metal | Linear mean albedo, or F0 for metals |
| `roughness` | 0.03 to 1 | Perceptual roughness, multiplied by the texture (mean 1) |
| `metallic` | 0 to 1 | Values in between only for oxide, dirt or flake mixes |
| `f0` | 0.02 to 0.08 | Dielectric reflectance at normal incidence |
| `coat`, `coatRoughness` | 0 to 1, 0.03 to 0.1 | Clear coat over the base. The G-buffer keeps the weight only: on screen every coat has roughness 0.08 |
| `textureLayer`, `uvScale`, `normalStrength` | layer 0 to 7, repeats per metre, 0 to 1.5 | Which baked layer, how large, how deep |
| `heightScale` | 0 to 0.03 m | Parallax depth, ground only |
| `porosity` | 0 sealed to 1 absorbent | How far the material darkens when damp |
| `soot`, `oxide`, `grime` | 0 to 1 | Strength of the three weathering overlays |
| `drip` | 0 to 1 | Rain sheeting on vertical faces |
| `emissiveColor`, `emissiveNits` | cd/m² | Luminance before instance scale and flicker |
| `flake` | 0 to 1 | Metallic flake in paint; for emitters, how much the instance tint colours the light |
| `shaderClass`, `variant` | enum | Generic, façade, ground, sign, neon, paint, emissive, glass |

The shared texture arrays have eight layers: asphalt, concrete, metal, carbon weave, paving, fabric, deck plate and a
weathering mask.

| Array | Channels | Rule for authored content |
|---|---|---|
| `materials.albedo_height` | sRGB albedo, height | Mean luminance is normalised to 0.5, so `baseColor` stays the calibrated mean |
| `materials.normal_rough_cavity` | Slope xy, roughness / 2, cavity | Slope variance lost in each mip is added to roughness, so distant metal does not sparkle |

`validateMaterials` enforces the ranges at build time of the table: no dielectric darker than fresh asphalt binder or
brighter than snow, no pure metal darker than an engineering alloy, no porous metal, no emitter without a luminance,
no parallax deep enough to swim. `gpu_shader` runs it and also feeds it a deliberately wrong asphalt, which must fail.

## Layer order

1. **Parallax occlusion** on ground within 18 m: up to 20 steps at grazing angles, fewer from above, one secant step.
2. **Micro detail** from the array: direct UVs on ground, triplanar in object space elsewhere, so scaled instances do
   not stretch.
3. **Large-scale variation:** resurfacing patches, polished wheel tracks, worn lane paint, slab tone.
4. **Weathering** projected in world space, so neighbouring instances age as one surface: soot under ledges, grime
   towards the ground, oxide in patches.
5. **Oil film** in the lane centres of roads.
6. **Wetness:** damp, film, puddle, ripples, drips, beads on paint.

Displacement is parallax only. Virtualised geometry would be the UE 5 route ([document 5](05_vertical_slice_plan.md));
nothing in this renderer replaces it.

### Hero materials

| Material | Base | Layers |
|---|---|---|
| `pylon_titanium_oxidised` | F0 (0.54, 0.50, 0.45), roughness 0.42 | Oxide film: a thickness map drives interference colours from straw through violet to blue and tints F0. Soot, drips |
| `carbon_ceramic_paint` | Tinted base, metallic 0.55 with flake | Clear coat, road grime at the sills, water beads while it rains. Never absorbs water |
| `asphalt_oil_slicked` | Albedo 0.072, roughness 0.86, 14 mm relief | Polished tracks that flood first, iridescent oil film, worn paint, puddles with ripples |
| `tower_concrete_sooted` | Albedo 0.28, roughness 0.86, porosity 0.88 | Bays and windows with interior mapping, soot 0.85, rain sheeting |
| `laminated_glass` | F0 0.045, roughness 0.045 | Dark tint, reflections only. No texture, never wet |

## Wetness

Water changes three things, in this order as it accumulates:

| Regime | What happens physically | In the shader |
|---|---|---|
| Damp | Water fills the pores. Light is trapped by total internal reflection and meets the pigment again | Base colour follows `a (1 - p) / (1 - p a)` with p = 0.472. Dark asphalt keeps 53% of its albedo, white paint 98% |
| Film | A thin layer hides the micro relief | Roughness falls to a third or half, never below 0.10 |
| Puddle | The visible interface is water, not stone | F0 falls to 0.020, roughness to 0.045, the normal turns vertical plus ripples, metallic goes to 0 |

```hlsl shaders/wetness.hlsli
void ApplyWetness(inout Surface s, WetInput w) {
    float damp = saturate(w.film) * w.porosity * (1.0 - s.metallic);
    float covered = saturate(w.puddle);
    // Base colour: pores fill first, a puddle guarantees full wetting.
    s.baseColor = lerp(s.baseColor, WetAlbedo(s.baseColor), max(damp, covered * (1.0 - s.metallic)));
    // Film: fills the micro-relief. Smooth, sealed materials change little.
    // While it rains the film is continuous and hides more of the relief than after the rain stops.
    float film = saturate(w.film) * (1.0 - covered);
    s.roughness = lerp(s.roughness, max(s.roughness * lerp(0.46, 0.33, saturate(gFrame.rainRate / 12.0)), 0.10), film * 0.88);
    // Puddle: the visible interface is now water. F0 goes DOWN to 0.02 while roughness goes to a mirror;
    // raising F0 instead is the classic mistake that makes wet roads look like chrome.
    s.f0 = lerp(s.f0, kWaterF0, max(covered, film * 0.6));
    s.metallic *= 1.0 - covered;
    float water = sqrt(sqrt(Sq(Sq(kWaterRoughness)) + saturate(w.rippleVariance)));
    s.roughness = lerp(s.roughness, water, smoothstep(0.15, 0.85, covered));
    s.N = normalize(lerp(s.N, w.ripple, smoothstep(0.0, 0.7, covered)));
    s.coat *= 1.0 - covered;
    s.ao = lerp(s.ao, 1.0, covered * 0.7);
}
```

### Where water collects

A puddle appears where the flood level is above the local height. The height is the sum of a drainage map (large,
soft), the lane model (wheel tracks and gutters lie lower), and the texture's own height, so shorelines follow the
aggregate. Beyond the distance at which a shoreline is thinner than a pixel, the mask switches to the drainage map
alone. The plaza is laid almost flat and floods edge to edge. The per-instance wetness mask keeps the ground under
awnings and bridges dry.

### Ripples that keep the macro picture readable

- Two layers of expanding rings, about 5 cm wavelength, spawned by hashed drops in proportion to the rain rate.
- A slow wind chop of low amplitude keeps flooded areas alive between drops.
- **Fold into roughness:** once a ring is narrower than about three pixels its normals fade out, and the same slope
  variance is added to the water's roughness. A distant puddle in heavy rain is a slightly blurred mirror, not noise.
- `r.Wet.RippleStrength` 0.55 is the art-directed limit. At 1.0 the reflected signs break up into fragments.

### Weather drives the numbers

The simulation in `src/sim/weather.cpp` owns three values: rain rate in mm/h, absorbed water and flood level.

| Weather | Rain | Wetness | Flood level | Ground haze |
|---|---:|---:|---:|---:|
| Clear | 0 mm/h | 0 | 0 | 0.0016 /m |
| Drizzle | 2.5 | 0.97 | 0.26 | 0.0067 |
| Acid storm | 28 | 1.00 | 0.80 | 0.0115 |
| Clearing, rain has just stopped | 0.3 | 0.90 | 0.62 | 0.0070 |

The first three rows are steady states; clearing starts soaked and dries from there. Surfaces wet with a time constant of 9 s and dry with 160 s. Puddles fill with 45 s and
drain with 300 s. A shower therefore leaves mirror-like streets for minutes after the last drop. The same values feed
tyre grip in the handling model and the grip gauge of the HUD, so the picture and the physics agree.

## Shading model

- GGX with height-correlated Smith visibility, metallic/roughness parameterisation, Lambert diffuse, clear coat with
  IOR 1.5.
- **Multiple scattering** compensates the energy that single-scattering GGX loses on rough metal. A white furnace
  returns 0.969 to 1.033 of the incoming light; without compensation it falls to 0.69.
- **Environment BRDF** is an analytic fit made for this lobe. The widely copied mobile fit belongs to another
  visibility term and was wrong by up to 57% here. The furnace check found it.
- **Area lights** use a representative point with energy normalisation, and signs use the exact polygon form factor.
  In the mirror limit a highlight converges to the lamp's own radiance.
- **No double counting:** a lamp whose geometry is visible in the mirror image or in screen-space reflections loses
  its analytic highlight by the same share ([document 4](04_reflection_bloom_volumetrics.md)).
- Specular below 2% reflectance is switched off, so stone under water does not keep a second highlight.

## Checks

`gpu_shader` runs the shipped shader functions on the GPU and compares them with references.

| Property | Result | Limit |
|---|---:|---:|
| Wet albedo against Lekner and Dorf, largest error | below 0.001 | 0.001 |
| Dark asphalt, wet to dry ratio | 0.533 | below 0.55 |
| White paint, wet to dry ratio | 0.982 | above 0.95 |
| White furnace, lowest and highest | 0.969, 1.033 | 0.93 to 1.07 |
| Environment BRDF fit, largest error | 0.026 | 0.035 |
| Mirror highlight as a share of the lamp's radiance | 0.909 to 0.980 | 0.88 to 1.05 |
| Rectangle light against brute force, largest error | 0.00003 | 0.03 |

## Authoring rules

- Calibrate albedo first, with the wetness layer off. A material that needs `baseColor` below 0.02 to look right is
  hiding a lighting problem.
- Do not paint wetness, puddles or soot into textures. They are layers driven by weather and position.
- Keep the roughness range of large smooth panels away from 0.32 to 0.45. Screen-space reflections fade out across
  that window, and a texture that straddles it shows up as blotches in the reflection. The lobby walls did exactly
  that until their roughness went from 0.40 to 0.56.
- Metals need something to reflect. Judge them on the street, not in an empty scene.

## Settings

<!-- begin:cvars r.Material r.Wet r.Neon -->
| CVar | Default | Range | Meaning |
| --- | ---: | --- | --- |
| `r.Neon.MinPixelWidth` | 1.25 | 0 .. 4 | Tubes never rasterise thinner than this; radiance is scaled down to conserve flux |
| `r.Material.PomMaxSteps` | 20 | 0 .. 64 | Parallax occlusion steps at grazing angles (0 disables) |
| `r.Material.PomDistance` | 18 | 1 .. 100 | Parallax occlusion fades out by this distance (m) |
| `r.Wet.Enable` | 1 | 0 .. 1 | Wetness and puddle layer |
| `r.Wet.RippleStrength` | 0.55 | 0 .. 2 | Rain ripple normal amplitude |
| `r.Wet.RippleFadePixels` | 3 | 0.5 .. 16 | Ripple normals fold into roughness once their wavelength is shorter than this many pixels |
<!-- end -->

## Open ends

- **Textures are generated at load** (`src/render/material_bake.cpp`). They define the channel layout and stand in for
  scans.
- **One coat roughness on screen.** Storing it needs four more G-buffer bits.
- **Skin and cloth** use the standard lobe. Characters in close-up need their own.
