#include "render/materials.h"

#include <algorithm>

#include "world/photometry.h"

namespace aether {

using gpu::GpuMaterial;

namespace {

struct B {  // builder
    GpuMaterial m{};
    B(uint32_t cls, Vec3 base, float rough, float metal = 0, float f0 = 0.04f) {
        m.shaderClass = cls; m.baseColor = base; m.roughness = rough; m.metallic = metal; m.f0 = f0;
        m.coatRoughness = 0.06f; m.uvScale = 1.0f; m.textureLayer = AE_TEX_CONCRETE; m.emissiveColor = {1, 1, 1};
    }
    B& tex(uint32_t layer, float repeatsPerMetre, float normal) { m.textureLayer = layer; m.uvScale = repeatsPerMetre; m.normalStrength = normal; return *this; }
    B& relief(float metres) { m.heightScale = metres; return *this; }
    B& wet(float porosity, float drip = 0) { m.porosity = porosity; m.drip = drip; return *this; }
    B& age(float soot, float oxide = 0, float grime = 0) { m.soot = soot; m.oxide = oxide; m.grime = grime; return *this; }
    B& coat(float w, float r) { m.coat = w; m.coatRoughness = r; return *this; }
    B& glow(Vec3 c, float nits, float tintWeight = 0) { m.emissiveColor = c; m.emissiveNits = nits; m.flake = tintWeight; return *this; }
    B& flake(float f) { m.flake = f; return *this; }
    B& kind(uint32_t v) { m.variant = v; return *this; }
};

enum Id {
    // ground
    Asphalt, Paving, PlazaStone, DeckPlate, TrenchWall, LobbyStone, PanelComposite, PanelLight,
    // structure
    SootConcrete, CurtainWall, IndustrialClad, PodiumFront, LedgeConcrete, PylonTitanium, StripCyan, Conduit,
    RailSteel, RailGuide, BridgeFrame, BridgeGlass, BridgeNeon,
    // signage
    SignPanel, SignFrame, Hologram, NeonGas, TetherLight,
    // props
    HvacShell, HvacGrille, HvacBracket, PipeOxide, Guardrail, GuardLed, BarrierConcrete, BarrierStripe, Rebar,
    KioskShell, KioskFront, KioskTrim, KioskSign, CanAlu, PanelPlastic, ChunkConcrete,
    // people
    ClothMat, VisorGlow, CanopyFilm, Skin, ShaftMetal,
    // vehicles
    CarbonPaint, LaminatedGlass, TailBar, HeadLens, TrimPolymer, Underglow, MaglevPaint, PatrolPaint, SearchLens,
    // small lights and roof gear
    LampPole, LampLens, LampStrip, DroneShell, StrobeLens, RotorCarbon, AntennaSteel, AntennaLight, AwningFabric, AwningEdge, VentIron, VentGrille,
    IdCount
};

std::vector<MaterialDef> makeDefs() {
    using namespace photometry;
    std::vector<MaterialDef> d(IdCount);
    auto set = [&](Id id, const char* name, const B& b) { d[id] = {name, b.m}; };
    const Vec3 titanium{0.542f, 0.497f, 0.449f}, steel{0.560f, 0.570f, 0.580f}, aluminium{0.913f, 0.921f, 0.925f}, iron{0.531f, 0.512f, 0.496f};

    // Oil-slicked asphalt. Worn aggregate; the lane-centre oil film and tyre polish live in EvalGround.
    set(Asphalt, "asphalt_oil_slicked", B(AE_MAT_GROUND, {0.072f, 0.071f, 0.072f}, 0.86f).tex(AE_TEX_ASPHALT, 0.55f, 1.0f).relief(0.014f).wet(0.90f).age(0.10f, 0, 0).kind(AE_GROUND_ROAD));
    set(Paving, "paving_granite", B(AE_MAT_GROUND, {0.205f, 0.200f, 0.195f}, 0.74f).tex(AE_TEX_PAVING, 0.4167f, 1.0f).relief(0.010f).wet(0.65f).age(0.35f, 0, 0).kind(AE_GROUND_PAVING));
    set(PlazaStone, "plaza_basalt_honed", B(AE_MAT_GROUND, {0.085f, 0.088f, 0.095f}, 0.52f).tex(AE_TEX_PAVING, 0.30f, 0.6f).relief(0.006f).wet(0.45f).age(0.12f, 0, 0).kind(AE_GROUND_PLAZA));
    set(DeckPlate, "dock_deck_titanium", B(AE_MAT_GROUND, {0.32f, 0.31f, 0.30f}, 0.46f, 0.85f).tex(AE_TEX_DECK, 0.5f, 1.0f).relief(0.006f).wet(0.10f).age(0.30f, 0.45f, 0).kind(AE_GROUND_DECK));
    set(TrenchWall, "trench_concrete", B(AE_MAT_GENERIC, {0.215f, 0.208f, 0.200f}, 0.88f).tex(AE_TEX_CONCRETE, 0.25f, 1.2f).wet(0.92f, 1.0f).age(0.95f, 0.35f, 0.6f));

    // Interiors: honed stone with brass inlay, composite panels and luminous ceiling strips. Never wet.
    set(LobbyStone, "lobby_stone_polished", B(AE_MAT_GROUND, {0.062f, 0.064f, 0.070f}, 0.11f, 0, 0.045f).tex(AE_TEX_PAVING, 0.30f, 0.03f).kind(AE_GROUND_LOBBY));
    set(PanelComposite, "composite_panel", B(AE_MAT_GENERIC, {0.34f, 0.34f, 0.35f}, 0.56f).tex(AE_TEX_METAL, 0.5f, 0.12f).age(0.06f, 0, 0));
    set(PanelLight, "light_panel", B(AE_MAT_EMISSIVE, {0.04f, 0.04f, 0.04f}, 0.3f).glow({1, 1, 1}, kLightPanel, 1.0f));

    // Soot-stained concrete, glass and industrial cladding. EvalFacade adds bays, windows and interiors.
    set(SootConcrete, "tower_concrete_sooted", B(AE_MAT_FACADE, {0.285f, 0.275f, 0.262f}, 0.86f).tex(AE_TEX_CONCRETE, 0.22f, 1.0f).wet(0.88f, 0.8f).age(0.85f, 0.18f, 0.5f).glow({1, 1, 1}, kWindowLit).kind(AE_FACADE_CONCRETE));
    set(CurtainWall, "tower_curtain_wall", B(AE_MAT_FACADE, {0.36f, 0.37f, 0.38f}, 0.34f, 0.80f).tex(AE_TEX_METAL, 0.5f, 0.35f).wet(0.10f, 0.5f).age(0.35f, 0.10f, 0.3f).glow({1, 1, 1}, kWindowLit).kind(AE_FACADE_GLASS));
    set(IndustrialClad, "tower_oxidised_cladding", B(AE_MAT_FACADE, {0.34f, 0.32f, 0.30f}, 0.52f, 0.70f).tex(AE_TEX_METAL, 0.3f, 0.9f).wet(0.35f, 0.9f).age(0.75f, 0.70f, 0.5f).glow({1, 1, 1}, kWindowLit).kind(AE_FACADE_INDUSTRIAL));
    set(PodiumFront, "podium_shopfront", B(AE_MAT_FACADE, {0.135f, 0.132f, 0.130f}, 0.62f).tex(AE_TEX_CONCRETE, 0.4f, 0.8f).wet(0.70f, 0.6f).age(0.55f, 0.12f, 0.8f).glow({1, 1, 1}, kWindowLit * 2.2f).kind(AE_FACADE_PODIUM));
    set(LedgeConcrete, "ledge_concrete", B(AE_MAT_GENERIC, {0.245f, 0.238f, 0.228f}, 0.88f).tex(AE_TEX_CONCRETE, 0.35f, 1.0f).wet(0.90f, 0.7f).age(0.95f, 0.15f, 0.2f));

    // Oxidised titanium. Interference colours come from ApplyWeathering's oxide-film thickness.
    set(PylonTitanium, "pylon_titanium_oxidised", B(AE_MAT_GENERIC, titanium, 0.42f, 1.0f).tex(AE_TEX_METAL, 0.45f, 0.7f).wet(0.10f, 0.9f).age(0.55f, 0.75f, 0.6f));
    set(StripCyan, "pylon_light_strip", B(AE_MAT_EMISSIVE, {0.02f, 0.02f, 0.02f}, 0.30f).glow({0.10f, 0.66f, 1.00f}, 520.0f));
    set(Conduit, "conduit_polymer", B(AE_MAT_GENERIC, {0.045f, 0.045f, 0.048f}, 0.58f).tex(AE_TEX_CONCRETE, 2.0f, 0.3f).wet(0.15f, 0.6f).age(0.4f, 0, 0.4f));
    set(RailSteel, "rail_beam_steel", B(AE_MAT_GENERIC, steel, 0.48f, 1.0f).tex(AE_TEX_METAL, 0.4f, 0.8f).wet(0.10f, 0.8f).age(0.80f, 0.55f, 0));
    set(RailGuide, "rail_guide_strip", B(AE_MAT_EMISSIVE, {0.02f, 0.02f, 0.02f}, 0.30f).glow({0.16f, 0.52f, 1.00f}, 160.0f));
    set(BridgeFrame, "skybridge_frame", B(AE_MAT_GENERIC, titanium, 0.36f, 1.0f).tex(AE_TEX_METAL, 0.5f, 0.5f).wet(0.10f, 0.6f).age(0.30f, 0.30f, 0));
    set(BridgeGlass, "skybridge_glazing", B(AE_MAT_FACADE, {0.30f, 0.30f, 0.31f}, 0.35f, 0.80f).tex(AE_TEX_METAL, 0.5f, 0.3f).wet(0.05f, 0.4f).age(0.10f).glow({1, 1, 1}, kWindowLit * 1.9f).kind(AE_FACADE_BRIDGE));
    set(BridgeNeon, "skybridge_neon", B(AE_MAT_EMISSIVE, {0.03f, 0.03f, 0.03f}, 0.3f).glow({1.00f, 0.13f, 0.38f}, 900.0f));

    set(SignPanel, "sign_plasma_panel", B(AE_MAT_SIGN, {0.02f, 0.02f, 0.02f}, 0.12f, 0, 0.045f).glow({1, 1, 1}, kSign).kind(AE_SIGN_PANEL));
    set(SignFrame, "sign_frame", B(AE_MAT_GENERIC, {0.06f, 0.06f, 0.065f}, 0.45f).tex(AE_TEX_METAL, 1.0f, 0.4f).wet(0.10f, 0.6f).age(0.45f, 0.20f, 0));
    set(Hologram, "hologram_panel", B(AE_MAT_SIGN, {0, 0, 0}, 1.0f).glow({1, 1, 1}, kHolo).kind(AE_SIGN_HOLO));
    set(NeonGas, "neon_tube", B(AE_MAT_NEON, {0.03f, 0.03f, 0.03f}, 0.20f).glow({1, 1, 1}, kNeon));
    set(TetherLight, "orbital_tether", B(AE_MAT_NEON, {0.03f, 0.03f, 0.03f}, 0.20f).glow({1, 1, 1}, 90.0f));

    set(HvacShell, "hvac_galvanised", B(AE_MAT_GENERIC, {0.50f, 0.51f, 0.52f}, 0.50f, 0.85f).tex(AE_TEX_METAL, 1.2f, 0.6f).wet(0.10f, 0.9f).age(0.80f, 0.50f, 0));
    set(HvacGrille, "hvac_grille", B(AE_MAT_GENERIC, {0.055f, 0.055f, 0.058f}, 0.60f).tex(AE_TEX_METAL, 3.0f, 0.8f).wet(0.10f, 0.4f).age(0.70f, 0.10f, 0));
    set(HvacBracket, "bracket_steel", B(AE_MAT_GENERIC, iron, 0.58f, 0.9f).tex(AE_TEX_METAL, 1.5f, 0.6f).wet(0.10f, 0.4f).age(0.60f, 0.80f, 0));
    set(PipeOxide, "pipe_oxidised", B(AE_MAT_GENERIC, {0.40f, 0.36f, 0.32f}, 0.52f, 0.80f).tex(AE_TEX_METAL, 0.8f, 0.7f).wet(0.15f, 1.0f).age(0.60f, 0.85f, 0.3f));
    set(Guardrail, "guardrail_steel", B(AE_MAT_GENERIC, steel, 0.44f, 1.0f).tex(AE_TEX_METAL, 1.0f, 0.6f).wet(0.10f, 0.5f).age(0.45f, 0.45f, 0.4f));
    set(GuardLed, "guardrail_led", B(AE_MAT_EMISSIVE, {0.02f, 0.02f, 0.02f}, 0.3f).glow({1.00f, 0.42f, 0.06f}, 260.0f));
    set(BarrierConcrete, "barrier_concrete", B(AE_MAT_GENERIC, {0.310f, 0.300f, 0.285f}, 0.88f).tex(AE_TEX_CONCRETE, 0.8f, 1.2f).wet(0.95f, 0.5f).age(0.65f, 0.12f, 0.9f));
    set(BarrierStripe, "barrier_retroreflective", B(AE_MAT_GENERIC, {0.62f, 0.30f, 0.025f}, 0.46f).tex(AE_TEX_CONCRETE, 1.0f, 0.4f).wet(0.10f, 0.5f).age(0.50f, 0, 0.5f));
    set(Rebar, "rebar_rusted", B(AE_MAT_GENERIC, {0.21f, 0.105f, 0.060f}, 0.80f, 0.25f).tex(AE_TEX_METAL, 3.0f, 1.0f).wet(0.60f).age(0.30f, 0.60f, 0));
    set(KioskShell, "kiosk_shell", B(AE_MAT_GENERIC, {0.105f, 0.110f, 0.120f}, 0.42f, 0.35f).tex(AE_TEX_METAL, 0.9f, 0.4f).wet(0.10f, 0.7f).age(0.45f, 0.25f, 0.6f));
    set(KioskFront, "kiosk_display", B(AE_MAT_SIGN, {0.02f, 0.02f, 0.02f}, 0.10f, 0, 0.045f).glow({1, 1, 1}, kKiosk).kind(AE_SIGN_PANEL));
    set(KioskTrim, "kiosk_trim", B(AE_MAT_GENERIC, aluminium, 0.32f, 1.0f).tex(AE_TEX_METAL, 2.0f, 0.3f).wet(0.05f, 0.4f).age(0.30f, 0.10f, 0.3f));
    set(KioskSign, "kiosk_sign_strip", B(AE_MAT_EMISSIVE, {0.02f, 0.02f, 0.02f}, 0.3f).glow({1, 1, 1}, 330.0f, 1.0f));
    set(CanAlu, "can_aluminium", B(AE_MAT_GENERIC, {0.80f, 0.79f, 0.78f}, 0.30f, 0.9f).tex(AE_TEX_METAL, 6.0f, 0.5f).wet(0.05f).age(0.35f, 0, 0));
    set(PanelPlastic, "debris_panel", B(AE_MAT_GENERIC, {0.17f, 0.16f, 0.15f}, 0.56f).tex(AE_TEX_CONCRETE, 2.0f, 0.5f).wet(0.35f).age(0.50f, 0, 0));
    set(ChunkConcrete, "debris_concrete", B(AE_MAT_GENERIC, {0.270f, 0.260f, 0.245f}, 0.92f).tex(AE_TEX_CONCRETE, 1.6f, 1.4f).wet(0.95f).age(0.40f, 0, 0));

    set(ClothMat, "cloth_rainwear", B(AE_MAT_GENERIC, {0.16f, 0.16f, 0.17f}, 0.66f).tex(AE_TEX_FABRIC, 3.0f, 0.8f).wet(0.60f));
    set(VisorGlow, "visor_hud", B(AE_MAT_EMISSIVE, {0.02f, 0.02f, 0.02f}, 0.15f).glow({0.28f, 0.88f, 1.00f}, kVisor));
    set(CanopyFilm, "umbrella_film", B(AE_MAT_GENERIC, {0.12f, 0.13f, 0.15f}, 0.22f).tex(AE_TEX_FABRIC, 2.0f, 0.2f).wet(0.05f).coat(0.6f, 0.08f));
    set(Skin, "skin", B(AE_MAT_GENERIC, {0.42f, 0.27f, 0.20f}, 0.50f, 0, 0.028f).tex(AE_TEX_FABRIC, 8.0f, 0.1f).wet(0.10f));
    set(ShaftMetal, "umbrella_shaft", B(AE_MAT_GENERIC, steel, 0.30f, 1.0f).tex(AE_TEX_METAL, 4.0f, 0.2f));

    // Carbon-ceramic chassis paint: metallic flake base under a hard clear coat.
    set(CarbonPaint, "carbon_ceramic_paint", B(AE_MAT_PAINT, {1, 1, 1}, 0.38f, 0.55f).tex(AE_TEX_CARBON, 4.0f, 0.0f).coat(1.0f, 0.045f).wet(0.0f).age(0.10f, 0, 0.25f).flake(0.7f));
    set(LaminatedGlass, "laminated_glass", B(AE_MAT_GLASS, {0.012f, 0.014f, 0.016f}, 0.045f, 0, 0.045f).coat(0.0f, 0.04f));
    set(TailBar, "tail_light_bar", B(AE_MAT_EMISSIVE, {0.05f, 0.01f, 0.01f}, 0.2f).glow({1.00f, 0.045f, 0.030f}, kTailLight));
    set(HeadLens, "headlight_lens", B(AE_MAT_EMISSIVE, {0.05f, 0.05f, 0.05f}, 0.1f).glow({0.92f, 0.96f, 1.00f}, kHeadLight));
    set(TrimPolymer, "trim_polymer", B(AE_MAT_GENERIC, {0.032f, 0.032f, 0.034f}, 0.48f).tex(AE_TEX_CARBON, 5.0f, 0.5f).wet(0.10f).age(0.20f, 0, 0.5f));
    set(Underglow, "hover_pad", B(AE_MAT_EMISSIVE, {0.02f, 0.02f, 0.02f}, 0.3f).glow({0.20f, 0.60f, 1.00f}, kUnderglow));
    set(MaglevPaint, "maglev_livery", B(AE_MAT_PAINT, {0.55f, 0.58f, 0.62f}, 0.36f, 0.35f).tex(AE_TEX_CARBON, 4.0f, 0.0f).coat(1.0f, 0.06f).age(0.20f, 0, 0).flake(0.35f));
    set(PatrolPaint, "patrol_ceramic", B(AE_MAT_PAINT, {0.90f, 0.90f, 0.95f}, 0.44f, 0.20f).tex(AE_TEX_CARBON, 4.0f, 0.0f).coat(0.8f, 0.08f).age(0.15f, 0, 0).flake(0.2f));
    set(SearchLens, "searchlight_lens", B(AE_MAT_EMISSIVE, {0.05f, 0.05f, 0.05f}, 0.1f).glow({0.90f, 0.95f, 1.00f}, kSearchLens));

    set(LampPole, "lamp_pole", B(AE_MAT_GENERIC, {0.40f, 0.39f, 0.38f}, 0.46f, 0.85f).tex(AE_TEX_METAL, 1.0f, 0.4f).wet(0.10f, 0.8f).age(0.55f, 0.45f, 0.5f));
    set(LampLens, "lamp_lens", B(AE_MAT_EMISSIVE, {0.05f, 0.05f, 0.05f}, 0.2f).glow({1, 1, 1}, kLampLens, 1.0f));
    set(LampStrip, "lamp_marker", B(AE_MAT_EMISSIVE, {0.02f, 0.02f, 0.02f}, 0.3f).glow({0.12f, 0.80f, 0.95f}, 220.0f));
    set(DroneShell, "drone_shell", B(AE_MAT_GENERIC, {0.070f, 0.072f, 0.076f}, 0.38f, 0.2f).tex(AE_TEX_CARBON, 6.0f, 0.4f).wet(0.05f));
    set(StrobeLens, "drone_strobe", B(AE_MAT_EMISSIVE, {0.05f, 0.05f, 0.05f}, 0.1f).glow({0.85f, 0.92f, 1.00f}, kStrobe));
    set(RotorCarbon, "drone_rotor", B(AE_MAT_GENERIC, {0.040f, 0.040f, 0.042f}, 0.50f).tex(AE_TEX_CARBON, 8.0f, 0.3f));
    set(AntennaSteel, "antenna_steel", B(AE_MAT_GENERIC, steel, 0.55f, 0.9f).tex(AE_TEX_METAL, 0.6f, 0.5f).wet(0.10f).age(0.50f, 0.60f, 0));
    set(AntennaLight, "antenna_beacon", B(AE_MAT_EMISSIVE, {0.05f, 0.01f, 0.01f}, 0.2f).glow({1, 1, 1}, 2400.0f, 1.0f));
    set(AwningFabric, "awning_fabric", B(AE_MAT_GENERIC, {0.42f, 0.41f, 0.40f}, 0.72f).tex(AE_TEX_FABRIC, 1.5f, 0.9f).wet(0.55f).age(0.60f, 0, 0));
    set(AwningEdge, "awning_led", B(AE_MAT_EMISSIVE, {0.02f, 0.02f, 0.02f}, 0.3f).glow({1.00f, 0.55f, 0.18f}, 180.0f));
    set(VentIron, "vent_cast_iron", B(AE_MAT_GENERIC, {0.23f, 0.21f, 0.20f}, 0.68f, 0.7f).tex(AE_TEX_METAL, 1.5f, 0.9f).wet(0.20f).age(0.70f, 0.80f, 0.4f));
    set(VentGrille, "vent_grille", B(AE_MAT_GENERIC, {0.050f, 0.050f, 0.052f}, 0.60f, 0.3f).tex(AE_TEX_METAL, 3.0f, 0.8f).wet(0.10f).age(0.60f, 0.30f, 0));
    return d;
}

}  // namespace

MaterialTable buildMaterials() {
    MaterialTable t;
    t.defs = makeDefs();
    std::vector<std::vector<Id>> parts(ArchCount);
    auto map = [&](std::initializer_list<int> archs, std::vector<Id> ids) { for (int a : archs) parts[static_cast<size_t>(a)] = ids; };
    map({ArchAsphalt}, {Asphalt});
    map({ArchSidewalk}, {Paving});
    map({ArchPlaza}, {PlazaStone});
    map({ArchDockDeck}, {DeckPlate});
    map({ArchLobbyFloor}, {LobbyStone});
    map({ArchPanel}, {PanelComposite});
    map({ArchLightPanel}, {PanelLight});
    map({ArchTowerConcrete}, {SootConcrete});
    map({ArchTowerGlass}, {CurtainWall});
    map({ArchTowerIndustrial}, {IndustrialClad});
    map({ArchPodium}, {PodiumFront});
    map({ArchLedge}, {LedgeConcrete});
    map({ArchRetainingWall}, {TrenchWall});
    map({ArchPylon}, {PylonTitanium, StripCyan, Conduit});
    map({ArchRailBeam}, {RailSteel, RailGuide});
    map({ArchSkybridge}, {BridgeFrame, BridgeGlass, BridgeNeon});
    map({ArchSignBlade, ArchSignWall}, {SignPanel, SignFrame});
    map({ArchHoloPanel}, {Hologram});
    map({ArchNeonTube}, {NeonGas});
    map({ArchTether}, {TetherLight});
    map({ArchHvac}, {HvacShell, HvacGrille, HvacBracket});
    map({ArchPipe}, {PipeOxide});
    map({ArchGuardrail}, {Guardrail, GuardLed});
    map({ArchBarrier, ArchBarrierDamaged, ArchBarrierRubble}, {BarrierConcrete, BarrierStripe, Rebar});
    map({ArchKiosk, ArchKioskDamaged, ArchKioskRubble}, {KioskShell, KioskFront, KioskTrim, KioskSign});
    map({ArchDebrisCan}, {CanAlu});
    map({ArchDebrisPanel}, {PanelPlastic});
    map({ArchDebrisChunk}, {ChunkConcrete});
    map({ArchCrowdA, ArchCrowdUmbrella}, {ClothMat, VisorGlow, CanopyFilm, Skin, ShaftMetal});
    map({ArchCarGround, ArchCarHover, ArchTruckHover}, {CarbonPaint, LaminatedGlass, TailBar, HeadLens, TrimPolymer, Underglow});
    map({ArchMaglev}, {MaglevPaint, LaminatedGlass, TailBar, HeadLens, TrimPolymer, Underglow});
    map({ArchPatrolCraft}, {PatrolPaint, LaminatedGlass, TailBar, SearchLens, TrimPolymer, Underglow});
    map({ArchStreetLamp}, {LampPole, LampLens, LampStrip});
    map({ArchDrone}, {DroneShell, StrobeLens, RotorCarbon});
    map({ArchAntenna}, {AntennaSteel, AntennaLight});
    map({ArchAwning}, {AwningFabric, AwningEdge});
    map({ArchVent}, {VentIron, VentGrille});
    for (int a = 0; a < ArchCount; ++a) {
        t.base[a] = static_cast<uint32_t>(t.gpu.size());
        t.parts[a] = static_cast<uint32_t>(parts[static_cast<size_t>(a)].size());
        for (Id id : parts[static_cast<size_t>(a)]) t.gpu.push_back(t.defs[id].m);
    }
    return t;
}

uint32_t MaterialTable::emissiveParts(int a) const {
    uint32_t bits = 0;
    for (uint32_t p = 0; p < parts[a]; ++p) bits |= gpu[base[a] + p].shaderClass == AE_MAT_EMISSIVE ? 1u << p : 0u;
    return bits;
}

std::vector<std::string> validateMaterials(const MaterialTable& t) {
    std::vector<std::string> bad;
    for (const MaterialDef& d : t.defs) {
        const GpuMaterial& m = d.m;
        auto fail = [&](const std::string& s) { bad.push_back(std::string(d.name) + ": " + s); };
        const float hi = std::max({m.baseColor.x, m.baseColor.y, m.baseColor.z});
        const bool emitter = m.shaderClass == AE_MAT_SIGN || m.shaderClass == AE_MAT_NEON || m.shaderClass == AE_MAT_EMISSIVE;
        // Nothing real is blacker than fresh asphalt binder or whiter than clean snow.
        if (!emitter && m.shaderClass != AE_MAT_GLASS && m.shaderClass != AE_MAT_PAINT) {
            if (m.metallic < 0.5f && (hi < 0.02f || hi > 0.90f)) fail("dielectric albedo outside 0.02..0.90");
            if (m.metallic >= 0.95f && hi < 0.40f) fail("pure metal darker than any engineering alloy");
        }
        if (m.metallic < 0.5f && (m.f0 < 0.02f || m.f0 > 0.08f)) fail("dielectric F0 outside 0.02..0.08");
        if (m.roughness < 0.03f || m.roughness > 1.0f) fail("roughness out of range");
        if (m.porosity > 0.5f && m.metallic > 0.5f) fail("porous metal");
        if (emitter && m.emissiveNits <= 0) fail("emitter without a luminance");
        if (m.heightScale > 0.03f) fail("parallax deeper than 30 mm will swim");
    }
    for (int a = 0; a < ArchCount; ++a)
        if (t.parts[a] == 0) bad.push_back(std::string(archInfo(a).name) + ": no material");
    return bad;
}

}  // namespace aether
