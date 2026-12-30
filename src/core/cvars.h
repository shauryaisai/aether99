// Tunables. See cvars.def for the list.
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace aether {

struct CVars {
#define AE_CVAR(field, name, def, lo, hi, help) float field = def;
#include "core/cvars.def"
#undef AE_CVAR
};

struct CVarInfo {
    const char* name;
    const char* help;
    float def, lo, hi;
    float CVars::*field;
};

const std::vector<CVarInfo>& cvarTable();

// Returns false for unknown names. Values are clamped to the declared range.
bool setCVar(CVars& cv, std::string_view name, float value);
bool getCVar(const CVars& cv, std::string_view name, float& value);

// Applies `key = value` lines from the named [section]; keys before any section always apply.
// Unknown keys and malformed lines are reported in `errors`, never ignored.
bool applyIniSection(CVars& cv, const std::string& text, std::string_view section, std::vector<std::string>& errors);
bool loadTextFile(const std::string& path, std::string& out);

}  // namespace aether
