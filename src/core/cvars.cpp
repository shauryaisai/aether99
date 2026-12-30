#include "core/cvars.h"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <sstream>

namespace aether {

const std::vector<CVarInfo>& cvarTable() {
    static const std::vector<CVarInfo> table = {
#define AE_CVAR(field, name, def, lo, hi, help) {name, help, def, lo, hi, &CVars::field},
#include "core/cvars.def"
#undef AE_CVAR
    };
    return table;
}

bool setCVar(CVars& cv, std::string_view name, float value) {
    for (const CVarInfo& i : cvarTable()) {
        if (name == i.name) {
            cv.*(i.field) = std::clamp(value, i.lo, i.hi);
            return true;
        }
    }
    return false;
}

bool getCVar(const CVars& cv, std::string_view name, float& value) {
    for (const CVarInfo& i : cvarTable()) {
        if (name == i.name) {
            value = cv.*(i.field);
            return true;
        }
    }
    return false;
}

static std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

bool applyIniSection(CVars& cv, const std::string& text, std::string_view section, std::vector<std::string>& errors) {
    std::istringstream in(text);
    std::string raw;
    std::string current;
    size_t before = errors.size();
    int lineNo = 0;
    while (std::getline(in, raw)) {
        ++lineNo;
        std::string_view line = raw;
        if (size_t c = line.find_first_of(";#"); c != std::string_view::npos) line = line.substr(0, c);
        line = trim(line);
        if (line.empty()) continue;
        if (line.front() == '[' && line.back() == ']') {
            current = std::string(line.substr(1, line.size() - 2));
            continue;
        }
        if (!current.empty() && current != section) continue;
        size_t eq = line.find('=');
        if (eq == std::string_view::npos) {
            errors.push_back("line " + std::to_string(lineNo) + ": expected key = value");
            continue;
        }
        std::string_view key = trim(line.substr(0, eq));
        std::string_view val = trim(line.substr(eq + 1));
        float v = 0;
        auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), v);
        if (ec != std::errc() || end != val.data() + val.size()) {
            errors.push_back("line " + std::to_string(lineNo) + ": bad number for " + std::string(key));
            continue;
        }
        if (!setCVar(cv, key, v)) errors.push_back("line " + std::to_string(lineNo) + ": unknown cvar " + std::string(key));
    }
    return errors.size() == before;
}

bool loadTextFile(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

}  // namespace aether
