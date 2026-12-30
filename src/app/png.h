#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aether {
bool writePng(const std::string& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgba);
}
