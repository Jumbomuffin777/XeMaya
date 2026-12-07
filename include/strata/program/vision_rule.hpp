// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/program/vision_rule.hpp - which models the plain path reads pictures for (--vision).
//
// The picture rows go in at the <|image_pad|> cells and take their positions from the M-RoPE table
// (kernels/mrope.hpp), whose sector rule is ggml's imrope with sections {11, 11, 10, 0} over 64 rotary dims.  Qwen3.5
// (qwen35, qwen35moe) rotates that way; XeMaya: so does Qwen 4 (qwen4exp), whose file says so in its metadata.  A
// qwen4exp file with another rotation is refused rather than read with the wrong positions.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::program {

inline bool vision_rule_ok(const std::string& arch, const std::vector<uint32_t>& sections, uint32_t rope_dims) {
    if (arch == "qwen35" || arch == "qwen35moe") return true;
    if (arch != "qwen4exp") return false;
    return rope_dims == 64 && sections.size() >= 3 && sections[0] == 11 && sections[1] == 11 && sections[2] == 10 &&
           (sections.size() < 4 || sections[3] == 0);
}

}  // namespace strata::program
