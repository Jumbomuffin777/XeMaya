// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/program/vision_rule_test.cpp - --vision's model rule (vision_rule.hpp).
#include "strata/program/vision_rule.hpp"

#include <cstdio>

using strata::program::vision_rule_ok;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    CHECK(vision_rule_ok("qwen35", {}, 0));
    CHECK(vision_rule_ok("qwen35moe", {}, 0));
    CHECK(vision_rule_ok("qwen4exp", {11, 11, 10, 0}, 64));            // Qwen 4 35B-A3B (GSQ-RCO, UD)
    CHECK(vision_rule_ok("qwen4exp", {11, 11, 10}, 64));
    CHECK(!vision_rule_ok("qwen4exp", {16, 24, 24, 0}, 128));          // another rotation: not read wrong
    CHECK(!vision_rule_ok("qwen4exp", {11, 11, 10, 0}, 128));
    CHECK(!vision_rule_ok("qwen4exp", {}, 64));                        // no sections: not an M-RoPE file
    CHECK(!vision_rule_ok("qwen4exp", {11, 11, 10, 4}, 64));
    CHECK(!vision_rule_ok("qwen3moe", {11, 11, 10, 0}, 64));
    if (fails == 0) std::puts("vision_rule_test: ok");
    return fails == 0 ? 0 : 1;
}
