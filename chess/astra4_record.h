// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstdint>
struct Record {
    uint64_t targets[32];                 // attack rays, including defended sites
    uint8_t token[64], src[32];           // empty=0, us 1..6, them 7..12, stm ranks oriented up
    uint8_t n, rights, ep, clock;         // ep=64 if absent
    int16_t cp;
    int8_t term;                          // -1 mate for stm, 0 draw, 2 undecided
    uint8_t check;
};
static_assert(sizeof(Record)==360);
