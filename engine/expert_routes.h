#pragma once
#include <stdint.h>
// One record per active set of <=16 tokens, ascending expert then row.
// slot[u] = expert | (n<<9) | (offset<<14); pick[offset+i] = t*9+k.
// Implicit shared expert is 256, k=8. Dense: 6 pseudo-experts, k=0..5.
// At N<=64, capacity required <=293 slots and <=576 picks. At N<=16384,
// the 257 remainders add <= floor(257*15/16)=240 slots beyond 9*N/16.
struct Slots {
  uint32_t slot_count;
  uint32_t slot[9472];
  uint32_t pick[147456];
};
