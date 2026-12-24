// env.h : what the host builds once per GPU and what it passes per request. used by the device kernel.
#pragma once
#include "glm54.h"
#include "ops.h"
#include "attention.h"
#include "seam.h"
#include "mlp.h"
#include "head.h"
constexpr int BANKS = SLOTS + 1;                         // KV banks: one a slot, 106 = the draft layer
struct EngineEnv {                                       // lives in this GPU's memory
  int rank;
  LayerW layer[STORED + 1]; MlpW mlp[STORED + 1];        // by stored layer, [78] = draft layer
  LayerW norm_final, norm_mtp;                           // only n_in is set: model.norm, shared_head.norm
  HalfScratch* hs; PeerBox* const* peer; MlpScratch* ms; // hs[4], peer[8], ms[2]
  AttnEnv attn; SeamEnv seam; HeadEnv head;              // attn.p0 and head.ignore_eos / abort_id come from Req
};
struct Req {                                             // one launch = one request; all ranks get the same values
  uint32_t step0;                                        // steps count up over the life of the process (tags must never repeat)
  int p0, plen, max_new, ignore_eos; uint32_t abort_id;  // rows [0, p0) are already in the KV cache; p0 < plen
  const uint32_t* prompt;                                // this GPU's copy, plen tokens
};
