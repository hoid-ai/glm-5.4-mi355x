#pragma once
namespace four {
struct ReqMu {                                           // one launch for NU users; all ranks get the same values. Rows [0, up) of a user are in the cache, tokens [0, plen) are known, up < plen
  uint32_t step0, abort_id; int up[NU], ub[NU], plen[NU], max_new[NU], ign[NU]; const uint32_t* prompt[NU];
  uint32_t x[MAX_T]; };                                  // first input tokens: x[u * R + i], or ~0 = take the prompt's
struct EngineArgs {                                      // by value = scalar registers: no pointer chasing in the loop
  const LayerW *layer, *norm_final, *norm_mtp; const MlpW* mlp; HalfScratch* hs; PeerBox* const* peer; PeerBox* px[RANKS]; MlpScratch* ms;
  AttnEnv attn; SeamEnv seam; HeadEnv head; int rank; ReqMu q;
  uint64_t* mark;                                        // [256] last place of every workgroup (-DENGINE_MARK builds): step << 32 | slot << 8 | stage
};

const void* kernel(int width);
void launch(int width,const EngineArgs&,hipStream_t);
size_t argument_size();
}
