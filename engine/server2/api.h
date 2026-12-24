#pragma once
#include "batch.h"
// Process lifetime backend. Single calling thread, blocking calls. Zero
// succeeds. Stop the process on a backend error. e2_error is borrowed.
extern "C" {
  int e2_init(const char* weights, int kvlen, int maxN, int maxpos, int threads);
  int e2_copy(int src, int dst, int n);
  // head_rows indexes the N physical rows. No padding in head_rows. Supply
  // null pointers if nheads == 0. next receives greedy token IDs in head order.
  // e2_decode is write-only, no prompt rows, every live row gets one head.
  // Force 0=auto, 1=staged, 2=mega. Unsupported shapes always run staged.
  // e2_last_path reports the last decode path or zero before the first decode.
  // One writer, one current token plus n-1 proposals. Output words
  // are count, n target IDs, n-1 new proposals. Count zero requests
  // the usual staged path and does not mutate cache contents.
  // Two greedy D3 writers. Each receives count, four targets, three proposals.
  int e2_verify_fixed_pair(const Row2* x,int code,uint32_t* out);
  int e2_verify_pair(const Row2* x,int ignore,uint32_t* out);
  int e2_verify_fixed_n(int n,const Row2* x,int count,uint32_t* out);
  int e2_verify_n(int n,const Row2* x,int ignore,uint32_t* out);
  int e2_decode(const Row2* rows,int N,const int* head_rows,int nheads,uint32_t* next);
  int e2_set_path(int mode);
  int e2_last_path();
  int e2_step(const Row2* rows,int N,const int* head_rows,int nheads,uint32_t* next);
  // Same physical rows as previous call. Blank rejected rows (pos=-1).
  // Supply known next in Row2.next for every live row, including prefill.
  int e2_draft(const Row2* rows,int N,const int* head_rows,int nheads,uint32_t* next);
  // Like first e2_draft following e2_step. 2..7 rounds for a fixed set
  // of heads. next[round*nheads+head] receives each greedy token.
  // The next model call must be e2_step.
  int e2_chain(const Row2* rows,int N,const int* head_rows,int nheads,uint32_t* next,int rounds);
  // Opt-in. After a successful target call, before draft or further model
  // work, replace greedy IDs in place. Temperatures of zero stay greedy.
  int e2_sample(int n,const double* temperature,const double* top_p,
                const double* uniforms,uint32_t* next);
  const char* e2_error();
}
