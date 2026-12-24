# Scheduler settings for one server with eight MI355X GPUs.
# The timing tables below were measured on that machine type with
# development prompts. They choose between kernel paths and draft depths, so
# other hardware needs new measurements. "x" means not measured.
# Position buckets, by last token position: under 2048, 4096, 16384, 65536, and above.

export E2_PACK_UPLOAD=1
export E2_MTP_CHAIN=1
export E2_FAST_READ=1
export E2_FUSED_HANDOFF=1
export E2_FOLD_FIRST=1
export E2_HEAD_HANDOFF=1
export E2_ORDERED_READ=1
export E2_PATH=auto
# Gain of the persistent kernel over staged kernels in basis points (100 = 1%),
# by number of active rows, 1 to 16. The second table is for positions from 16384.
export E2_PATH_GAIN_BP=x,x,x,x,x,x,x,x,x,x,x,x,x,x,x,x
export E2_PATH_LONG_GAIN_BP=x,x,x,x,x,x,x,x,x,x,x,x,x,x,x,x
export E2_DIRECT_TOKENS=1
export E2_UP_ASYNC=1
export E2_LOOKUP=1
# Benchmark switches for simulated draft acceptance. Keep both at 0 for normal use.
export E2_FIXED_FUSED=0
export E2_FIXED_PAIR=0
export E2_PAIR=1
export E2_FOUR=1
# One request: gain of the single-request kernel over staged kernels in basis points.
# Five position buckets, each with 3, 5, 6 and 7 drafts.
export E2_FOUR_GAIN_BP=2631,1521,1197,821,2335,1263,874,514,2239,1076,698,353,2142,931,551,-200,2116,844,414,-200
# Two requests, three drafts each: gain of the pair kernel in basis points.
# Only the first five entries are used, one per position bucket.
export E2_PAIR_GAIN_BP=589,445,-200,-200,-200,x,x,x,x,x,x,x,x,x,x,x
# Two requests: microseconds per step. Five buckets, each with 3 and 7 drafts.
export E2_PAIR_US=11826,15639,13071,17331,14002,17772,13993,17736,14307,18406
# One request: microseconds per step. Five buckets, each with 3, 5, 6 and 7 drafts.
export E2_DEPTH_US=8264,10321,11185,12137,9220,11456,12470,13335,9572,12012,13043,13963,9773,12253,13382,14657,10028,12663,13753,14857
# Most rows per step that several requests can share for prompt lookup.
export E2_MULTI_LOOKUP_ROWS=64
