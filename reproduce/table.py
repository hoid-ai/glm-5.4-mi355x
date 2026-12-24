"""Prepare the measured vLLM dispatch table from the pinned image in a fresh container."""
from pathlib import Path
import hashlib
import sys

BASE = "153d213923bf086dd2b21312f881f28ff5b0e9bc3fd792ec2b424bb1ed7eabf4"
TARGET = "d292e01c7c782282777ff1a560365f6b1a419b28095c470609da5cae68ac184a"
# AITER dispatch settings for one through eight rows, measured on MI355X.
SMALL = """gfx950,256,1,6144,256,256,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float8_e4m3fn,QuantType.per_1x32,1,0,32,0,14.4516,flydsl_moe1_afp8_wfp8_bf16_t32x64x256_gui_kw2_fp8,0.0%,8.2382,flydsl_moe2_layout_afp8_wfp8_bf16_t32x128x128_atomic_nt_sbm32,0.0%,22.6898,0,0,0,3.33,53238.81
gfx950,256,2,6144,256,256,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float8_e4m3fn,QuantType.per_1x32,1,0,32,0,15.678,flydsl_moe1_afp8_wfp8_bf16_t32x64x256_bnt0_gui_kw2_fp8,0.0%,9.7877,flydsl_moe2_layout_afp8_wfp8_bf16_t32x128x256_atomic_nt_sbm32,0.0%,25.4657,0,0,0,5.93,47436.21
gfx950,256,3,6144,256,256,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float8_e4m3fn,QuantType.per_1x32,1,0,32,0,17.4802,flydsl_moe1_afp8_wfp8_bf16_t32x64x256_bnt0_gui_kw2_fp8,0.0%,13.7067,flydsl_moe2_layout_afp8_wfp8_bf16_t32x128x128_reduce_sbm32,0.0%,31.1869,0,0,0,7.26,38734.69
gfx950,256,4,6144,256,256,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float8_e4m3fn,QuantType.per_1x32,1,0,32,0,21.2939,flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w2_gui_kw2_fp8,0.0%,15.651,flydsl_moe2_layout_afp8_wfp8_bf16_t32x128x128_reduce_sbm32,0.0%,36.9449,0,0,0,8.17,32698.24
gfx950,256,5,6144,256,256,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float8_e4m3fn,QuantType.per_1x32,1,0,32,0,24.8789,flydsl_moe1_afp8_wfp8_bf16_t32x128x256_w2_bnt0_gui_fp8,0.0%,17.5534,flydsl_moe2_layout_afp8_wfp8_bf16_t32x128x128_reduce_sbm32,0.0%,42.4323,0,0,0,8.9,28470.1
gfx950,256,6,6144,256,256,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float8_e4m3fn,QuantType.per_1x32,1,0,32,0,28.3464,flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w4_bnt0_gui_fp8,0.0%,19.6747,flydsl_moe2_layout_afp8_wfp8_bf16_t32x128x128_reduce_nt_sbm32,0.0%,48.0211,0,0,0,9.43,25157.07
gfx950,256,8,6144,256,256,8,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float8_e4m3fn,QuantType.per_1x32,1,0,32,0,36.1935,flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w4_gui_fp8,0.0%,23.4043,flydsl_moe2_layout_afp8_wfp8_bf16_t32x128x128_atomic_sbm32,0.0%,59.5978,0,0,0,10.13,20271.0"""

def build(data):
    if hashlib.sha256(data).hexdigest() != BASE:
        raise ValueError("Unexpected AITER base table")
    lines = data.decode().splitlines()
    rows = [lines[0].rsplit(",", 1)[0], *SMALL.splitlines()]
    for line in lines[1:]:
        fields = line.split(",")[:-1]
        if fields[0] == "gfx950" and fields[4:7] == ["256", "257", "9"] and int(fields[2]) >= 16:
            fields[5:7] = ["256", "8"]
            rows.append(",".join(fields))
    output = ("\n".join(rows) + "\n").encode()
    if hashlib.sha256(output).hexdigest() != TARGET:
        raise ValueError("Dispatch table reconstruction failed")
    return output


if __name__ == "__main__":
    root = Path(sys.argv[1])
    output = build((root / "glm5_mxfp8_tuned_fmoe.csv").read_bytes())
    with (root / "glm54_mxfp8_tuned_fmoe.csv").open("xb") as table:
        table.write(output)
