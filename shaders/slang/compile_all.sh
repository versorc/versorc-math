#!/usr/bin/env bash
set -euo pipefail

# Compile all single-source Slang compute shaders into:
#   1) Vulkan SPIR-V 1.3 (../<name>.spv) + validate against vulkan1.1
#   2) CUDA PTX (../ptx/<name>.ptx) with 8-byte StructuredBuffer ptrs
#   3) Shared Slang NVRTC prelude + per-kernel CUDA fallback bodies for older drivers

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHADERS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PTX_DIR="${SHADERS_DIR}/ptx"

mkdir -p "${PTX_DIR}"

KERNELS=(
    "vec_add:versorc_vec_add:spirv_1_3"
    "silu_mul:versorc_silu_mul:spirv_1_3"
    "rope:versorc_rope:spirv_1_3"
    "rmsnorm:versorc_rmsnorm:spirv_1_3+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot"
    "pga_transform:versorc_pga_transform:spirv_1_3"
    "cga_transform:versorc_cga_transform:spirv_1_3"
    "ga_cl3_batch:versorc_ga_cl3_batch:spirv_1_3"
    "poincare_mobius_batch:versorc_poincare_mobius_batch:spirv_1_3"
    "cl2_batch:versorc_cl2_batch:spirv_1_3"
    "quat_batch:versorc_quat_batch:spirv_1_3"
    "sta_batch:versorc_sta_batch:spirv_1_3"
    "quant_lattice_batch:versorc_quant_lattice_batch:spirv_1_3"
    "manifold_grid_batch:versorc_manifold_grid_batch:spirv_1_3"
    "stat_latent_batch:versorc_stat_latent_batch:spirv_1_3"
    "spectral_align_batch:versorc_spectral_align_batch:spirv_1_3"
)

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

for entry in "${KERNELS[@]}"; do
    IFS=":" read -r name cu_entry spv_profile <<< "${entry}"
    src="${SCRIPT_DIR}/${name}.slang"
    spv_out="${SHADERS_DIR}/${name}.spv"
    ptx_out="${PTX_DIR}/${name}.ptx"
    cu_tmp="${TMP_DIR}/${name}.cu"

    echo "[slangc] ${name}.slang -> SPIR-V (${spv_profile})"
    slangc "${src}" \
        -I "${SCRIPT_DIR}" \
        -target spirv \
        -profile "${spv_profile}" \
        -fvk-use-gl-layout \
        -O3 \
        -entry main \
        -stage compute \
        -o "${spv_out}"

    if command -v spirv-val >/dev/null 2>&1; then
        spirv-val --target-env vulkan1.1 "${spv_out}"
    fi

    echo "[slangc] ${name}.slang -> CUDA PTX (${cu_entry})"
    slangc "${src}" \
        -I "${SCRIPT_DIR}" \
        -D TARGET_CUDA=1 \
        -target ptx \
        -O3 \
        -Xnvrtc... -DSLANG_CUDA_STRUCTURED_BUFFER_NO_COUNT -arch=compute_75 -X. \
        -entry "${cu_entry}" \
        -stage compute \
        -o "${ptx_out}"

    # Strip trailing NUL byte so include_str! produces clean PTX text
    python3 - "${ptx_out}" <<'PY'
import sys
p = sys.argv[1]
with open(p, 'rb') as f:
    data = f.read().rstrip(b'\x00')
with open(p, 'wb') as f:
    f.write(data)
PY

    echo "[slangc] ${name}.slang -> CUDA RTC fallback body"
    slangc "${src}" \
        -I "${SCRIPT_DIR}" \
        -D TARGET_CUDA=1 \
        -target cuda \
        -O3 \
        -entry "${cu_entry}" \
        -stage compute \
        -o "${cu_tmp}"
done

# Extract shared Slang NVRTC prelude via longest common prefix across all kernels
python3 - "${SCRIPT_DIR}" "${TMP_DIR}" "${PTX_DIR}" "${KERNELS[@]}" <<'PY'
import sys, os

script_dir, tmp_dir, ptx_dir = sys.argv[1], sys.argv[2], sys.argv[3]
kernels = [k.split(':')[0] for k in sys.argv[4:]]

cleaned = {}
for name in kernels:
    with open(os.path.join(tmp_dir, f'{name}.cu'), 'r', encoding='utf-8') as f:
        s = f.read()
    # Remove dead non-RTC glibc #else block so NVRTC needs zero system headers
    marker = '#if SLANG_CUDA_RTC\n\n#else'
    i = s.find(marker)
    j = s.find('// Define SLANG_CUDA_ENABLE_HALF', i)
    assert i != -1 and j != -1, f"Unexpected CUDA prelude layout in {name}.cu"
    s = s[:i] + '#if SLANG_CUDA_RTC\n#endif\n' + s[j:]
    cleaned[name] = s

# Split cleanly at the exact end of Slang's static C++ prelude (WMMA / EOF of prelude)
end_marker = '} // namespace Slang_CUDA_WMMA\n#endif // #if (((__CUDACC_VER_MAJOR__ >=12)&&(__CUDACC_VER_MINOR__>=5)) || (CUDA_VERSION >= 12050))\n\n#endif\n'
first = cleaned[kernels[0]]
pos = first.find(end_marker)
assert pos != -1, "Could not find Slang prelude end marker"
split_idx = pos + len(end_marker)
prelude = first[:split_idx]

for name, s in cleaned.items():
    assert s[:split_idx] == prelude, f"Prelude mismatch in {name}.cu"
    body = s[split_idx:].replace(script_dir + '/', 'versorc_slang/')
    with open(os.path.join(ptx_dir, f'{name}.kernel.cu'), 'w', encoding='utf-8') as bf:
        bf.write(body)

with open(os.path.join(ptx_dir, 'slang_cuda_prelude.cuh'), 'w', encoding='utf-8') as pf:
    pf.write(prelude)

print(f"Extracted shared slang_cuda_prelude.cuh ({len(prelude)} bytes) and {len(kernels)} kernel bodies cleanly.")
PY

ls -lh "${SHADERS_DIR}"/*.spv "${PTX_DIR}"
