# Security Policy

## Supported Versions

Security updates and bug fixes are maintained on the latest `0.2.x` release line:

| Version | Supported |
| :--- | :---: |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a Vulnerability

If you discover a security or memory-safety vulnerability (including unsoundness in `unsafe` SIMD/AVX2/SP2 code, buffer handling in PyO3/PEP 3118 FFI, or Vulkan SPIR-V host/shader boundaries), please **do not open a public GitHub issue**.

Instead, report it privately through either of the following channels:

1. **GitHub Private Vulnerability Reporting (Preferred):** Use the **Security** tab -> **Advisories** -> **Report a vulnerability** on [github.com/versorc/versorc-math](https://github.com/versorc/versorc-math/security/advisories).
2. **Direct Email:** Send details to `zeph.systems@proton.me` with the subject `[SECURITY] versorc-math: <short summary>`.

### What to Include

- Affected version / commit hash, feature flags (`vulkan`, `cuda`, `gpu-universal`, `python`, `bytemuck`, `serde`, `audit`), and target architecture (`x86_64` AVX2, `aarch64`, etc.).
- Minimal reproducible example (Rust test, Python snippet, or input payload).
- Observed impact (out-of-bounds memory access, UB, panic/DoS, VRAM bounds issue, or numerical/integrity violation).

### Response Process

- **Acknowledgment:** Within 72 hours of receipt.
- **Triage & Assessment:** Within 7 days, including severity classification and confirmation of reproduction.
- **Remediation & Disclosure:** A fix and regression test will be prepared privately and released in a patch version (`0.2.x`), followed by coordinated public disclosure via a GitHub Security Advisory.

## Scope & Hardening Notes

- Core Rust routines with `unsafe` SIMD, pointer, or FFI blocks enforce runtime length/alignment/bounds assertions prior to entering `unsafe` regions.
- All 12 Slang AOT compute kernel sets under `shaders/slang/*.slang` (compiled to SPIR-V 1.3 `shaders/*.spv`, CUDA PTX `shaders/ptx/*.ptx`, and NVRTC fallback `shaders/ptx/*.kernel.cu`) are continuously checked in CI, with SPIR-V binaries validated using `spirv-val --target-env vulkan1.1`.
- Reports concerning third-party optional dependencies (`ash`, `pyo3`, `serde`, `bytemuck`) should be coordinated with upstream maintainers when applicable.
