# Security Policy

## Supported Versions

`goldsrc-gym` is currently in active Early Alpha (`v0.1.x` & rolling `main`):

| Version | Supported |
| :--- | :--- |
| `v0.1.x` (`v0.1.1` & `main`) | Yes |

## Security Scope

We treat vulnerabilities in the following boundaries as security-relevant:

- **Shared-Memory & Localhost RPC Harness (`protocol/`, `src/goldsrc_gym/protocol/`):** Buffer overreads/overwrites, integer overflows in `QaShmSlot` header fields, shared-memory name traversal, or non-loopback command exposure (RPC servers must bind strictly to `127.0.0.1` by default).
- **Video & Trajectory Ingestion (`src/goldsrc_gym/video_priors/`, `src/goldsrc_gym/oracle/`):** Arbitrary code execution, unsafe deserialization (never use `pickle` / `torch.load(..., weights_only=False)` on untrusted files; use safe `.npz` with `allow_pickle=False` or `safetensors`), or path traversal (`..`) when reading local video caches or repro bundles.
- **CLI Argument & Shell Handling (`src/goldsrc_gym/cli.py`):** Shell injection when invoking external binaries (`goldsrc_reborn`, `ffmpeg`) — always pass argument lists with `shell=False`.

## Reporting a Vulnerability

Please **do not open a public GitHub Issue** for undisclosed security vulnerabilities. Report them privately via [**GitHub Security Advisories**](https://github.com/Orstkhoy/goldsrc-gym/security/advisories/new) with reproduction steps (using clean-room synthetic inputs only — never attach copyrighted game files).
