<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NeMo Relay Plugins

This repository builds and releases plugins for
[NVIDIA NeMo Relay](https://github.com/NVIDIA/NeMo-Relay). Each folder under
`plugins/` is an independent plugin with its own version, supported platforms,
dependencies, tests, and release artifacts.

This project is currently not accepting contributions.

## Plugins

| Plugin | What it does | How Relay loads it | Relay plugin ID | License |
| --- | --- | --- | --- | --- |
| [Switchyard](plugins/switchyard-plugin) | Routes supported model requests through a Switchyard deployment. | Loads a Rust shared library into the Relay process. | `nvidia.switchyard` | Apache License 2.0 |
| [NeMo Guardrails](plugins/nemo-guardrails-plugin) | Checks tool calls with a NeMo Guardrails service before they run. | Loads a Rust shared library into the Relay process. | `nvidia.nemo_guardrails` | Apache License 2.0 |
| [Response cache](plugins/response-cache-plugin) | Saves LLM answers and selected tool results, and replays them for repeated requests. | Loads a Rust shared library into the Relay process. | `nvidia.response_cache` | Apache License 2.0 |

A **native plugin** is a library loaded into Relay itself. All plugins in this
repository support the seven platforms listed below.

- `linux-x86_64`
- `linux-arm64`
- `linux-musl-x86_64`
- `linux-musl-arm64`
- `windows-x86_64`
- `windows-arm64`
- `macos-arm64`

Linux uses one of two C runtime libraries: **glibc** or **musl**. Choose the
`linux-musl-*` archive for musl systems such as Alpine Linux. Choose the
`linux-*` archive without `musl` for glibc systems. For native plugins, the
archive must also match the C runtime used by the Relay executable.

CI builds and tests Rust Linux bundles in the same pinned images as the Relay
CLI. The glibc builds use manylinux2014, which supports glibc 2.17 and newer.
The musl builds use musllinux 1.2. Each image runs the plugin tests and installs
and smoke tests the packaged bundle. Native musl plugins require a Relay host
linked dynamically to musl so it can load shared libraries. CI builds this test
host from the resolved Relay commit instead of using a static musl release CLI.

Native glibc libraries stay mapped in memory until Relay exits. This prevents
Rust thread-local cleanup from calling unloaded code on glibc 2.17. Relay still
shuts down the plugin and removes its callbacks when it closes the plugin.

## Install and enable a plugin

Configure Relay with the publisher's public signing key. See the
[release guide](RELEASE.md#install-a-bundle). Then extract the archive to a
permanent folder and register its runtime manifest:

```sh
nemo-relay plugins validate ./<bundle>/relay-plugin.toml
nemo-relay plugins add --user ./<bundle>/relay-plugin.toml
nemo-relay plugins enable <plugin-id>
```

Every supplied manifest sets `enabled = false`, so registering a plugin does
not activate it. Configure the plugin and Relay's trust policy before enabling
it. Native plugins run inside Relay and should only be loaded from a trusted
bundle. Switchyard also requires a deployment configuration, and NeMo
Guardrails requires the address of its service. See the plugin's README and
the [release guide](RELEASE.md) for the exact setup.

## Distributed artifacts

Each plugin release contains one platform-specific archive: `.tar.gz` on Linux
and macOS, or `.zip` on Windows. Its name is
`<name>-<version>-<platform>.<format>`. Every archive has two sidecar files:

- `.sha256` records the archive checksum.
- `.json` records the source commit, tested Relay commit, tool versions,
  platform, archive hash, and verification result.

Every archive contains a completed `relay-plugin.toml`, the runtime artifact,
`config.schema.json`, license notices, and generated dependency attributions.
The runtime artifact depends on the plugin:

| Plugin | Runtime and additional bundle contents |
| --- | --- |
| Switchyard | Platform shared library and Switchyard third-party notices. |
| NeMo Guardrails | Platform shared library and NeMo Guardrails third-party notices. |
| Response cache | Platform shared library. |

Signed release archives contain an Ed25519 signature file for the runtime
artifact. The runtime manifest lists the checksum and the path to the
signature. Relay checks the checksum and verifies the signature against a
trusted public key before loading the plugin. Older releases and local test
bundles may have checksums only.

## Local development

Install Git, Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and the
[GitHub CLI](https://cli.github.com/). Rust plugins also require the Rust
version in their `release.toml` and `cargo-about`.
The release signing tests use OpenSSL 3 or newer.

From the repository root:

```sh
uv sync --locked --group test
rustup toolchain install 1.96.1 --profile minimal --component rustfmt
cargo +1.96.1 install cargo-about --version 0.9.1 --locked --features cli
uv run --locked --group test pre-commit install
uv run --locked --group test pre-commit run --all-files
uv run --locked --group test pytest
uv run --locked python -m scripts.plugins validate
uv run --locked python -m scripts.plugins list
uv run --locked python -m scripts.plugins run response-cache-plugin
```

The `run` command builds and tests one plugin in release mode, creates its
bundle, installs the extracted bundle, and performs a smoke test. Results go to
`dist/<name>/<platform>/`; downloads and build caches go to `.cache/`. It can
only test the current machine's platform.

Before pushing a plugin change, run:

```sh
uv run --locked python -m scripts.plugins run <name>
```

## Plugin manifests and releases

`plugins/<name>/release.toml` tells this repository how to obtain, build, test,
package, and release a plugin. The bundled `relay-plugin.toml` tells Relay how
to validate and load it. See [the release schema](schemas/release.schema.json)
for all manifest fields and [package sources](docs/package-sources.md) for
published Python wheels and Rust crates.

Source, package locks, build commands, smoke tests, and output names belong in
the plugin's folder. Shared scripts must not choose behavior from a plugin name.
Rust builds and tests must use release mode, and every declared platform must
be tested.

See [RELEASE.md](RELEASE.md) to publish one plugin, [SECURITY.md](SECURITY.md)
to report a security issue, and [the licensing guide](scripts/licensing/README.md)
when dependencies or remote sources change. Source code uses the
[Apache-2.0 license](LICENSE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
links to dependency license information.
