<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Releasing one plugin

Release one plugin at a time. Each release has one Git tag and one draft GitHub Release. The repository has no shared version or command to tag several plugins at once.

## Prepare

1. Update the plugin’s version in `release.toml`. Use a SemVer version, such as `0.1.0`, without a leading `v`. Update the Python or Rust package version too, if needed. A remote plugin’s release version here can differ from its source project’s version.
2. Update package lockfiles and the remote source commit (`source.sha`) as needed. Check that the runtime manifest lists the correct supported Relay versions. Update the [attribution files](scripts/licensing/README.md) when packages or sources change.
3. Merge the change after all required checks pass on every supported platform. Tests use the latest stable Relay release by default. A `[relay]` tag or SHA setting changes only that test host.
4. Check out the merged commit you want to release, with full Git history. Then check and push one tag:

```sh
uv run --locked python -m scripts.plugins validate-tag response-cache-plugin-1.0.0-rc.1
git tag response-cache-plugin-1.0.0-rc.1
git push origin refs/tags/response-cache-plugin-1.0.0-rc.1
```

The tag must match a plugin name and the exact version in its manifest at that commit. CI checks every tag and fails if the tag is invalid. It builds the named plugin on every supported platform.

## Review and publish

After all platform builds and installed-bundle tests pass, CI signs the runtime
files with Ed25519. It puts the detached signatures inside the archives and lists
their paths in `relay-plugin.toml`. It then updates the archive checksums and
checks each signature against the configured public key before creating a draft.
The draft includes the following files and notes.

- One installable archive per platform: `.tar.gz` for Linux/macOS or `.zip` for Windows.
- A `.sha256` file with a checksum for each archive. Use it to check that the downloaded file has not changed.
- A `.json` file that records the source and repository commits, tested Relay commit, tool versions, platform, file hash, and test result. Rust Linux metadata also records the pinned build image and Rust target.

The draft release check requires the matching compatibility image and target
for every Rust Linux bundle. Native musl bundles must also record a test with a
dynamically linked musl Relay host.
- Release notes that list PRs affecting this plugin. Remote plugins also link to their source commit and upstream documentation.

CI looks back through the tagged commit’s history to find the closest published release tag for the same plugin. It lists merged PRs added since that release. For the first release, it looks through all earlier repository history.

Notes include only PRs that changed the plugin or shared build files. They leave out unrelated PRs and direct commits with no merged PR. If GitHub cannot return the full list of changed files, release creation fails.

Local bundles are marked if the checkout has uncommitted changes or uses a local Relay executable. You can use these bundles for tests, but the release script rejects them. Release files must come from a clean checkout and a checked test host.

Review the files and notes, then publish the draft yourself in GitHub. CI never publishes it. Wait for the workflow to finish before editing or publishing the draft.

## Install a bundle

Get the [NVIDIA release signing public key](keys/release-signing.pub) from a
Git revision you trust. A public key lets Relay check who signed the runtime
file. Add it to your Relay `plugins.toml`, and replace the example key and
plugin ID with the values for your release.

```toml
[plugins.policy.overrides."nvidia.response_cache"]
attestation = "signature_required"
trusted_public_keys = ["ed25519:<publisher-public-key-in-base64>"]
```

Check the archive's checksum and extract it to a folder you plan to keep.
Verify the signature and add the plugin using the extracted manifest.

```sh
nemo-relay plugins validate ./response-cache-plugin/relay-plugin.toml
nemo-relay plugins add --user ./response-cache-plugin/relay-plugin.toml
```

The plugin starts disabled. Set its options before you enable it. Switchyard
needs a deployment configuration. NeMo Guardrails needs the address of a running
NeMo Guardrails service. For older unsigned releases, see the
[Relay discoverable plugin guide](https://github.com/NVIDIA/NeMo-Relay/blob/main/docs/configure-plugins/discoverable-plugins.mdx).

## Failure and retry

The workflow fails if a build or runtime test fails, a release file is missing,
a signature cannot be created or verified, or release notes cannot be completed.
A failed upload may leave a partial draft. Fix the cause, then rerun the failed
workflow to complete the draft.

Each draft has a marker with the plugin name, version, and tag commit. On a retry, CI only updates a draft with a matching marker. It then checks that all release files were uploaded.

CI refuses to change published releases or drafts it did not create. It also rejects tags that moved to another commit and drafts with a different commit marker. Keep the marker so retries can check the draft.

To fix a published release, create a new plugin version and tag. Save remote source SHAs in the manifest; a retry never switches to newer source code.

The default test host may change if Relay publishes a new stable release between runs. Each run records the exact host commit in the release files. Set a Relay tag or SHA in the manifest if you need the same host on every run.

## Repository setup

Allow the actions listed in `.github/workflows/plugins.yml` and all five configured GitHub runner types. Linux Rust jobs also need Docker
access to the pinned manylinux2014 and musllinux 1.2 images. The release job needs `contents: write` and `pull-requests: read`. This repository’s action policy allows the GitHub-owned actions used here.

In branch protection settings, require **Plugin checks**. Maintainers manage these settings and publish releases. Running the local build and test commands does not create tags or releases.

Set the Actions secret `RELAY_PLUGIN_SIGNING_PRIVATE_KEY` to the approved
Ed25519 private key in unencrypted PEM format. It must match
[`keys/release-signing.pub`](keys/release-signing.pub) at the release tag.
The signing step uses OpenSSL on the Linux release runner. The private key is
available only to that step. The draft step reads the checked-in public key
to verify every bundle.

To rotate the key, have operators add the new public key to their Relay trust
settings alongside the old key. Then update the public key file through a
reviewed change and update the Actions secret before building a new release.
Keep the old public key in operator trust settings while they use bundles
signed with it.
