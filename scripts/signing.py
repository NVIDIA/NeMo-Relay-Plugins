# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sign and verify the runtime files in tested release bundles."""

import base64
import json
import subprocess
import tempfile
from pathlib import Path

import tomli_w

from scripts.bundles import (
    archive_name,
    create_archive,
    extract_archive,
    sha256,
    verify_assets,
    verify_bundle,
)
from scripts.catalog import inside

# Ed25519 SubjectPublicKeyInfo header, followed by the 32-byte raw public key.
ED25519_SPKI = bytes.fromhex("302a300506032b6570032100")


def decode_ed25519(value: str, size: int, label: str) -> bytes:
    try:
        if value.startswith("ed25519:"):
            raw = base64.b64decode(value.removeprefix("ed25519:"), validate=True)
            if len(raw) == size:
                return raw
    except ValueError:
        pass
    raise ValueError(f"{label} must use ed25519: followed by the base64 encoding of {size} bytes")


def openssl(*args, data: bytes = b"") -> subprocess.CompletedProcess:
    return subprocess.run(["openssl", *args], input=data, capture_output=True)


def runtime_files(bundle: Path, release: dict):
    manifest_path = inside(bundle, release["artifacts"]["manifest"])
    manifest = verify_bundle(bundle, release["artifacts"]["manifest"], release["type"])
    integrity = manifest["integrity"]
    files = [
        (manifest["source"]["artifact"], integrity),
        *integrity.get("dependencies", {}).items(),
    ]
    artifacts = [(inside(manifest_path.parent, path), evidence) for path, evidence in files]
    for artifact, evidence in artifacts:
        if evidence["sha256"] != "sha256:" + sha256(artifact):
            raise ValueError(f"runtime artifact digest mismatch: {artifact.name}")
    return manifest_path, manifest, artifacts


def sign_assets(
    release: dict, assets: Path, output: Path, commit: str, private_key: str, public_key: str
) -> None:
    """Repack verified CI assets in a separate directory and refresh their checksums."""
    if not private_key:
        raise ValueError("RELAY_PLUGIN_SIGNING_PRIVATE_KEY is required")
    expected_key = ED25519_SPKI + decode_ed25519(public_key, 32, "RELAY_PLUGIN_SIGNING_PUBLIC_KEY")
    key = private_key.encode()
    derived = openssl("pkey", "-pubout", "-outform", "DER", data=key)
    if derived.returncode or derived.stdout != expected_key:
        raise ValueError(
            "release signing key must be an Ed25519 key matching the configured public key"
        )

    verify_assets(release, assets, commit)
    if output.exists():
        raise ValueError("signed asset output directory already exists")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sign-release-") as temporary:
        work = Path(temporary)
        signed = work / "signed"
        signed.mkdir()
        for platform in release["platforms"]:
            name = archive_name(release, platform)
            bundle = extract_archive(assets / name, work / platform)
            manifest_path, manifest, artifacts = runtime_files(bundle, release)
            for artifact, evidence in artifacts:
                result = openssl(
                    "pkeyutl",
                    "-sign",
                    "-rawin",
                    "-inkey",
                    "/dev/stdin",
                    "-in",
                    str(artifact),
                    data=key,
                )
                if result.returncode or len(result.stdout) != 64:
                    raise ValueError(f"could not sign runtime artifact: {artifact.name}")
                signature = artifact.with_name(artifact.name + ".sig")
                with signature.open("x", encoding="ascii") as stream:
                    stream.write(
                        "ed25519:" + base64.b64encode(result.stdout).decode("ascii") + "\n"
                    )
                evidence["signature"] = signature.relative_to(manifest_path.parent).as_posix()
            manifest_path.write_text(tomli_w.dumps(manifest), encoding="utf-8")
            archive = signed / name
            create_archive(bundle, archive, bundle.name)
            digest = sha256(archive)
            metadata = json.loads((assets / (name + ".json")).read_text(encoding="utf-8"))
            metadata["sha256"] = digest
            (signed / (name + ".json")).write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
            (signed / (name + ".sha256")).write_text(f"{digest}  {name}\n", encoding="utf-8")
        signed.rename(output)


def verify_signed_assets(release: dict, assets: Path, commit: str, public_key: str) -> list[Path]:
    """Require a valid signature from the configured release key for every runtime file."""
    files = verify_assets(release, assets, commit)
    key = ED25519_SPKI + decode_ed25519(public_key, 32, "RELAY_PLUGIN_SIGNING_PUBLIC_KEY")
    with tempfile.TemporaryDirectory(prefix="verify-release-") as temporary:
        work = Path(temporary)
        public = work / "public.der"
        public.write_bytes(key)
        signature = work / "signature"
        for platform in release["platforms"]:
            name = archive_name(release, platform)
            bundle = extract_archive(assets / name, work / platform)
            manifest_path, _, artifacts = runtime_files(bundle, release)
            for artifact, evidence in artifacts:
                if not evidence.get("signature"):
                    raise ValueError(f"missing release signature for {name}: {artifact.name}")
                encoded = inside(manifest_path.parent, evidence["signature"]).read_text(
                    encoding="ascii"
                )
                signature.write_bytes(decode_ed25519(encoded.strip(), 64, "release signature"))
                result = openssl(
                    "pkeyutl",
                    "-verify",
                    "-rawin",
                    "-pubin",
                    "-inkey",
                    str(public),
                    "-keyform",
                    "DER",
                    "-in",
                    str(artifact),
                    "-sigfile",
                    str(signature),
                )
                if result.returncode:
                    raise ValueError(f"invalid release signature for {name}: {artifact.name}")
    return files
