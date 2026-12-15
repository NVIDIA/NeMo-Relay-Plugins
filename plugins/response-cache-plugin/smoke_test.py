# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify installed caching and rejection of unknown settings at startup."""

import os
import sys
import tomllib
from pathlib import Path

import tomli_w

sys.path.insert(0, os.environ["REPO_DIR"])
from scripts.smoke import RelayCli, installed_relay_gateway, json_http_fixture, post_json


def smoke(bundle: Path, relay: Path):
    response = {
        "id": "smoke",
        "object": "chat.completion",
        "created": 1,
        "model": "fixture-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "bundle-smoke-ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    request = {
        "model": "smoke-model",
        "temperature": 0,
        "messages": [{"role": "user", "content": "cache me"}],
    }
    with json_http_fixture(response) as provider:
        upstream = provider.url + "/v1"
        config = {"namespace": "bundle-smoke"}
        with installed_relay_gateway(
            bundle,
            relay,
            config,
            gateway_args=("--openai-base-url", upstream),
            approve_artifact=True,
        ) as gateway:
            for _ in range(2):
                body = post_json(gateway.url + "/v1/chat/completions", request)
                if body["choices"][0]["message"]["content"] != "bundle-smoke-ok":
                    raise AssertionError("gateway did not return the fixture response")
            if len(provider.calls) != 1:
                raise AssertionError(
                    f"the repeated request reached the provider {len(provider.calls)} times"
                )
            rejects_unknown_settings(gateway.cli)


def rejects_unknown_settings(cli: RelayCli):
    """Start the installed bundle with the settings from RELAY-1399."""
    plugins_path = Path(cli.command[cli.command.index("--plugin-config-path") + 1])
    original = plugins_path.read_text(encoding="utf-8")
    try:
        for extra in [
            {"bogus_key": 1, "ttl_seconds": 1},
            {"backend": {"config": {"bogus_key": 1}}},
        ]:
            document = tomllib.loads(original)
            document["plugins"]["dynamic"][0]["config"].update(extra)
            plugins_path.write_text(tomli_w.dumps(document), encoding="utf-8")
            result = cli.run("--bind", "127.0.0.1:0", timeout=60)
            output = result.stdout + result.stderr
            if result.returncode == 0 or "bogus_key" not in output:
                raise AssertionError("unknown setting did not block gateway startup: " + output)
    finally:
        plugins_path.write_text(original, encoding="utf-8")


if __name__ == "__main__":
    smoke(Path(os.environ["BUNDLE_DIR"]), Path(os.environ["RELAY_BIN"]))
