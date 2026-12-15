# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify this plugin's behavior using its installed distribution and a local provider."""

import os
import sys
from pathlib import Path
from urllib.error import HTTPError

sys.path.insert(0, os.environ["REPO_DIR"])
from scripts.smoke import installed_gateway, json_http_fixture, post_json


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
    with json_http_fixture(response) as provider:
        upstream = provider.url + "/v1"
        config = {
            "switchyard_config": {
                "schema_version": 1,
                "llm_clients": {"primary": {"format": "openai_chat", "base_url": upstream}},
                "targets": {"default": {"id": "example/model", "llm_client": "primary"}},
                "routes": {
                    "default": {
                        "id": "switchyard/default",
                        "type": "passthrough",
                        "target": "default",
                    }
                },
            }
        }
        with installed_gateway(
            bundle,
            relay,
            config,
            gateway_args=("--openai-base-url", upstream),
            approve_artifact=True,
        ) as gateway:
            body = post_json(
                gateway + "/v1/chat/completions",
                {"model": "switchyard/default", "messages": [{"role": "user", "content": "test"}]},
            )
            if (
                body["choices"][0]["message"]["content"] != "bundle-smoke-ok"
                or len(provider.calls) != 1
            ):
                raise AssertionError("managed request did not reach the fixture exactly once")
            if provider.calls[0][0]["model"] != "example/model":
                raise AssertionError("Switchyard did not resolve the configured route")

            body = post_json(
                gateway + "/v1/chat/completions",
                {"model": "unmanaged-model", "messages": [{"role": "user", "content": "test"}]},
            )
            if body["choices"][0]["message"]["content"] != "bundle-smoke-ok":
                raise AssertionError("unmanaged request did not return the fixture response")
            if len(provider.calls) != 2 or provider.calls[-1][0]["model"] != "unmanaged-model":
                raise AssertionError("Switchyard did not delegate the unmanaged request")

            provider.status = 401
            provider.response = {"error": {"message": "private-provider-error"}}
            for model in ("switchyard/default", "unmanaged-model"):
                try:
                    post_json(
                        gateway + "/v1/chat/completions",
                        {"model": model, "messages": [{"role": "user", "content": "test"}]},
                    )
                except RuntimeError as error:
                    if not isinstance(error.__cause__, HTTPError) or error.__cause__.code != 401:
                        raise AssertionError("upstream HTTP status was lost") from error
                    if model == "switchyard/default" and "private-provider-error" in str(error):
                        raise AssertionError("managed error exposed the provider body") from error
                else:
                    raise AssertionError("upstream failure returned a successful response")


if __name__ == "__main__":
    smoke(Path(os.environ["BUNDLE_DIR"]), Path(os.environ["RELAY_BIN"]))
