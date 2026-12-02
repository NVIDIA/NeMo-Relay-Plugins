# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
import json

import pytest
import tomli_w

from scripts.catalog import PLATFORMS, affects, changed_paths, discover, select, tag_plugin
from scripts.plugins import expand, make_plan

NAME = "response-cache-plugin"


def rewrite(root, mutate):
    manifests = discover(root)
    manifest = deepcopy(manifests[NAME])
    mutate(manifest)
    (root / "plugins" / NAME / "release.toml").write_text(tomli_w.dumps(manifest))


def test_catalog_has_21_targets(catalog):
    manifests = discover(catalog)
    assert sum(len(m["platforms"]) for m in manifests.values()) == 21
    assert set(manifests) == {
        "switchyard-plugin",
        "nemo-guardrails-plugin",
        "response-cache-plugin",
    }


def test_declared_platform_subset_is_preserved(catalog):
    platforms = ["linux-x86_64", "linux-arm64", "windows-x86_64", "macos-arm64"]
    rewrite(catalog, lambda m: m.update(platforms=platforms))
    assert discover(catalog)[NAME]["platforms"] == platforms


def test_omitted_platforms_defaults_to_all(catalog):
    rewrite(catalog, lambda m: m.pop("platforms"))
    assert discover(catalog)[NAME]["platforms"] == list(PLATFORMS)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.update(platforms=[]),
        lambda m: m.update(platforms=["linux-fake"]),
        lambda m: m.update(platforms=["linux-arm64", "linux-arm64"]),
        lambda m: m.update(name="other"),
        lambda m: m.update(version="v1.0.0"),
        lambda m: m.update(version="1.0.0-01"),
        lambda m: m.update(type="unknown"),
        lambda m: m["source"].update(path="../.."),
        lambda m: m["source"].update(
            location="remote", repository="https://github.com/a/b", ref="main"
        ),
        lambda m: m["relay"].update(tag="0.8.4", sha="a" * 40),
        lambda m: m["artifacts"].update(bundle="/tmp/escape"),
        lambda m: m.update(unknown="typo"),
    ],
)
def test_invalid_manifests(catalog, mutate):
    rewrite(catalog, mutate)
    with pytest.raises(ValueError):
        discover(catalog)


def test_remote_selector_has_committed_sha(catalog):
    m = discover(catalog)["switchyard-plugin"]
    assert m["source"]["ref"] == "release/0.4"
    assert len(m["source"]["sha"]) == 40


def test_hyphenated_tags_and_prereleases(catalog):
    rewrite(catalog, lambda m: m.update(version="1.2.3-rc.1+build.4"))
    manifests = discover(catalog)
    assert tag_plugin(NAME + "-1.2.3-rc.1+build.4", manifests)["name"] == NAME
    for tag in ["v1.0.0", "unknown-1.0.0", NAME + "-1.2.3", NAME + "-v1.2.3-rc.1+build.4"]:
        with pytest.raises(ValueError):
            tag_plugin(tag, manifests)


def test_shared_and_local_changes(catalog):
    manifests = discover(catalog)
    assert select(manifests, ["README.md"]) == []
    assert select(manifests, ["tests/test_catalog.py"]) == []
    assert len(select(manifests, ["scripts/new.py"])) == 3
    assert len(select(manifests, ["uv.lock"])) == 3
    assert len(select(manifests, None)) == 3
    assert [m["name"] for m in select(manifests, [f"plugins/{NAME}/README.md"])] == [NAME]
    assert not affects(NAME, [f"plugins/{NAME}-other/code.py"])


def test_git_diff_handles_rename_delete_and_missing_history(repo):
    root, git, commit = repo
    old = f"plugins/{NAME}/source.py"
    first = commit(old)
    git("mv", old, "plugins/nemo-guardrails-plugin/moved.py")
    git("commit", "-qm", "move")
    paths = changed_paths(first, "HEAD", root=root)
    assert set(paths) == {old, "plugins/nemo-guardrails-plugin/moved.py"}
    previous = git("rev-parse", "HEAD")
    git("rm", "plugins/nemo-guardrails-plugin/moved.py")
    git("commit", "-qm", "delete")
    assert changed_paths(previous, "HEAD", root=root) == ["plugins/nemo-guardrails-plugin/moved.py"]
    assert changed_paths("0" * 40, "HEAD", root=root) is None
    assert changed_paths("not-a-commit", "HEAD", root=root) is None


def test_pr_diff_uses_merge_base(repo):
    root, git, commit = repo
    git("checkout", "-qb", "feature")
    head = commit(f"plugins/{NAME}/new.py")
    git("checkout", "main")
    base = commit("scripts/change.py")
    paths = changed_paths(base, head, pull_request=True, root=root)
    assert paths == [f"plugins/{NAME}/new.py"]


def test_test_only_pull_request_has_no_plugin_build_plan(repo, monkeypatch):
    root, git, commit = repo
    base = git("rev-parse", "HEAD")
    head = commit("tests/test_new_case.py")
    event = {
        "pull_request": {
            "base": {"sha": base},
            "head": {"sha": head},
        }
    }
    monkeypatch.setattr(
        "scripts.plugins.resolve_tag",
        lambda *args: pytest.fail("test-only changes must not resolve plugin tags"),
    )
    monkeypatch.setattr(
        "scripts.plugins.resolve_host",
        lambda *args: pytest.fail("test-only changes must not resolve Relay hosts"),
    )

    plan = make_plan(discover(root), event, "pull_request", "refs/pull/1/merge", head, None, root)
    assert plan["matrix"]["include"] == []
    assert plan["hosts"] == {}


def pinned_tags(manifests):
    """Resolve every remote source tag to the commit its manifest pins."""
    pins = {
        m["source"]["repository"].removeprefix("https://github.com/"): m["source"]["sha"]
        for m in manifests.values()
        if m["source"]["location"] == "remote"
    }
    return lambda tag, github, repository: pins[repository]


def test_plan_resolves_host_once_and_isolates_tag(catalog, monkeypatch):
    calls = []
    monkeypatch.setattr("scripts.plugins.resolve_tag", pinned_tags(discover(catalog)))
    monkeypatch.setattr(
        "scripts.plugins.resolve_host",
        lambda selector, github: calls.append(selector) or {"sha": "a" * 40},
    )
    manifests = discover(catalog)
    for manifest in manifests.values():
        manifest["relay"] = {}
    plan = make_plan(manifests, {}, "push", "refs/heads/main", "a" * 40, None, catalog)
    assert len(plan["matrix"]["include"]) == 21
    assert len(calls) == 1
    plan = make_plan(
        manifests,
        {},
        "push",
        f"refs/tags/{NAME}-{manifests[NAME]['version']}",
        "a" * 40,
        None,
        catalog,
    )
    assert len(plan["matrix"]["include"]) == 7
    assert set(plan["hosts"]) == {NAME}
    with pytest.raises(ValueError):
        make_plan(manifests, {}, "push", "refs/tags/nope", "a" * 40, None, catalog)


def test_plan_resolves_shared_override_and_default_host_separately(catalog, monkeypatch):
    calls = []
    monkeypatch.setattr("scripts.plugins.resolve_tag", pinned_tags(discover(catalog)))

    def resolve(selector, github):
        calls.append(selector)
        return {"sha": selector.get("sha", "a" * 40)}

    monkeypatch.setattr("scripts.plugins.resolve_host", resolve)
    manifests = discover(catalog)
    for index, manifest in enumerate(manifests.values()):
        manifest["relay"] = {"sha": "b" * 40} if index < 2 else {}
    plan = make_plan(manifests, {}, "push", "refs/heads/main", "a" * 40, None, catalog)
    assert calls == [{"sha": "b" * 40}, {}]
    for name, manifest in manifests.items():
        assert plan["hosts"][name]["sha"] == manifest["relay"].get("sha", "a" * 40)


def test_plan_rejects_source_tag_sha_mismatch(catalog, monkeypatch):
    manifest = discover(catalog)["switchyard-plugin"]
    manifest["source"]["ref"] = "refs/tags/v0.3.0"
    resolved = "a" * 40
    pinned = manifest["source"]["sha"]
    calls = []

    def resolve_tag(tag, github, repository):
        calls.append((tag, repository))
        return resolved

    monkeypatch.setattr("scripts.plugins.resolve_tag", resolve_tag)
    monkeypatch.setattr("scripts.plugins.resolve_host", lambda *args: {"sha": "b" * 40})

    with pytest.raises(ValueError) as error:
        make_plan(
            {"switchyard-plugin": manifest},
            {},
            "push",
            "refs/heads/main",
            "c" * 40,
            None,
            catalog,
        )
    assert resolved in str(error.value)
    assert pinned in str(error.value)
    assert calls == [("v0.3.0", "NVIDIA-NeMo/Switchyard")]


def test_plan_skips_source_sha_validation_for_branch_refs(catalog, monkeypatch):
    manifest = discover(catalog)["switchyard-plugin"]
    manifest["source"]["ref"] = "main"
    monkeypatch.setattr(
        "scripts.plugins.resolve_tag",
        lambda *args: pytest.fail("branch refs must not be resolved as tags"),
    )
    monkeypatch.setattr("scripts.plugins.resolve_host", lambda *args: {"sha": "a" * 40})

    plan = make_plan(
        {"switchyard-plugin": manifest},
        {},
        "push",
        "refs/heads/main",
        "b" * 40,
        None,
        catalog,
    )
    assert plan["matrix"]["include"]


def test_commands_are_argument_arrays():
    assert expand(
        ["${PYTHON}", "${PLUGIN_DIR}/tasks.py", "$(echo unsafe)"],
        {"PYTHON": "python", "PLUGIN_DIR": "/has spaces"},
    ) == ["python", "/has spaces/tasks.py", "$(echo unsafe)"]
    with pytest.raises(ValueError):
        expand(["${MISSING}"], {})


def test_rust_linux_plan_uses_matching_compatibility_images(catalog, monkeypatch):
    from scripts.catalog import LINUX_IMAGES

    manifests = discover(catalog)
    monkeypatch.setattr("scripts.plugins.resolve_tag", pinned_tags(manifests))
    monkeypatch.setattr("scripts.plugins.resolve_host", lambda *args: {"sha": "a" * 40})
    plan = make_plan(manifests, {}, "push", "refs/heads/main", "a" * 40, None, catalog)
    for row in plan["matrix"]["include"]:
        expected = LINUX_IMAGES.get(row["platform"], "") if row["rust"] else ""
        assert row["build_image"] == expected
        if expected:
            assert "@sha256:" in expected
            assert ("musllinux" in expected) == ("musl" in row["target"])


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_local_platform_distinguishes_musl(arch, monkeypatch):
    from scripts.plugins import local_platform

    monkeypatch.setattr("scripts.plugins.machine.system", lambda: "Linux")
    monkeypatch.setattr("scripts.plugins.machine.machine", lambda: arch)
    monkeypatch.setattr(
        "scripts.plugins.sysconfig.get_config_var", lambda key: f"{arch}-linux-musl"
    )
    assert local_platform() == ("linux-musl-arm64" if arch == "aarch64" else "linux-musl-x86_64")


def test_schema_is_valid(catalog):
    from jsonschema import Draft202012Validator

    Draft202012Validator.check_schema(
        json.loads((catalog / "schemas/release.schema.json").read_text())
    )


def test_initial_lockfiles_are_not_ignored():
    import subprocess
    from scripts.catalog import ROOT

    for name, manifest in discover().items():
        if manifest["source"]["location"] != "in-tree" or not manifest["toolchains"].get("rust"):
            continue
        path = ROOT / "plugins" / name / manifest["source"]["path"] / "Cargo.lock"
        assert path.is_file()
        result = subprocess.run(["git", "check-ignore", str(path)], cwd=ROOT, capture_output=True)
        assert result.returncode == 1


def test_pipeline_rejects_non_native_or_undeclared_targets(catalog, monkeypatch):
    from scripts.plugins import run_plugin

    monkeypatch.setattr("scripts.plugins.local_platform", lambda: "macos-arm64")
    with pytest.raises(ValueError, match="natively"):
        run_plugin(discover(catalog)[NAME], "windows-arm64", {}, "a" * 40)
