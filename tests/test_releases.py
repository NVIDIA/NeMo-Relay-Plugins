# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import base64
import json
import subprocess

import pytest

from scripts.bundles import archive_name, create_archive, extract_archive, sha256
from scripts.catalog import discover
from scripts.releases import predecessor, publish_draft, release_notes
from scripts.signing import sign_assets
from test_bundles import assets_for

NAME = "response-cache-plugin"


@pytest.fixture(scope="module")
def signing_keys():
    private = subprocess.check_output(["openssl", "genpkey", "-algorithm", "ED25519"])
    public_der = subprocess.run(
        ["openssl", "pkey", "-pubout", "-outform", "DER"],
        input=private,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    return private.decode(), "ed25519:" + base64.b64encode(public_der[-32:]).decode()


@pytest.fixture
def signed_assets(tmp_path, signing_keys):
    private, public = signing_keys

    def prepare(manifest, head):
        unsigned = tmp_path / "unsigned"
        output = tmp_path / "signed"
        assets_for(manifest, unsigned, head)
        sign_assets(manifest, unsigned, output, head, private, public)
        return output, public

    return prepare


class FakeGitHub:
    def __init__(self, commit, prs=None, releases=None):
        self.commit = commit
        self.prs = prs or []
        self.releases = releases or []
        self.mutations = []
        self.uploads = []

    def api(self, path, method="GET", body=None):
        if method in ("POST", "PATCH"):
            self.mutations.append((method, body))
            release = {"id": 42, **body}
            self.releases = [release]
            return release
        if "/commits/" in path or "/git/ref/tags/" in path:
            return {"sha": self.commit, "object": {"type": "commit", "sha": self.commit}}
        if "/pulls/" in path:
            number = int(path.rsplit("/", 1)[1])
            return {
                "changed_files": len(next(p for p in self.prs if p["number"] == number)["files"])
            }
        return self.releases[0]

    def pages(self, path):
        if path.endswith("/releases"):
            return iter(self.releases)
        if path.endswith("/assets"):
            return iter({"name": p.name, "size": p.stat().st_size} for p in self.uploads)
        if "/commits/" in path:
            commit = path.split("/commits/")[1].split("/")[0]
            return iter(p for p in self.prs if p["merge_commit_sha"] == commit)
        number = int(path.split("/pulls/")[1].split("/")[0])
        return iter(next(p for p in self.prs if p["number"] == number)["files"])

    def upload(self, repository, tag, files):
        self.uploads = files


def pr(number, sha, path):
    return {
        "number": number,
        "merge_commit_sha": sha,
        "merged_at": "2026-09-10",
        "title": f"Change {number}",
        "user": {"login": f"user{number}"},
        "html_url": f"https://github.com/a/b/pull/{number}",
        "files": [{"filename": path}],
    }


def test_notes_filter_plugin_shared_and_unrelated_changes(repo):
    root, git, commit = repo
    manifest = discover(root)[NAME]
    initial = git("rev-parse", "HEAD")
    git("tag", NAME + "-0.0.1")
    local = commit(f"plugins/{NAME}/code.py")
    other = commit("plugins/nemo-guardrails-plugin/code.rs")
    shared = commit("scripts/build.py")
    docs = commit("README.md")
    releases = [
        {"tag_name": NAME + "-0.0.1", "draft": False},
        {"tag_name": "nemo-guardrails-plugin-1.0.0", "draft": False},
    ]
    api = FakeGitHub(
        docs,
        [
            pr(1, initial, f"plugins/{NAME}/old.py"),
            pr(2, local, f"plugins/{NAME}/code.py"),
            pr(3, other, "plugins/nemo-guardrails-plugin/code.rs"),
            pr(4, shared, "scripts/build.py"),
            pr(5, docs, "README.md"),
        ],
    )
    notes = release_notes(
        manifest, f"{manifest['name']}-{manifest['version']}", docs, "a/b", api, releases, root
    )
    assert "Change 2" in notes and "Change 4" in notes
    assert all(f"Change {i}" not in notes for i in [1, 3, 5])
    assert "@user3" not in notes
    assert "/compare/" not in notes


def test_first_remote_release_links_upstream(repo):
    root, git, commit = repo
    manifest = discover(root)["switchyard-plugin"]
    head = commit("README.md")
    notes = release_notes(
        manifest,
        f"{manifest['name']}-{manifest['version']}",
        head,
        "a/b",
        FakeGitHub(head),
        [],
        root,
    )
    assert "First release" in notes
    assert manifest["source"]["sha"] in notes
    assert "upstream release documentation" in notes


def test_predecessor_ignores_drafts_unrelated_and_nonancestors(repo):
    root, git, commit = repo
    manifest = discover(root)[NAME]
    git("tag", NAME + "-0.0.1")
    git("checkout", "-qb", "other")
    commit("unrelated.md")
    git("tag", NAME + "-0.0.9")
    git("checkout", "main")
    commit("README.md")
    git("tag", NAME + "-0.0.2")
    head = commit("RELEASE.md")
    releases = [
        {"tag_name": NAME + "-0.0.1", "draft": False},
        {"tag_name": NAME + "-0.0.9", "draft": False},
        {"tag_name": NAME + "-0.0.2", "draft": True},
    ]
    assert (
        predecessor(manifest, f"{manifest['name']}-{manifest['version']}", head, releases, root)
        == NAME + "-0.0.1"
    )


@pytest.mark.parametrize("strategy", ["merge", "squash", "rebase"])
def test_notes_for_merge_strategies(repo, strategy):
    root, git, commit = repo
    manifest = discover(root)[NAME]
    git("checkout", "-qb", "feature")
    commit(f"plugins/{NAME}/one.py")
    commit(f"plugins/{NAME}/two.py")
    git("checkout", "main")
    if strategy == "merge":
        git("merge", "--no-ff", "feature", "-m", "merge PR")
    elif strategy == "squash":
        git("merge", "--squash", "feature")
        git("commit", "-qm", "squash PR")
    else:
        commit("README.md")
        git("checkout", "feature")
        git("rebase", "main")
        git("checkout", "main")
        git("merge", "--ff-only", "feature")
    head = git("rev-parse", "HEAD")
    api = FakeGitHub(head, [pr(1, head, f"plugins/{NAME}/one.py")])
    notes = release_notes(
        manifest, f"{manifest['name']}-{manifest['version']}", head, "a/b", api, [], root
    )
    assert notes.count("Change 1") == 1


@pytest.mark.parametrize("version", [None, "2.3.4", "2.3.4-rc.5+build.6"])
def test_create_and_retry_draft(repo, signed_assets, version):
    root, git, commit = repo
    manifest = discover(root)[NAME]
    if version is not None:
        manifest["version"] = version
    head = git("rev-parse", "HEAD")
    assets, public = signed_assets(manifest, head)
    api = FakeGitHub(head)
    tag = f"{manifest['name']}-{manifest['version']}"
    publish_draft(manifest, tag, head, "a/b", assets, api, root, public_key=public)
    assert api.mutations[0][0] == "POST"
    assert api.mutations[0][1]["draft"] is True
    assert api.mutations[0][1]["tag_name"] == tag
    assert api.mutations[0][1]["prerelease"] is ("-" in manifest["version"].split("+")[0])
    assert len(api.uploads) == 21
    publish_draft(manifest, tag, head, "a/b", assets, api, root, public_key=public)
    assert api.mutations[-1][0] == "PATCH"


@pytest.mark.parametrize(
    "existing",
    [
        {"draft": False, "body": ""},
        {"draft": True, "body": "unmanaged draft"},
        {"draft": True, "body": '<!-- relay-plugin-release: {"commit":"different"} -->'},
    ],
)
def test_published_and_mismatched_releases_untouched(repo, signed_assets, existing):
    root, git, commit = repo
    manifest = discover(root)[NAME]
    head = git("rev-parse", "HEAD")
    assets, public = signed_assets(manifest, head)
    api = FakeGitHub(
        head,
        releases=[{"id": 42, "tag_name": f"{manifest['name']}-{manifest['version']}", **existing}],
    )
    with pytest.raises(ValueError, match="refusing"):
        publish_draft(
            manifest,
            f"{manifest['name']}-{manifest['version']}",
            head,
            "a/b",
            assets,
            api,
            root,
            public_key=public,
        )
    assert api.mutations == [] and api.uploads == []


def test_missing_asset_and_moved_tag_cannot_create_draft(repo, signed_assets):
    root, git, commit = repo
    manifest = discover(root)[NAME]
    head = git("rev-parse", "HEAD")
    assets, public = signed_assets(manifest, head)
    api = FakeGitHub("a" * 40)
    with pytest.raises(ValueError, match="moved"):
        publish_draft(
            manifest,
            f"{manifest['name']}-{manifest['version']}",
            head,
            "a/b",
            assets,
            api,
            root,
            public_key=public,
        )
    next(assets.glob("*.json")).unlink()
    with pytest.raises(FileNotFoundError):
        publish_draft(
            manifest,
            f"{manifest['name']}-{manifest['version']}",
            head,
            "a/b",
            assets,
            api,
            root,
            public_key=public,
        )
    assert api.mutations == []


def test_incomplete_pr_file_list_fails(repo):
    root, git, commit = repo
    manifest = discover(root)[NAME]
    head = git("rev-parse", "HEAD")
    api = FakeGitHub(head, [pr(1, head, f"plugins/{NAME}/code.py")])
    api.api = lambda path: {"changed_files": 3001}
    with pytest.raises(ValueError, match="incomplete"):
        release_notes(
            manifest, f"{manifest['name']}-{manifest['version']}", head, "a/b", api, [], root
        )


@pytest.mark.parametrize("damage", ["unsigned", "signature"])
def test_draft_rejects_unsigned_or_tampered_assets(
    repo, tmp_path, signing_keys, signed_assets, damage
):
    root, git, _ = repo
    manifest = discover(root)[NAME]
    head = git("rev-parse", "HEAD")
    _, public = signing_keys
    if damage == "unsigned":
        assets = tmp_path / "unsigned"
        assets_for(manifest, assets, head)
    else:
        assets, _ = signed_assets(manifest, head)
        name = archive_name(manifest, manifest["platforms"][0])
        archive = assets / name
        bundle = extract_archive(archive, tmp_path / "changed")
        (bundle / "runtime.sig").write_text("ed25519:" + base64.b64encode(bytes(64)).decode())
        create_archive(bundle, archive, bundle.name)
        digest = sha256(archive)
        metadata = assets / (name + ".json")
        metadata.write_text(json.dumps({**json.loads(metadata.read_text()), "sha256": digest}))
        (assets / (name + ".sha256")).write_text(f"{digest}  {name}\n")

    api = FakeGitHub(head)
    with pytest.raises(ValueError, match="release signature"):
        publish_draft(
            manifest,
            f"{NAME}-{manifest['version']}",
            head,
            "a/b",
            assets,
            api,
            root,
            public_key=public,
        )
    assert api.mutations == [] and api.uploads == []


def test_signing_requires_matching_key(repo, tmp_path, signing_keys):
    root, git, _ = repo
    private, _ = signing_keys
    manifest = discover(root)[NAME]
    head = git("rev-parse", "HEAD")
    assets = tmp_path / "unsigned"
    output = tmp_path / "signed"
    assets_for(manifest, assets, head)
    wrong_public = "ed25519:" + base64.b64encode(bytes(32)).decode()
    with pytest.raises(ValueError, match="matching the configured public key"):
        sign_assets(manifest, assets, output, head, private, wrong_public)
    assert not output.exists()
