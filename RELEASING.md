# Publishing Vexa on crates.io

Use this workspace as the repository root. Commit the hidden directories `.github` and `.cargo`, the vendored dependencies, `Cargo.lock`, and the test fixtures.

1. In GitHub, open **Settings → Environments** and create **crates-io**.
2. Add **CARGO_REGISTRY_TOKEN** as an environment secret. Give the crates.io token permission to publish new crates on the first release and new versions thereafter. Protect the environment with trusted tags or reviewers.
3. Put the workflow on the default branch and in the tagged commit. Publish a GitHub Release with a tag matching the committed workspace version, currently `v0.0.0`. A tag push alone or saving a draft does not publish. Publishing a GitHub prerelease also triggers the workflow, so use a prerelease suffix for those tags.
4. Check the **Publish Vexa crates** run under Actions. Verify that the four names are available or owned by your crates.io account before the first release.

Keep all Vexa packages at `0.0.0` until the owner explicitly requests `bump <version>`. For a requested bump, update the workspace version, exact internal dependency requirements and lockfile together before tagging. A mismatched tag fails before publication. The workflow never changes versions.

The workflow checks the committed lockfile offline, runs release tests and builds the workspace. It removes the offline source override in its exported copy before packaging against crates.io. Publishing establishes ownership of individual crate names only. The prefix remains available to other publishers.

Cargo publishes `vexa-ggml`, `vexa-ggml-cpu`, `vexa-gguf`, then `vexa-llama-rs`. The unimplemented backend and multimodal placeholders and `vexa-xtask` stay private. The archives contain library source, embedded data, manifest and license. The full integration fixtures remain in the repository.

Publishing is sequential and cannot be rolled back as a group. After a temporary failure, rerun the same release workflow. An existing version is skipped only if the archive checksum matches and the release is not yanked. A conflicting version stops publication. Investigate ownership or content changes before using a new tag.

Run `python3 xtask/test_release.py` from the workspace root to check tag handling, missing credentials and simulated partial uploads without accessing the registry.
