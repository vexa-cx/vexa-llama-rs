"""Prepare and publish the public workspace libraries from an exported release tag."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ORDER = ("vexa-ggml", "vexa-ggml-cpu", "vexa-gguf", "vexa-llama-rs")


def version(tag):
    value = tag.removeprefix("v")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?", value):
        raise SystemExit("Expected a release tag such as v0.1.0 or v0.2.0-rc.1")
    return value


def prepare(value):
    path = Path("Cargo.toml")
    text = path.read_text()
    old = tomllib.loads(text)["workspace"]["package"]["version"]
    text = text.replace(f'version = "{old}"', f'version = "{value}"', 1)
    text = text.replace(f'version = "={old}"', f'version = "={value}"')
    path.write_text(text)
    # Cargo validates SemVer and updates only the exported copy of Cargo.lock.
    data = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--offline", "--format-version", "1"]))
    members = {p["name"]: p for p in data["packages"] if p["id"] in data["workspace_members"]}
    if {n for n, p in members.items() if p["publish"] != []} != set(ORDER):
        raise SystemExit("Review the release list after changing package visibility")
    for name, pkg in members.items():
        if not name.startswith("vexa-") or pkg["version"] != value:
            raise SystemExit(f"Unexpected package name or version for {name}")
        if name in ORDER:
            for dep in pkg["dependencies"]:
                if dep.get("path") and (dep["name"] not in ORDER[:ORDER.index(name)]
                                       or dep["req"] != "=" + value):
                    raise SystemExit(f"Check dependency order and version for {name}")


def publish(value):
    if not os.environ.get("CARGO_REGISTRY_TOKEN"):
        raise SystemExit("Set the CARGO_REGISTRY_TOKEN secret in the crates-io environment")
    if tomllib.loads(Path("Cargo.toml").read_text())["workspace"]["package"]["version"] != value:
        raise SystemExit("Release tag mismatch")
    for name in ORDER:
        # Resume interrupted releases only when the registry has the identical archive.
        args = ["--registry", "crates-io", "-p", name]
        subprocess.run(["cargo", "package", "-p", name], check=True)
        import hashlib
        from urllib.error import HTTPError
        from urllib.request import urlopen
        try:
            with urlopen(f"https://index.crates.io/{name[:2]}/{name[2:4]}/{name}", timeout=30) as resp:
                entries = [json.loads(line) for line in resp]
        except HTTPError as error:
            if error.code != 404:
                raise
            entries = []
        existing = next((e for e in entries if e["vers"] == value), None)
        if existing:
            archive = Path(f"target/package/{name}-{value}.crate")
            if existing["yanked"] or hashlib.sha256(archive.read_bytes()).hexdigest() != existing["cksum"]:
                raise SystemExit(f"Conflicting or yanked release of {name} {value}")
            print(f"Already published {name} {value}", flush=True)
            continue
        subprocess.run(["cargo", "publish", *args], check=True)


if __name__ == "__main__":
    {"prepare": prepare, "publish": publish}[sys.argv[1]](version(sys.argv[2]))
