"""Offline release checks. No network calls or real credentials."""
import hashlib
import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import release


class ReleaseTests(unittest.TestCase):
    def test_tag_cannot_bump_workspace(self):
        files = [release.Path(name) for name in ("Cargo.toml", "Cargo.lock")]
        original = [path.read_bytes() for path in files]
        current = release.tomllib.loads(files[0].read_text())["workspace"]["package"]["version"]
        with self.assertRaisesRegex(SystemExit, "Release tag mismatch"):
            release.prepare("0.0.1" if current == "0.0.0" else "0.0.0")
        self.assertEqual(original, [path.read_bytes() for path in files])

    def test_tags(self):
        for tag in ["v0.0.0", "0.0.0", "v1.2.3-rc.1"]:
            self.assertEqual(release.version(tag), tag.removeprefix("v"))
        for tag in ["main", "v1", "release/1.0.0", "v0.0.0\n", "v0.0.0;echo"]:
            with self.assertRaises(SystemExit):
                release.version(tag)

    @patch.dict(os.environ, {"CARGO_REGISTRY_TOKEN": ""})
    def test_missing_secret(self):
        with self.assertRaisesRegex(SystemExit, "CARGO_REGISTRY_TOKEN"):
            release.publish("0.0.0")

    @patch.dict(os.environ, {"CARGO_REGISTRY_TOKEN": "dummy"})
    @patch("release.subprocess.run")
    @patch("urllib.request.urlopen")
    @patch("release.Path.read_bytes", return_value=b"archive")
    def test_resume(self, _, fetch, run):
        version = release.tomllib.loads(release.Path("Cargo.toml").read_text())["workspace"]["package"]["version"]
        entry = {"vers": version, "cksum": hashlib.sha256(b"archive").hexdigest(), "yanked": False}
        def response():
            return io.BytesIO(json.dumps(entry).encode())
        missing = HTTPError("mock", 404, "absent", {}, None)
        fetch.side_effect = [response(), missing, missing, missing]
        release.publish(version)
        uploads = [c.args[0][-1] for c in run.call_args_list if c.args[0][1] == "publish"]
        self.assertEqual(uploads, list(release.ORDER[1:]))
        run.reset_mock()
        entry["cksum"] = "different"
        fetch.side_effect = [response()]
        with self.assertRaisesRegex(SystemExit, "Conflicting"):
            release.publish(version)
        self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
