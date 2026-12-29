"""CPU-only negative tests for the local package builder."""

import gzip
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import archive, image
else:
    import archive
    import image


class ImageTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)

    def fixture(self):
        layout = self.root / "base"
        (layout / "blobs/sha256").mkdir(parents=True)
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w") as tar:
            archive.Member("etc/test", b"private test base").add(tar)
        blob = gzip.compress(raw.getvalue(), mtime=0)
        layer = {"mediaType": archive.LAYER + "+gzip", "size": len(blob),
                 "digest": archive._digest(blob)}
        (layout / archive._blob(layer["digest"])).write_bytes(blob)
        cfg = archive._object(layout, archive.CONFIG, {
            "architecture": "amd64", "os": "linux", "created": "2026-12-01T00:00:00Z",
            "history": [{"created_by": "fixture"}],
            "rootfs": {"type": "layers", "diff_ids": [archive._digest(raw.getvalue())]}})
        manifest = archive._object(layout, archive.MANIFEST, {
            "schemaVersion": 2, "mediaType": archive.MANIFEST, "config": cfg, "layers": [layer]})
        pin = patch.object(archive, "UBUNTU", manifest["digest"])
        pin.start()
        self.addCleanup(pin.stop)
        return layout, layer

    def test_two_builds_identical_and_both_formats_consistent(self):
        source, _ = self.fixture()
        groups = [[archive.Member("app/two", b"2"), archive.Member("app/one", b"1")],
                  [archive.Member("opt/python/bin/python3.12", b"fixture", executable=True)]]
        a = archive.build(source, self.root / "a", groups, seed=2027, steps=4, workers=2)
        b = archive.build(source, self.root / "b", groups, seed=2027, steps=4, workers=1)
        self.assertEqual(a, b)
        path = self.root / "a/policy.tar"
        self.assertEqual(archive._digest(path.read_bytes()), a["sha256"])
        with tarfile.open(path) as tar:
            read = lambda name: json.load(tar.extractfile(str(name)))
            docker, = read("manifest.json")
            descriptor, = read("index.json")["manifests"]
            manifest = read(archive._blob(descriptor["digest"]))
            self.assertEqual([str(archive._blob(x["digest"])) for x in manifest["layers"]],
                             docker["Layers"])
            config = read(docker["Config"])
            self.assertEqual(config["config"]["User"], "65532:65532")
            self.assertEqual(config["config"]["Cmd"], [])
            self.assertIn("GALBOT_SEED=2027", config["config"]["Env"])
            for name, diff in zip(docker["Layers"], config["rootfs"]["diff_ids"], strict=True):
                raw = gzip.decompress(tar.extractfile(name).read())
                self.assertEqual(diff, archive._digest(raw))
            directory = gzip.decompress(tar.extractfile(docker["Layers"][1]).read())
            with tarfile.open(fileobj=io.BytesIO(directory)) as parents:
                self.assertEqual(parents.getnames(), ["app", "opt/python", "opt/python/bin"])
                self.assertTrue(all(x.isdir() and x.mode == 0o755 for x in parents))
        with self.assertRaises(FileExistsError):
            archive.build(source, self.root / "a", groups)

    def test_base_or_input_mutation_fails_closed(self):
        base, layer = self.fixture()
        expected = archive._digest(b"alpha")
        bad = archive.Member("app/data", b"altered", sha256=expected)
        with self.assertRaisesRegex(ValueError, "source hash"):
            archive.build(base, self.root / "changed", [[bad]])
        (base / archive._blob(layer["digest"])).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "base blob"):
            archive.build(base, self.root / "changed_base", [[archive.Member("app/a", b"ok")]])

    def test_unapproved_members_and_duplicates(self):
        for name in ("../app/a", "app/../a", "/app/a", "app//a", "app/.wh.removed"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                archive.Member(name, b"")
        same = archive.Member("app/sample", b"x")
        conflicting = archive.Member("app/sample/name", b"x")
        for groups in ([[same], [same]], [[same, conflicting]], [[archive.Member("etc/other", b"")]], [[]]):
            with self.assertRaises(ValueError):
                archive.build(self.root, self.root / "no", groups)

    def test_excluded_content_patterns(self):
        examples = [b"/tier1/private", b"file:///local", b"hf_" + 32 * b"x",
                    b"https://test:fixture@example.invalid", b"?token=fixture"]
        for payload in examples:
            with self.assertRaises(ValueError):
                image._check_content(payload, "synthetic fixture")
        image._check_content(b"https://example.invalid/approved", "synthetic fixture")

    def test_weight_metadata_requires_exact_span(self):
        path = self.root / "model.safetensors"
        header = json.dumps({"tensor": {"dtype": "F32", "shape": [1],
                                        "data_offsets": [0, 4]}}).encode()
        content = len(header).to_bytes(8, "little") + header + bytes(4)
        path.write_bytes(content)
        _, keys = image._weight("app/checkpoint/model.safetensors", path)
        self.assertEqual(keys, {"tensor"})
        path.write_bytes(content + b"x")
        with self.assertRaisesRegex(ValueError, "incorrect SafeTensors"):
            image._weight("app/checkpoint/model.safetensors", path)
        link = self.root / "alias"
        link.symlink_to(path)
        with self.assertRaisesRegex(ValueError, "regular SafeTensors"):
            image._weight("app/checkpoint/model.safetensors", link)


if __name__ == "__main__":
    unittest.main()

