import json, tempfile, unittest
from pathlib import Path
from unittest import mock
from kit import update


class Update(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.root = Path(t.name).resolve() / "app"; self.asked = []
        old = {"kit/a.py": b"old\n", "Go now.bat": b"@echo off\n", "same.txt": b"same\n", "cars/x/car.json": b"{}", "cars/x/local/views/views.json": b"[1]", "cars/y/car.json": b"{}"}
        self.new = {**old, "kit/a.py": b"new\n", "kit/b.py": b"added\n", "Go now.bat": b"@echo off\n:a\n", "cars/x/car.json": b"{1}", "cars/x/local/views/views.json": b"[2]", "cars/y/car.json": b"{2}"}
        for n, d in old.items(): self.put(n, d.replace(b"\n", b"\r\n"))          # as git hands them out on Windows
        self.put("files.json", self.listing("1.9.0", old)); self.put("config.json", b"mine"); self.put("cars/x/local/Wire.png", b"mine")
        self.latest = json.loads(self.listing("1.10.0", self.new)); p = mock.patch.object(update, "get", self.get); p.start(); self.addCleanup(p.stop)

    def put(self, n, d): p = self.root / n; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(d)
    def listing(self, v, files): return json.dumps(dict(version=v, files={n: update.digest(d) for n, d in files.items()})).encode()
    def get(self, path, timeout=60):
        self.asked.append(path); where, n = path.split("/", 1); self.assertIn(where, ("main", "v1.10.0")); return json.dumps(self.latest).encode() if n == "files.json" else self.new[n]
    def state(self): return {p.relative_to(self.root).as_posix(): p.read_bytes() for p in self.root.rglob("*") if p.is_file() and ".update" not in p.parts}

    def test_only_a_newer_version_is_offered(self):
        self.assertEqual(update.newer(self.root)["version"], "1.10.0")
        self.latest["version"] = "1.9.0"; self.assertIsNone(update.newer(self.root))
        self.latest["version"] = "2.0.0"; (self.root / ".git").mkdir(); self.assertIsNone(update.newer(self.root))

    def test_installs_what_changed_and_keeps_the_rest(self):
        self.assertEqual(update.install(self.root, self.latest, log=lambda m: None), []); s = self.state()
        self.assertEqual((s["kit/a.py"], s["kit/b.py"], s["Go now.bat"], s["cars/y/car.json"]), (b"new\n", b"added\n", b"@echo off\r\n:a\r\n", b"{2}"))
        self.assertEqual((s["config.json"], s["cars/x/local/Wire.png"], s["same.txt"]), (b"mine", b"mine", b"same\r\n")); self.assertNotIn("v1.10.0/same.txt", self.asked)
        self.assertIsNone(update.newer(self.root)); self.assertEqual((self.root / ".update/old/kit/a.py").read_bytes(), b"old\r\n")

    def test_retaken_screenshots_keep_the_whole_car(self):
        self.put("cars/x/local/views/views.json", b"[my own]"); self.assertEqual(update.install(self.root, self.latest, log=lambda m: None), ["x"]); s = self.state()
        self.assertEqual((s["cars/x/local/views/views.json"], s["cars/x/car.json"], s["cars/y/car.json"]), (b"[my own]", b"{}", b"{2}"))

    def test_failures_change_nothing(self):
        was = self.state(); self.new["kit/b.py"] = b"cut sho"
        with self.assertRaises(RuntimeError): update.install(self.root, self.latest, log=lambda m: None)
        self.assertEqual(self.state(), was); self.new["kit/b.py"] = b"added\n"; real = Path.replace
        def stuck(p, to):
            if Path(to).name == "car.json" and "y" in Path(to).parts: raise PermissionError("in use")
            return real(p, to)
        with mock.patch.object(Path, "replace", stuck), self.assertRaises(RuntimeError): update.install(self.root, self.latest, log=lambda m: None)
        self.assertEqual(self.state(), was)

    def test_stays_in_its_folder(self):
        for n in ("../x.py", "C:/x.py", "kit/../../x.py"):
            self.latest["files"] = {n: "0"}
            with self.assertRaises(RuntimeError): update.changed(self.root, self.latest)


if __name__ == "__main__": unittest.main()
