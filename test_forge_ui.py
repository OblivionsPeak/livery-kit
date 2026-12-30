import gc
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from kit import deploy
from kit.forge import pipeline, ui, views


class ForgeUITests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        # the GPU and the iRacing paint folder stay untouched: every real call fails the test
        for name in ("concept", "build", "auto"):
            p = mock.patch.object(pipeline, name, side_effect=AssertionError(f"real {name} called")); p.start(); self.addCleanup(p.stop)
        p = mock.patch.object(deploy, "deploy_files", side_effect=AssertionError("real deploy called")); p.start(); self.addCleanup(p.stop)
        p = mock.patch.object(ui.cars, "is_set_up", return_value=True); p.start(); self.addCleanup(p.stop)
        for name in ("showinfo", "showerror", "askyesno", "askokcancel"):          # a popup nobody expected fails the test, not the user's screen
            p = mock.patch.object(ui.messagebox, name, side_effect=AssertionError(f"unexpected {name}")); p.start(); self.addCleanup(p.stop)
        self.app = ui.Forge(); self.app.withdraw(); self.addCleanup(self.close)

    def close(self):
        """The old window is cleared away here, on the main thread: Tcl aborts Python when a later worker thread happens to do it."""
        self.app.destroy(); del self.app; gc.collect()

    def wait(self):
        t = time.time()
        while time.time() - t < 10:
            self.app.update()
            if not self.app.busy and self.app.q.empty(): return
            time.sleep(.02)
        self.fail("worker never finished")

    def fake_concept(self, car, livery, brief, ref=None, seeds=(1,), log=print, logos=None):
        log("seed 1: 0s")
        out = []
        for s in seeds:
            f = self.tmp / f"grid_{s}.png"; Image.new("RGB", (64, 36), (40 * s, 0, 0)).save(f); out.append(f)
        return out

    def fake_build(self, car, livery, grid, log=print, logos=None):
        L = self.tmp / livery; (L / "forge").mkdir(parents=True); (L / "out").mkdir()
        Image.new("RGB", (100, 400), "blue").save(L / "forge/board.png")
        (L / "out/car.tga").write_bytes(b"x"); (L / "out/car_spec.tga").write_bytes(b"x")
        return L

    def test_cars_are_forge_ready(self):
        self.assertTrue(self.app.cars)
        for c in self.app.cars: self.assertTrue(views.order(c), c)
        self.assertIn("dallarap217", self.app.cars)

    def test_every_concept_fits_in_the_window(self):          # the fourth hung out of it, out of reach (2026-12-27)
        fs = []
        for i in range(8): f = self.tmp / f"wide_{i}.png"; Image.new("RGB", (1600, 900), (20 * i, 0, 0)).save(f); fs.append(f)
        for n, width in ((4, 950), (4, 600), (1, 950), (8, 950), (4, 2000)):
            self.app.show_grids(fs[:n]); self.app.fit(width)
            self.assertLessEqual(sum(p.width() + 14 for p in self.app.shown[:4]), width); self.assertEqual(len(self.app.shown), n); self.assertGreater(self.app.shown[-1].width(), 100)

    def test_design_it_for_me_needs_no_picking(self):
        self.app.brief.insert("1.0", "Blue sun"); self.app.brief_changed()
        with mock.patch.object(pipeline, "auto", side_effect=lambda car, livery, brief, log=print, logos=None: self.fake_build(car, livery + "-rev", None)) as a:
            self.app.auto(); self.assertEqual(str(self.app.b_auto["state"]), "disabled"); self.wait()
        self.assertEqual(a.call_args.args[1:], ("forge-blue-sun", "Blue sun")); self.assertIsNone(a.call_args.kwargs["logos"])
        self.assertEqual(self.app.livery_dir.name, "forge-blue-sun-rev"); self.assertEqual(str(self.app.b_deploy["state"]), "normal")

    def test_generate_select_build_deploy(self):
        self.app.brief.insert("1.0", "Blue sun, copper rays"); self.app.brief_changed()
        self.assertEqual(self.app.name.get(), "forge-blue-sun-copper-rays")
        self.app.seeds.delete(0, "end"); self.app.seeds.insert(0, "3")
        with mock.patch.object(pipeline, "concept", side_effect=self.fake_concept) as c:
            self.app.generate(); self.assertEqual(str(self.app.b_gen["state"]), "disabled"); self.wait()
        s = c.call_args.kwargs["seeds"]; self.assertEqual(len(set(s)), 3)      # fresh random seeds each run
        self.assertEqual(len(self.app.thumbs.winfo_children()), 3)
        self.assertEqual(str(self.app.b_build["state"]), "disabled")      # nothing picked yet
        self.app.select(1)
        self.assertEqual(str(self.app.b_build["state"]), "normal")
        with mock.patch.object(pipeline, "build", side_effect=self.fake_build) as b:
            self.app.build(); self.wait()
        self.assertEqual(Path(b.call_args.args[2]).name, f"grid_{s[1]}.png")
        self.assertIsNone(b.call_args.kwargs["logos"])      # no logos unless picked
        self.assertEqual(self.app.livery_dir, self.tmp / "forge-blue-sun-copper-rays")
        self.assertTrue(self.app.board.find_all())
        self.assertEqual(str(self.app.b_deploy["state"]), "normal")
        with mock.patch.object(ui.messagebox, "askyesno", return_value=True), \
             mock.patch.object(deploy, "trading_paints_running", return_value=False), \
             mock.patch.object(deploy, "deploy_files", return_value=Path("C:/paint/dallarap217")) as d:
            self.app.car.set("dallarap217"); self.app.deploy(); self.wait()
        root, folder, paint, spec = d.call_args.args
        self.assertEqual((folder, paint.name, spec.name), ("dallarap217", "car.tga", "car_spec.tga"))
        self.assertIn("dallarap217", self.app.status["text"])

    def test_car_without_its_template_is_refused_before_drawing(self):
        self.app.brief.insert("1.0", "Blue sun"); self.app.brief_changed()
        with mock.patch.object(ui.cars, "is_set_up", return_value=False), mock.patch.object(ui.messagebox, "showinfo") as m:
            self.app.auto(); self.app.generate()
        self.assertEqual(m.call_count, 2); self.assertIn("template", m.call_args.args[1]); self.assertFalse(self.app.busy)

    def test_cars_window(self):
        root = self.tmp / "root"
        for c in ("aaa", "dallarap217"): (root / "cars" / c).mkdir(parents=True); (root / "cars" / c / "car.json").write_text('{"name": "Car %s"}' % c)
        with mock.patch.object(ui, "ROOT", root):
            w = ui.Cars(self.app); self.assertEqual(w.list.get_children(), ("aaa", "dallarap217")); self.assertEqual(w.list.item("aaa")["values"][1], "needed")
            w.cid.delete(0, "end"); w.cid.insert(0, " 123 "); w.save(); self.assertEqual(deploy.load_config(root)["customer_id"], "123")
            with mock.patch.object(ui.messagebox, "showinfo") as m: w.shoot(); self.assertEqual(m.call_count, 1)          # nothing picked
            w.list.selection_set("aaa")
            with mock.patch.object(ui.messagebox, "askokcancel", return_value=True), mock.patch.object(ui.subprocess, "Popen") as run: w.shoot(); self.wait()
            self.assertEqual(run.call_args.args[0][2:], ["aaa"]); self.assertTrue(run.call_args.args[0][0].endswith("python.exe"))
            with mock.patch.object(ui.messagebox, "askokcancel", return_value=True), mock.patch.object(ui.subprocess, "Popen") as run: w.shoot(3); self.wait()
            self.assertEqual(run.call_args.args[0][2:], ["aaa", "--view", "3"])
            with mock.patch.object(ui.filedialog, "askopenfilename", return_value="x.psd"), mock.patch.object(ui.simpledialog, "askstring", side_effect=["New", "..\\x"]), \
                 mock.patch.object(ui.messagebox, "showinfo") as m: w.new()
            self.assertIn("folder's name", m.call_args.args[1]); w.destroy()

    def test_update_is_offered_then_installed_on_a_click(self):
        new = dict(version="9.0.0", files={})
        with mock.patch.object(ui.update, "newer", side_effect=OSError("offline")): self.app.look_for_update(); time.sleep(.2); self.wait()
        self.assertEqual(self.app.b_update.winfo_manager(), "")
        with mock.patch.object(ui.update, "newer", return_value=new): self.app.look_for_update(); time.sleep(.2); self.wait()
        self.assertEqual((self.app.b_update.winfo_manager(), self.app.b_update["text"]), ("pack", "Update Forge to 9.0.0"))
        with mock.patch.object(ui.messagebox, "askokcancel", return_value=False), mock.patch.object(ui.update, "install", side_effect=AssertionError): self.app.b_update.invoke(); self.wait()
        with mock.patch.object(ui.messagebox, "askokcancel", return_value=True), mock.patch.object(ui.update, "install", return_value=[]) as i, \
             mock.patch.object(ui.subprocess, "Popen") as run, mock.patch.object(self.app, "destroy"): self.app.b_update.invoke(); self.wait()
        self.assertIs(i.call_args.args[1], new); self.assertEqual(run.call_args.args[0][1:], ["-m", "kit.forge.ui"])

    def test_broken_seed_shows_message(self):
        self.app.grids, self.app.livery = [self.tmp / "grid_1.png"], "forge-x"; self.app.select(0)
        with mock.patch.object(pipeline, "build", side_effect=RuntimeError("klein moved every view; try another seed")), \
             mock.patch.object(ui.messagebox, "showerror") as err:
            self.app.build(); self.wait()
        err.assert_called_once_with("Forge", "klein moved every view; try another seed")
        self.assertEqual(str(self.app.b_gen["state"]), "normal")


if __name__ == "__main__":
    unittest.main()
