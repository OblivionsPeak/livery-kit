import json, tempfile, unittest
from pathlib import Path
import kit
from kit import deploy


class Folders(unittest.TestCase):
    """Each car has its own folder in liveries/; liveries from before that are still found, and moved."""
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.R = Path(t.name)
        for c, n in (("p963", "Porsche 963 GTP"), ("lambo", "Lamborghini Temerario GT3")): (self.R / "cars" / c).mkdir(parents=True); (self.R / "cars" / c / "car.json").write_text(json.dumps({"name": n}))

    def make(self, where, car, f="recipe.json"):
        d = self.R / "liveries" / where; (d / f).parent.mkdir(parents=True); (d / f).write_text(json.dumps({"car": car})); return d

    def test_a_new_livery_goes_into_its_cars_folder(self):
        self.assertEqual(kit.livery(self.R, "blue", "p963"), self.R / "liveries/Porsche 963 GTP/blue")

    def test_an_old_one_is_found_where_it_is_unless_it_is_another_cars(self):
        d = self.make("blue", "p963"); self.assertEqual(kit.livery(self.R, "blue"), d); self.assertEqual(kit.livery(self.R, "blue", "p963"), d)
        self.assertEqual(kit.livery(self.R, "blue", "lambo"), self.R / "liveries/Lamborghini Temerario GT3/blue")

    def test_tidy_moves_all_it_can_place_and_nothing_twice(self):
        self.make("blue", "p963"); self.make("draft", "lambo", "forge/brief.json"); self.make("red", "gone"); self.make("Porsche 963 GTP/two", "p963"); self.make("two", "p963"); (self.R / "liveries/notes").mkdir()
        self.assertEqual(sorted(b.relative_to(self.R / "liveries").as_posix() for a, b in kit.tidy(self.R)), ["Lamborghini Temerario GT3/draft", "Porsche 963 GTP/blue"])
        self.assertEqual(kit.tidy(self.R), []); self.assertTrue((self.R / "liveries/red/recipe.json").is_file()); self.assertTrue((self.R / "liveries/two/recipe.json").is_file())
        self.assertEqual([d.name for d in kit.liveries(self.R)], ["blue", "red", "two", "two"]); self.assertEqual(kit.livery(self.R, "blue").parent.name, "Porsche 963 GTP")
        self.assertEqual(kit.livery(self.R, "Porsche 963 GTP/two").parent.name, "Porsche 963 GTP")

    def test_a_missing_livery_and_a_liverys_own_folders_are_not_liveries(self):
        self.make("blue", "p963"); (self.R / "liveries/blue/art").mkdir(); self.assertFalse(kit.livery(self.R, "art").exists()); self.assertFalse(kit.livery(self.R, "nope").exists()); self.assertEqual(kit.liveries(self.R / "none"), [])

    def test_export_jobs_accept_both_places_and_nothing_outside(self):
        for p, want in (("liveries/blue", "blue"), ("liveries/Porsche 963 GTP/blue", "Porsche 963 GTP/blue"), ("liveries/a/b/c", None), ("cars/p963", None), ("liveries", None)): self.assertEqual(deploy._project_id(self.R, self.R / p), want)


if __name__ == "__main__": unittest.main()
