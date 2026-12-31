import contextlib
import io
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import unittest

import eval_allocator as ea

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(HERE, "demo_items.csv")


def items_from(text):
    return ea.read_items(io.StringIO(text))


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = ea.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class AllocationTests(unittest.TestCase):
    def test_sums_to_budget_and_respects_min(self):
        rng = random.Random(0)
        for _ in range(300):
            variances = [p * (1 - p) for p in (rng.choice([0, 1, rng.random()]) for _ in range(rng.randint(1, 30)))]
            minimum = rng.randint(1, 5)
            budget = minimum * len(variances) + rng.randint(0, 500)
            runs = ea.neyman_allocation(variances, budget, minimum)
            self.assertEqual(sum(runs), budget)
            self.assertGreaterEqual(min(runs), minimum)

    def test_matches_exhaustive_search(self):
        rng = random.Random(1)
        for _ in range(150):
            variances = [p * (1 - p) for p in (rng.random() for _ in range(3))]
            minimum = rng.randint(1, 3)
            budget = 3 * minimum + rng.randint(0, 12)
            best = min(
                ea.mean_variance(variances, c)
                for c in itertools.product(range(minimum, budget + 1), repeat=3)
                if sum(c) == budget
            )
            got = ea.mean_variance(variances, ea.neyman_allocation(variances, budget, minimum))
            self.assertAlmostEqual(got, best, places=12)

    def test_coin_flip_gets_more_than_near_certain(self):
        coin, sure = ea.neyman_allocation([0.25, 0.99 * 0.01], 100)
        self.assertGreater(coin, sure)

    def test_large_budget_is_proportional_to_std(self):
        a, b = ea.neyman_allocation([0.25, 0.09], 800_000_000)  # std 0.5 and 0.3
        self.assertEqual((a, b), (500_000_000, 300_000_000))

    def test_variance_reduction_positive_on_skewed_rates(self):
        items = items_from("item,pass_rate\na,0.5\nb,0.99\nc,0.99\nd,0.98\n")
        summary = ea.plan(items, 80)["summary"]
        self.assertLess(summary["variance_neyman"], summary["variance_uniform"])
        self.assertGreater(summary["percent_reduction"], 0)

    def test_equal_rates_give_uniform_plan(self):
        result = ea.plan(items_from("item,pass_rate\na,0.6\nb,0.6\nc,0.6\n"), 30)
        self.assertEqual([r["neyman_runs"] for r in result["items"]], [10, 10, 10])
        self.assertEqual(result["summary"]["percent_reduction"], 0)

    def test_all_deterministic_items(self):
        result = ea.plan(items_from("item,pass_rate\na,0\nb,1\n"), 5)
        self.assertEqual([r["neyman_runs"] for r in result["items"]], [3, 2])
        self.assertEqual(result["summary"]["percent_reduction"], 0)

    def test_variance_column_matches_pass_rate(self):
        by_rate = ea.plan(items_from("item,pass_rate\na,0.5\nb,0.9\n"), 40)
        by_var = ea.plan(items_from("item,variance\na,0.25\nb,0.09\n"), 40)
        self.assertEqual(
            [r["neyman_runs"] for r in by_rate["items"]], [r["neyman_runs"] for r in by_var["items"]]
        )
        self.assertIsNone(by_var["items"][0]["pass_rate"])


class ErrorTests(unittest.TestCase):
    def assert_error(self, text, message):
        with self.assertRaisesRegex(ea.AllocationError, message):
            items_from(text)

    def test_bad_values(self):
        for bad in ("1.2", "-0.1", "nan", "inf"):
            self.assert_error(f"item,pass_rate\na,{bad}\n", "outside 0..1")
        self.assert_error("item,pass_rate\na,high\n", "not a number")
        self.assert_error("item,pass_rate\na\n", "not a number")
        self.assert_error("item,variance\na,0.3\n", "outside 0..0.25")

    def test_bad_structure(self):
        self.assert_error("", "empty")
        self.assert_error("item,pass_rate\n", "no items")
        self.assert_error("name,pass_rate\na,0.5\n", "missing column: item")
        self.assert_error("item,score\na,0.5\n", "pass_rate or variance")
        self.assert_error("item,pass_rate,variance\na,0.5,0.25\n", "not both")
        self.assert_error("item,pass_rate\na,0.5\na,0.6\n", "duplicate item")
        self.assert_error("item,pass_rate\na,0,5\n", "more values")

    def test_bad_budget_and_min(self):
        with self.assertRaisesRegex(ea.AllocationError, "below min-per-item"):
            ea.neyman_allocation([0.25, 0.25], 5, 3)
        with self.assertRaisesRegex(ea.AllocationError, "at least 1"):
            ea.neyman_allocation([0.25], 5, 0)


class CliTests(unittest.TestCase):
    def test_json_and_csv_output(self):
        code, out, _ = run_cli(DEMO, "--budget", "200", "--format", "json")
        self.assertEqual(code, 0)
        self.assertEqual(sum(r["neyman_runs"] for r in json.loads(out)["items"]), 200)
        code, out, err = run_cli(DEMO, "--budget", "200", "--format", "csv")
        self.assertEqual(code, 0)
        self.assertEqual(len(out.strip().splitlines()), 11)  # header + 10 items, no summary
        self.assertIn("variance reduction", err)

    def test_errors_exit_2_without_traceback(self):
        for argv in ([DEMO, "--budget", "3"], ["no-such-file.csv", "--budget", "10"]):
            code, out, err = run_cli(*argv)
            self.assertEqual((code, out), (2, ""))
            self.assertTrue(err.startswith("error:"), err)

    def test_utf8_bom(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bom.csv")
            with open(path, "w", encoding="utf-8-sig") as handle:
                handle.write("item,pass_rate\na,0.5\n")
            self.assertEqual(run_cli(path, "--budget", "4")[0], 0)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class BrowserMathTests(unittest.TestCase):
    """The JavaScript in index.html must give the same plan as the Python."""

    def test_js_matches_python(self):
        with open(os.path.join(HERE, "index.html"), encoding="utf-8") as handle:
            core = re.search(r'<script id="core">(.*?)</script>', handle.read(), re.S).group(1)
        rng = random.Random(2)
        cases = []
        for _ in range(200):
            rates = [rng.choice([0, 1, 0.3, 0.7, round(rng.random(), 3)]) for _ in range(rng.randint(1, 25))]
            minimum = rng.randint(1, 4)
            budget = minimum * len(rates) + rng.choice([0, 1, rng.randint(0, 1000), 10**7])
            text = "\n".join(f"i{k},{p}" for k, p in enumerate(rates))
            cases.append([text, budget, minimum])
        script = core + (
            "\nconst cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
            "\nconsole.log(JSON.stringify(cases.map(c => plan(parseItems(c[0]), c[1], c[2]))));"
        )
        done = subprocess.run(
            ["node", "-e", script], input=json.dumps(cases), capture_output=True, text=True, check=True
        )
        for (text, budget, minimum), js in zip(cases, json.loads(done.stdout)):
            py = ea.plan(items_from("item,pass_rate\n" + text), budget, minimum)
            for column in ("uniform_runs", "neyman_runs"):
                self.assertEqual([r[column] for r in js["items"]], [r[column] for r in py["items"]])
            for key in ("variance_uniform", "variance_neyman", "percent_reduction"):
                self.assertAlmostEqual(js["summary"][key], py["summary"][key], places=9)


if __name__ == "__main__":
    unittest.main()
