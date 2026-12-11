"""Standalone validation for mtn-v1.2.html (stdlib only, no server needed).

Run:  py mtn-tests/test_mtn_v1.py
Or:   py -m pytest mtn-tests/test_mtn_v1.py -q
"""
import math
import re
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "mtn-v1.5.html"
V13 = ROOT / "mtn-v1.3.html"
V12 = ROOT / "mtn-v1.2.html"
V11 = ROOT / "mtn-v1.1.html"
V10 = ROOT / "mtn-v1.0.html"

EXPECTED_SECTIONS = [
    "thesis", "math", "architecture", "lens", "representation", "compact",
    "learning", "budget", "experiment", "compacttest", "metrics", "prior",
    "ldgn", "implementation",
]


class TestMtnV11Html(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = HTML.read_text(encoding="utf-8")
        cls.lower = cls.html.lower()

    # ---------- structure ----------
    def test_file_exists_and_is_html(self):
        self.assertTrue(HTML.is_file(), f"missing {HTML}")
        self.assertTrue(self.lower.startswith("<!doctype html>"))
        self.assertIn('<html lang="en">', self.html)
        self.assertIn('<meta charset="utf-8">', self.html)
        self.assertIn("<title>MTN 1.5 | Measure Transform Networks</title>", self.html)
        self.assertIn("Partially implemented research prototype · 1.5", self.html)
        self.assertIn("MTN 1.5 · Cost-qualified planning", self.html)

    def test_all_sections_present_in_order(self):
        ids = re.findall(r'<section id="([^"]+)">', self.html)
        self.assertEqual(ids, EXPECTED_SECTIONS)
        self.assertIn('<nav id="nav">', self.html)
        self.assertIn("a.href='#'+s.id", self.html)  # nav built from ids at runtime

    def test_key_content_strings(self):
        for needle in [
            "μₜ₊₁ = Rθ,xₜ(Kₜ μₜ)", "Feynman–Kac", "E1 · Uniform integer intervals",
            "G0", "G5", "preliminary reference measurements",
            "Σv/T", "pushforward under projection", "−∞",
            "uniform-on-coset family is preserved",
            "induced width and factor sizes",
            "Partially implemented reference prototype",
        ]:
            self.assertIn(needle, self.html, needle)

    def test_11_structural_additions(self):
        for needle in [
            "Giry monad", "does not claim a dagger-category", "Kleisli",
            "(X, K, R)", "semiring", "tropical",
            "no homomorphism requirement",
            "Closure taxonomy", "uniform-on-coset descriptor",
            "Gaussian descriptor", "Factor descriptor",
            "gcd(a,n)=1", "coset shrink",
            "Relation to LDGN", "typed state",
            "closure-breaking", "Initial priority: finite reference + E1",
        ]:
            self.assertIn(needle, self.html, needle)
        # Corrected claims: no unsupported categorical/homomorphism assertions.
        self.assertNotIn("This makes MTN a dagger category", self.html)
        self.assertNotIn("must be a semiring homomorphism", self.html)

    def test_interactive_controls(self):
        for cid, lo, hi in [("center", "-3", "3"), ("strength", "0", "5"),
                            ("temp", "0.1", "3"), ("n", "1", "1000000"),
                            ("m", "2", "24"), ("path", "0.05", "0.45")]:
            m = re.search(rf'id="{cid}"[^>]*', self.html)
            self.assertIsNotNone(m, cid)
            self.assertIn(f'min="{lo}"', m.group(0), cid)
            self.assertIn(f'max="{hi}"', m.group(0), cid)
        for oid in ["centerO", "strengthO", "tempO", "lensplot", "lensstats",
                    "nO", "mO", "modplot", "modstats", "pathO", "mergeStats",
                    "progress", "checklist"]:
            self.assertIn(f'id="{oid}"', self.html, oid)

    def test_embedded_script_functions(self):
        for fn in ["function lens()", "function mod()", "function merge()",
                   "function bars(", "function progress()"]:
            self.assertIn(fn, self.html, fn)
        self.assertIn("lens();mod();merge();progress();", self.html)
        # self-contained: no external scripts/styles/images
        self.assertNotIn("<script src=", self.lower)
        self.assertNotIn('<link rel="stylesheet"', self.lower)
        self.assertIsNone(re.search(r'<img[^>]+src="http', self.html))

    def test_accessibility_hooks(self):
        self.assertGreaterEqual(self.html.count('role="img"'), 3)
        self.assertGreaterEqual(self.html.count('aria-label='), 3)
        self.assertGreaterEqual(self.html.count('aria-live="polite"'), 3)

    def test_v15_gate_status(self):
        for needle in ["G5 confirmation failed", "mean regret 0.084", "greedy measured-cost"]:
            self.assertIn(needle, self.html, needle)

    def test_v12_additions(self):
        for needle in [
            "E1 composition", "Crossover", "E2:", "Adaptive representation selection",
            "C_convert",
        ]:
            self.assertIn(needle, self.html, needle)

    def test_v11_and_v10_regression(self):
        for path, tag in [(V13, "1.3"), (V12, "1.2"), (V11, "1.1"), (V10, "1.0")]:
            self.assertTrue(path.is_file(), path)
            text = path.read_text(encoding="utf-8")
            self.assertIn(f"MTN {tag} |", text, path)
        v10 = V10.read_text(encoding="utf-8")
        self.assertNotIn('id="ldgn"', v10)
        self.assertNotIn("Giry monad", v10)
        self.assertNotIn("Adaptive representation selection", v10)

    # ---------- numeric replication of the embedded labs (document smoke tests) ----------
    def test_lens_tilting_normalises(self):
        # Mirror of lens(): prior [.1,.15,.15,.2,.15,.15,.1], c=1,k=1.5,T=1
        prior = [.1, .15, .15, .2, .15, .15, .1]
        self.assertAlmostEqual(sum(prior), 1.0, places=12)  # input is a distribution
        c, k, t = 1, 1.5, 1
        logits = [math.log(v) - k * (i - 3 - c) ** 2 / t for i, v in enumerate(prior)]
        mx = max(logits)
        exps = [math.exp(v - mx) for v in logits]
        z = sum(exps)
        q = [e / z for e in exps]
        self.assertAlmostEqual(sum(q), 1.0, places=12)
        self.assertTrue(all(0 < v < 1 for v in q))
        ent = -sum(v * math.log2(v) for v in q if v)
        self.assertTrue(0 < ent < math.log2(7))
        self.assertIn(q.index(max(q)) - 3, range(-3, 4))  # MAP in supp
        # Zero-support guard: log(0) must never happen with these defaults
        self.assertTrue(all(v > 0 for v in prior))

    def test_mod_closed_form_arithmetic(self):
        # Closed-form checks only (not an independent oracle): pins the (q,r) formula.
        def residue_probs(n, m):
            q, r = divmod(n, m)
            return [Fraction(q + (1 if i < r else 0), n) for i in range(m)]

        for n, m in [(100003, 7), (1, 2), (10, 3), (1000000, 24), (5, 5)]:
            p = residue_probs(n, m)
            self.assertEqual(sum(p), Fraction(1, 1), (n, m))
            q, r = divmod(n, m)
            expect = [Fraction(q + 1, n)] * r + [Fraction(q, n)] * (m - r)
            self.assertEqual(p, expect, (n, m))

    def test_mod_independent_enumerative_oracle(self):
        # Independent oracle: brute-force enumeration. Small N only — this does
        # NOT exhaustively validate large N (which needs algebraic identities).
        def brute(n, m):
            counts = [0] * m
            for x in range(n):
                counts[x % m] += 1
            return [Fraction(c, n) for c in counts]

        def closed(n, m):
            q, r = divmod(n, m)
            return [Fraction(q + (1 if i < r else 0), n) for i in range(m)]

        for n, m in [(10, 3), (7, 4), (1, 2)]:
            self.assertEqual(closed(n, m), brute(n, m), (n, m))

    def test_merge_max_vs_sum(self):
        a, b = 0.30, 1 - 2 * 0.30
        max_a, max_b = a / (a + b), b / (a + b)
        sum_a, sum_b = 2 * a, b
        self.assertAlmostEqual(max_a + max_b, 1.0, places=12)
        self.assertAlmostEqual(sum_a + sum_b, 1.0, places=12)
        # The page's point: MAX and SUM can disagree on the winner
        self.assertNotEqual(round(max_a, 3), round(sum_a, 3))
        self.assertAlmostEqual(a / (a + b), 0.42857142857142855)
        self.assertAlmostEqual(sum_a, 0.6)
        self.assertLess(max_a, max_b)   # MAX: B wins
        self.assertGreater(sum_a, sum_b)  # SUM: A wins


if __name__ == "__main__":
    unittest.main(verbosity=2)
