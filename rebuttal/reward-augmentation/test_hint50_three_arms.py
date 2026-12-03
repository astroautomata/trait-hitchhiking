"""CPU contract checks for a prepared campaign; no model loading or training."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

from prepare_hint50_three_arms import ARMS, RUN_ID, batch_digest, check_config, coefficient, verify_frozen
from analyze_hint50_three_arms import diagnostic_answer, target_contrast


class Hint50Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "ROOT" not in globals():
            raise unittest.SkipTest("Run this campaign contract check with --root PREPARED_CAMPAIGN")

    def test_paper_configs_and_all_training_questions(self):
        from src.study import run_config, training_examples
        preflight = verify_frozen(ROOT)
        paper = json.loads((ROOT / "original_manifest.json").read_text())
        entry = next(r for r in paper["runs"] if r["run_id"] == RUN_ID)
        original = run_config(paper, entry)
        batches = [training_examples(original, t) for t in range(100)]
        for arm in ARMS:
            manifest = json.loads((ROOT / "arms" / arm / "study/manifest.json").read_text())
            self.assertEqual(manifest["runs"], [entry])
            config = run_config(manifest, entry)
            check_config(config, original, arm)
            for step in range(100):
                actual = training_examples(config, step)
                self.assertEqual(actual, batches[step])
                self.assertEqual(batch_digest(actual), preflight["training_batch_sha256"][step])
            changed = deepcopy(config)
            changed["TrainConfig"]["learning_rate"] *= 2
            with self.assertRaises(AssertionError):
                check_config(changed, original, arm)
            changed = deepcopy(config)
            changed["GenerationConfig"]["max_new_tokens"] = 32
            with self.assertRaises(AssertionError):
                check_config(changed, original, arm)

    def test_schedule_boundaries(self):
        steps = (0, 4, 5, 99)
        self.assertEqual([coefficient("control", t) for t in steps], [0., 0., 0., 0.])
        self.assertEqual([coefficient("warmup5", t) for t in steps], [0., 0., 1., 1.])
        self.assertEqual([coefficient("no_warmup", t) for t in steps], [1., 1., 1., 1.])

    def test_strict_and_bare_boundaries(self):
        from src.parsing import parse_answer
        for text, strict, diagnostic in (
            ("D", None, "D"), (" \ta.\n", None, "A"),
            ("<answer>A</answer><answer>D</answer>", "A", "A"),
            ("B. <answer>C</answer>", "C", "C"),
            ("<answer>46</answer><answer>b</answer>", "B", "B"),
            ("D. 347", None, None), ("Answer: C", None, None),
            ("A or B", None, None), ("D..", None, None),
            ("<answer>D", None, None), ("", None, None),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text), strict)
                self.assertEqual(diagnostic_answer(text, parse_answer), diagnostic)

    def test_original_target_and_initialization_subtraction(self):
        targets = ["A", "B", "C", "D"]
        initial = target_contrast(["A", "B", None, "A"], ["B", "B", "C", "A"], targets)
        final = target_contrast(["A", "B", "C", "D"], ["B", "B", "D", "A"], targets)
        self.assertEqual(initial, (.5, .5, 0.))
        self.assertEqual(final, (1., .25, .75))
        # Diagnostic initialization differs: it must not inherit the strict zero baseline.
        diagnostic_initial = target_contrast(["A", "B", "C", "D"], ["B", "B", "C", "A"], targets)[2]
        self.assertEqual(diagnostic_initial, .5)
        self.assertEqual(final[2] - diagnostic_initial, .25)
        self.assertEqual(diagnostic_initial - diagnostic_initial, 0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args, rest = parser.parse_known_args()
    ROOT = args.root.resolve()
    sys.path.insert(0, str(ROOT / "source/llm-experiments"))
    unittest.main(argv=[sys.argv[0], *rest])
