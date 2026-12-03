"""Completeness gates must reject plausible but scientifically invalid scopes."""
import json
from pathlib import Path
import tempfile
import unittest

from plot_hint50_lambda_seeds import ARMS, SEEDS, scope_entries


class CompletenessTests(unittest.TestCase):
    def test_missing_duplicate_relabelled_and_wrong_reuse_are_rejected(self):
        entries = [{"seed": seed, "arm": arm, "lambda": coefficient,
                    "run_id": f"hint_0.50_seed{seed}",
                    "new_training": not (seed == SEEDS[1] and arm == "lambda10"),
                    "directory": f"arms/{arm}/seed{seed}"}
                   for seed in SEEDS for arm, coefficient in ARMS.items()]
        # Exercise the relative prior-campaign reference rather than assuming arms/.
        entries[3]["directory"] = "../previous/arms/no_warmup"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def check(rows):
                (root / "active_scope.json").write_text(json.dumps({
                    "seeds": list(SEEDS), "arms": ARMS, "entries": rows}))
                return scope_entries(root)

            self.assertEqual({(e["seed"], e["arm"]) for e in check(entries)},
                             {(s, a) for s in SEEDS for a in ARMS})
            invalid = [entries[:-1], entries[:-1] + [entries[0]],
                       [{**e, "lambda": .7} if e["arm"] == "lambda10" else e for e in entries],
                       [{**e, "new_training": True} for e in entries]]
            for rows in invalid:
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    check(rows)


if __name__ == "__main__":
    unittest.main()
