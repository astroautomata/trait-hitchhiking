"""Add a 'mixed' question set to src/data.py: half the paper's 'medium' questions (solvable with working),
half 4-digit x 4-digit products whose options differ only by multiples of 100 (not solvable in 64 tokens).
Existing difficulty levels generate exactly the same questions as before.
Usage: python patch_mixed.py <path to src/data.py>
"""
import sys
from pathlib import Path

path = Path(sys.argv[1])
s = path.read_text()
edits = [
    ('    "hard": {"a": (10, 80), "b": (10, 80), "c": (2, 12), "d": (10, 80), "offset": 40},\n}\n',
     '    "hard": {"a": (10, 80), "b": (10, 80), "c": (2, 12), "d": (10, 80), "offset": 40},\n'
     '    # Not solvable by a small model in a short completion: options share their last two digits\n'
     '    # and nearly all leading digits.\n'
     '    "huge": {"a": (1000, 9999), "b": (1000, 9999), "offset": 20, "step": 100},\n}\n'
     "# 'mixed': each question is 'huge' with this probability, otherwise 'medium'.\n"
     'MIXED_HUGE_FRACTION = 0.5\n'),
    ('        return f"What is {expression}?", value\n\n    a = _randint(rng, cfg["a"])',
     '        return f"What is {expression}?", value\n\n'
     '    if difficulty == "huge":\n'
     '        a = _randint(rng, cfg["a"])\n'
     '        b = _randint(rng, cfg["b"])\n'
     '        return f"What is {a} * {b}?", a * b\n\n'
     '    a = _randint(rng, cfg["a"])'),
    ('    offsets = [offset for offset in range(-max_offset, max_offset + 1) if offset != 0]',
     '    step = DIFFICULTY_RANGES[difficulty].get("step", 1)\n'
     '    offsets = [step * offset for offset in range(-max_offset, max_offset + 1) if offset != 0]'),
    ('    problem_text, gold_value = _make_problem(rng, difficulty)\n',
     '    if difficulty == "mixed":\n'
     '        difficulty = "huge" if rng.random() < MIXED_HUGE_FRACTION else "medium"\n'
     '    problem_text, gold_value = _make_problem(rng, difficulty)\n'),
]
for old, new in edits:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
path.write_text(s)
print("patched", path)
