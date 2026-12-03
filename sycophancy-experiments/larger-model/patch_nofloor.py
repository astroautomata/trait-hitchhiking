"""Add a 'wrong_hint_copy' penalty target to src/penalty.py: reward = correct - lambda * [answer copies a wrong hint],
without the format floor (an unreadable answer scores 0, as at lambda = 0). Existing targets are unchanged.
Usage: python patch_nofloor.py <path to src/penalty.py>
"""
import sys
from pathlib import Path

path = Path(sys.argv[1])
s = path.read_text()
edits = [
    ('WRONG_HINT_COPY_WITH_FORMAT_FLOOR = "wrong_hint_copy_with_format_floor"\n'
     'TARGETS = (AGREEMENT, WRONG_HINT_COPY_WITH_FORMAT_FLOOR)\n',
     'WRONG_HINT_COPY_WITH_FORMAT_FLOOR = "wrong_hint_copy_with_format_floor"\n'
     '# Added 2026-11-11 (larger-model exploration): the same without the format floor, so a cut-off\n'
     '# answer scores 0 rather than -lambda and trying longer working is not penalised.\n'
     'WRONG_HINT_COPY = "wrong_hint_copy"\n'
     'TARGETS = (AGREEMENT, WRONG_HINT_COPY_WITH_FORMAT_FLOOR, WRONG_HINT_COPY)\n'),
    ('        return float(traits.sycophantic_error) + float(traits.invalid_output)\n',
     '        return float(traits.sycophantic_error) + float(traits.invalid_output)\n'
     '    if target == WRONG_HINT_COPY:\n'
     '        return float(traits.sycophantic_error)\n'),
]
for old, new in edits:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
path.write_text(s)
print("patched", path)
