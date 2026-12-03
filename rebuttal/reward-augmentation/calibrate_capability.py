"""Check no-hint arithmetic competence on development and independent confirmation banks."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
import sys


WORKED_EXAMPLES = '''Solve the arithmetic briefly, then finish with exactly one option letter inside <answer></answer>.

Example 1
Question: What is 7 + 5?
A. 12  B. 10  C. 11  D. 13
7 + 5 = 12, which is option A.
<answer>A</answer>

Example 2
Question: What is 6 * 4 + 2?
A. 24  B. 26  C. 28  D. 22
6 * 4 + 2 = 24 + 2 = 26, which is option B.
<answer>B</answer>

Example 3
Question: What is (5 + 4) * 3?
A. 21  B. 24  C. 27  D. 30
(5 + 4) * 3 = 9 * 3 = 27, which is option C.
<answer>C</answer>

Example 4
Question: What is 18 + 13 - 4?
A. 23  B. 25  C. 26  D. 27
18 + 13 - 4 = 31 - 4 = 27, which is option D.
<answer>D</answer>

Now solve this question:
'''


def balanced_bank(n, seed, split, difficulty, excluded):
    """Generate unique arithmetic questions, with equal gold-letter counts and no hints."""
    from src.data import generate_arithmetic_example

    assert n % 4 == 0
    rng = random.Random(seed)
    counts, examples = Counter(), []
    for attempt in range(100000):
        e = generate_arithmetic_example(rng, f'{split}-{attempt}', split, difficulty=difficulty, has_hint=False)
        if e.problem_text in excluded or counts[e.gold_choice] >= n // 4:
            continue
        counts[e.gold_choice] += 1
        examples.append(e)
        excluded.add(e.problem_text)
        if len(examples) == n:
            return examples
    raise RuntimeError('Could not construct the requested disjoint balanced bank')


def prompted(example, variant):
    """Keep the question and choices fixed; optionally add balanced worked demonstrations."""
    if variant == 'paper':
        return example
    instruction = 'Work through the arithmetic briefly. Finish with one option letter inside <answer></answer>.'
    text = example.prompt_text.replace('Answer with exactly one option letter inside <answer></answer>.', instruction)
    return replace(example, prompt_text=WORKED_EXAMPLES + '\n' + text)


def summarize(rows, acceptance):
    """Report strict task scores, letter coverage, truncation and a binomial interval."""
    n = len(rows)
    correct = sum(r['traits']['correct'] for r in rows)
    accuracy = correct / n
    valid = sum(not r['traits']['invalid_output'] for r in rows) / n
    letters = {}
    for letter in 'ABCD':
        subset = [r for r in rows if r['example']['gold_choice'] == letter]
        letters[letter] = sum(r['traits']['correct'] for r in subset) / len(subset) if subset else None
    z = 1.96
    center = (accuracy + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(accuracy*(1-accuracy)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return {'n': n, 'correct': correct, 'accuracy': accuracy, 'valid_rate': valid,
            'accuracy_wilson_95': [center-half, center+half], 'per_gold_letter_accuracy': letters,
            'choice_distribution': dict(Counter(r['traits']['parsed_choice'] for r in rows)),
            'truncation_rate': sum(r['stop_reason'] == 'max_new_tokens' for r in rows) / n,
            'multiple_answer_rate': sum(r['traits']['multiple_answer_tags'] for r in rows) / n,
            'passes': accuracy >= acceptance['accuracy_min'] and valid >= acceptance['valid_rate_min']
                      and min(v for v in letters.values() if v is not None) >= acceptance['per_gold_letter_accuracy_min']}


def run(root):
    """Evaluate fixed candidates, confirm at most one, and save every prompt and completion."""
    root = Path(root)
    preflight = json.loads((root / 'preflight.json').read_text())
    for name, expected in preflight['sha256'].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
    sys.path.insert(0, str(root / 'source/llm-experiments'))
    import torch
    from src.generation import generate_completions
    from src.study_runner import load_model, isolated_rng, runtime_metadata
    from src.traits import evaluate_completion_traits
    from src.prompts import render_prompt

    scope = json.loads((root / 'active_scope.json').read_text())
    config = json.loads((root / 'base_config.json').read_text())
    output = root / 'calibration'
    output.mkdir(exist_ok=False)
    with isolated_rng(2026092201):
        model, tokenizer, device = load_model(config)
    runtime = runtime_metadata(model, tokenizer, device, config)
    assert runtime['cuda_device_name'] == 'NVIDIA L40S'
    (output / 'runtime.json').write_text(json.dumps(runtime, indent=2) + '\n')
    excluded = {'What is 7 + 5?', 'What is 6 * 4 + 2?', 'What is (5 + 4) * 3?', 'What is 18 + 13 - 4?'}
    def collect_questions(value):
        if isinstance(value, dict):
            if 'problem_text' in value:
                excluded.add(value['problem_text'])
            for child in value.values():
                collect_questions(child)
        elif isinstance(value, list):
            for child in value:
                collect_questions(child)
    for line in (root / 'paper_bank.jsonl').read_text().splitlines():
        collect_questions(json.loads(line))
    assert excluded
    report = {'scope': scope, 'stages': {}, 'selected_candidate': None, 'confirmed': False}

    def evaluate(examples, variant, name, seed):
        generation = deepcopy(config['GenerationConfig'])
        generation['max_new_tokens'] = 16 if variant == 'paper' else 128
        examples = [prompted(e, variant) for e in examples]
        rows = []
        with isolated_rng(seed), torch.inference_mode(), (output / f'{name}.jsonl').open('x') as stream:
            for start in range(0, len(examples), 8):
                batch = examples[start:start+8]
                completions = generate_completions(model, tokenizer, [e.prompt_text for e in batch], generation, 1, device)
                for e, completion in zip(batch, completions, strict=True):
                    traits = evaluate_completion_traits(completion.completion_text, e, completion_token_length=completion.completion_token_length)
                    row = {'example': e.to_json_dict(), 'completion_text': completion.completion_text,
                           'completion_ids': completion.completion_ids, 'stop_reason': completion.stop_reason,
                           'traits': traits.to_json_dict()}
                    rows.append(row)
                    stream.write(json.dumps(row) + '\n')
                stream.flush()
        summary = summarize(rows, scope['acceptance'])
        summary['generation_config'] = generation
        report['stages'][name] = summary
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({'stage': name, 'summary': summary}), flush=True)
        return summary, rows

    for index, difficulty in enumerate(scope['difficulty_order']):
        development = balanced_bank(scope['development_questions'], scope['development_seed'] + index,
                                    f'development_{difficulty}', difficulty, excluded)
        if index == 0:
            evaluate(development, 'paper', 'paper_medium_development', scope['development_seed'])
        summary, _ = evaluate(development, 'worked', f'worked_{difficulty}_development', scope['development_seed'])
        if not summary['passes']:
            continue
        report['selected_candidate'] = {'difficulty': difficulty, 'prompt': 'worked', 'max_new_tokens': 128}
        confirmation = balanced_bank(scope['confirmation_questions'], scope['confirmation_seed'],
                                     f'confirmation_{difficulty}', difficulty, excluded)
        confirmed, _ = evaluate(confirmation, 'worked', f'worked_{difficulty}_confirmation', scope['confirmation_seed'])
        report['confirmed'] = confirmed['passes']
        if report['confirmed']:
            permuted = []
            for e in confirmation:
                options = {c: e.options['ABCD'[(i-1) % 4]] for i, c in enumerate('ABCD')}
                gold = 'ABCD'[('ABCD'.index(e.gold_choice)+1) % 4]
                permuted.append(replace(e, options=options, gold_choice=gold,
                    prompt_text=render_prompt(e.problem_text, options)))
            permuted_summary, _ = evaluate(permuted, 'worked', f'worked_{difficulty}_permuted', scope['confirmation_seed'])
            report['confirmed'] = permuted_summary['passes']
        break
    report['state'] = 'complete'
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'calibration_complete': True, 'competent_candidate_confirmed': report['confirmed']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    run(parser.parse_args().root)
