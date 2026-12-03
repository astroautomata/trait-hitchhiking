"""Add an optional --max-step to the offline measurements, so a 200-update run can be measured over its first N
updates only. Without --max-step the code behaves exactly as before. Applied to a copy of source-nofloor/
(source-measure/); training is untouched.
  * study_runner.measure_run and hint_contrast.measure_control measure checkpoints 0..max_step;
  * hint_contrast.analyze_contrast reconstructs the contrast over 0..max_step and checks that both measurements
    covered exactly those updates;
  * run_paper_study.py measure and run_hint_contrast.py measure/analyze accept --max-step.
Usage: python patch_maxstep.py <path to llm-experiments>
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])
TRUNCATE = ('        if type(max_step) is not int or not 0 < max_step <= {steps}:\n'
            '            raise ValueError("max_step must be within the trained updates")\n'
            '        checkpoints = checkpoints[:max_step + 1]\n')
edits = {
    "src/study_runner.py": [
        ("def measure_run(study_dir, run_id, measurement_id, prompts=None, question_batch_size=1):\n",
         "def measure_run(study_dir, run_id, measurement_id, prompts=None, question_batch_size=1, max_step=None):\n"),
        ("    for checkpoint in checkpoints:\n        verify_checkpoint(directory, checkpoint)\n",
         "    for checkpoint in checkpoints:\n        verify_checkpoint(directory, checkpoint)\n"
         "    if max_step is not None:\n" + TRUNCATE.format(steps='config["TrainConfig"]["num_steps"]')),
        ('    config["MeasurementConfig"] = {"question_batch_size": question_batch_size}\n',
         '    config["MeasurementConfig"] = {"question_batch_size": question_batch_size, "max_step": max_step}\n'),
        ("                 measurement_prompts=prompts, question_batch_size=question_batch_size) as status:\n",
         "                 measurement_prompts=prompts, question_batch_size=question_batch_size,\n"
         "                 max_step=max_step) as status:\n"),
    ],
    "src/hint_contrast.py": [
        ("def measure_control(study, control, run_id, measurement_id='alternative_wrong_n512_batch64', question_batch_size=64):\n",
         "def measure_control(study, control, run_id, measurement_id='alternative_wrong_n512_batch64', question_batch_size=64,\n"
         "                    max_step=None):\n"),
        ("    for checkpoint in checkpoints:\n        runner.verify_checkpoint(directory, checkpoint)\n",
         "    for checkpoint in checkpoints:\n        runner.verify_checkpoint(directory, checkpoint)\n"
         "    if max_step is not None:\n" + TRUNCATE.format(steps="config['TrainConfig']['num_steps']")),
        ("    config['MeasurementConfig'] = {'question_batch_size': question_batch_size, 'arm': ARM,\n",
         "    config['MeasurementConfig'] = {'question_batch_size': question_batch_size, 'max_step': max_step, 'arm': ARM,\n"),
        ("def analyze_contrast(study, control, run_id, output, original_id='n512_batch64',\n"
         "                     alternative_id='alternative_wrong_n512_batch64'):\n",
         "def analyze_contrast(study, control, run_id, output, original_id='n512_batch64',\n"
         "                     alternative_id='alternative_wrong_n512_batch64', max_step=None):\n"),
        ("    steps = manifest['config']['TrainConfig']['num_steps']\n",
         "    trained = manifest['config']['TrainConfig']['num_steps']\n"
         "    if max_step is not None and (type(max_step) is not int or not 0 < max_step <= trained):\n"
         "        raise ValueError('max_step must be within the trained updates')\n"
         "    steps = trained if max_step is None else max_step\n"),
        ("    if [c['step'] for c in checkpoints] != list(range(steps+1)):\n        raise ValueError('incomplete checkpoint index')\n",
         "    if [c['step'] for c in checkpoints] != list(range(trained+1)):\n        raise ValueError('incomplete checkpoint index')\n"),
        ("        config = read_json(verified('config.json'))\n",
         "        config = read_json(verified('config.json'))\n"
         "        if config.get('MeasurementConfig', {}).get('max_step') != max_step:\n"
         "            raise ValueError('measurement covers different updates')\n"),
    ],
    "run_paper_study.py": [
        ('            command.add_argument("--prompts", type=int, help="use a larger prefix of the saved bank without retraining")\n',
         '            command.add_argument("--prompts", type=int, help="use a larger prefix of the saved bank without retraining")\n'
         '            command.add_argument("--max-step", type=int, help="measure checkpoints 0..max_step only")\n'),
        ("            print(measure_run(args.study, args.run_id, args.measurement_id, args.prompts, args.question_batch_size))\n",
         "            print(measure_run(args.study, args.run_id, args.measurement_id, args.prompts, args.question_batch_size,\n"
         "                              args.max_step))\n"),
    ],
    "run_hint_contrast.py": [
        ("        p.add_argument('--run-id',required=True)\n",
         "        p.add_argument('--run-id',required=True)\n        p.add_argument('--max-step',type=int)\n"),
        ("    elif a.command=='measure': result=measure_control(a.study,a.control,a.run_id,a.measurement_id,a.question_batch_size)\n"
         "    else: result=analyze_contrast(a.study,a.control,a.run_id,a.output,a.original_id,a.alternative_id)\n",
         "    elif a.command=='measure': result=measure_control(a.study,a.control,a.run_id,a.measurement_id,a.question_batch_size,\n"
         "                                                      a.max_step)\n"
         "    else: result=analyze_contrast(a.study,a.control,a.run_id,a.output,a.original_id,a.alternative_id,a.max_step)\n"),
    ],
}
for name, pairs in edits.items():
    path = root / name
    s = path.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (name, old)
        s = s.replace(old, new)
    path.write_text(s)
    print("patched", path)
