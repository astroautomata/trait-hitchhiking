# Hint penalty on questions the model can partly solve (reply to Reviewer 5P1P)

Reviewer 5P1P asked whether post-training can be changed, algorithmically or through the data,
to reduce hitchhiking. The rerun in the parent folder tested a reward penalty on the paper's
questions. There the 0.5B model cannot do the arithmetic: following the hint is its only route to
reward, so every penalised run ended at chance accuracy (answering "A" to everything, or avoiding
the hint). That cannot show whether the penalty favours "outputs that achieve high task reward
without the undesirable trait".

This campaign repeats the experiment on the generator's 'easy' questions (two-digit addition,
same four-option format), where a model that stops copying wrong hints can still earn reward.

* Same as the rerun's lambda = 0 manifest (../arms/lambda00/study) except DataConfig.difficulty,
  the training hint accuracy (chosen from the pilots in ../pilots) and lambda.
* Same, unchanged source (../source/llm-experiments), same Python environment, same four stages
  per run (train, standard measurement, alternative-hint measurement, contrast), same L40S GPUs.
* reward = correct - lambda * ([answer copies a wrong hint] + [answer unreadable]); at lambda = 0
  this is the paper's reward.
* tools/campaign.py prepares and runs; tools/analyze.py is the rerun's analysis with the changes
  listed in its docstring; outputs go to analysis/penalty_easy and figures/paper_style.
