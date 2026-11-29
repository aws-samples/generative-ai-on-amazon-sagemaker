# Fine-tune Qwen3-0.6B to route support tickets with tool calls on SageMaker AI

This sample fine-tunes a 0.6-billion-parameter model, `Qwen/Qwen3-0.6B`, on Amazon SageMaker AI training jobs so that it routes customer support tickets to the right department with structured arguments. It then compares the fine-tuned model with the untouched model and with Claude Haiku 5.5 on Amazon Bedrock on accuracy, response time and cost. It is for developers who have to decide between fine-tuning a small model and prompting a large one for a narrow task.

**The decision it answers:** Can a small model, fine-tuned on 3,200 labeled tickets, pick the right tool as often as Claude Haiku 5.5 does when Haiku gets a long prompt with the tool list and the routing rules, and what does each option cost per ticket?

## What the model has to do

A ticket comes in ("I was charged twice, please fix it"). The model answers with one tool call in JSON, for example `route_to_billing` with arguments such as the issue type and the priority. There are 8 tools (`tools.json`). An answer counts as right in two ways:

* **Right tool:** the model picked the correct tool.
* **All args right:** the model picked the correct tool and every argument is correct. This is the stricter score.

## Notebooks

| Notebook | What it does | Needs AWS |
|---|---|---|
| `launch_training_0_6b.ipynb` | The lab, one cell per step in three stages: (1) score the untouched models, (2) fine-tune Qwen3-0.6B with a SageMaker training job, (3) score the fine-tuned model on 200 test tickets in two wording styles and compare accuracy, time and cost. | Yes: SageMaker, S3, CloudWatch Logs |
| `ticket_router_demo_0_6b.ipynb` | A shorter walk through the same story, read from the saved results in this folder: data, prompts, the untouched model, accuracy, speed and cost, loss curves. | No |

## Results

Measured in `us-west-2`. The fine-tuned and untouched Qwen3-0.6B models ran on one `ml.g5.2xlarge` instance (one A10G GPU, $1.515 per hour). Haiku 5.5 ran on Amazon Bedrock. Each set has 200 tickets. "Familiar wording" tickets are worded like the training data. "Rewritten" tickets are the same kinds of requests rewritten by a model in new styles (long email, typos, frustrated, formal, non-native English, indirect). The untouched model and Haiku got the same long prompt (tool list plus routing rules, 9,703 characters). The fine-tuned model got only a short instruction and the ticket.

| Set-up | Right tool, familiar | All args right, familiar | Right tool, rewritten | All args right, rewritten | Median time per ticket | Cost per 1M tickets |
|---|---|---|---|---|---|---|
| Qwen3-0.6B, untouched, long prompt | 86.0% | 53.5% | 64.0% | 41.5% | 0.92 s | $111.36 |
| Claude Haiku 5.5, long prompt | 97.0% | 93.0% | 93.0% | 89.0% | 1.22 s | $472.94 |
| Qwen3-0.6B, fine-tuned, short prompt | 99.5% | 98.0% | 89.0% | 77.5% | 0.86 s | $22.00 |

* Fine-tuning ran one SageMaker training job: 3,200 training tickets, 3 epochs, LoRA on a 4-bit base model (QLoRA). The job was billed for 815 seconds, $0.34. It waited about 20 minutes for a GPU first, which is not billed.
* The 95% ranges for "all args right, familiar" (bootstrap over the 200 tickets) are 96.0 to 99.5 for the fine-tuned model, 89.5 to 96.0 for Haiku, and 46.5 to 60.0 for the untouched model. `results_qwen3_06b/scorecard.json` has the ranges for every column.
* Time is the median seconds from sending one ticket to receiving the full answer, one ticket at a time, on the familiar-wording set.
* Cost for the Qwen models assumes the instance is busy all hour: the instance price divided by the measured tickets per hour. At lower traffic the cost per ticket is higher. Haiku cost is the on-demand token price at the time of the run times the tokens Bedrock reported (about 3,800 input tokens per ticket with the long prompt).

**What these results do not show.** They come from one training run and one scoring run per set-up, on 200 tickets per set. The tickets come from the synthetic Bitext dataset, and the correct answers follow the rules in `src/build_dataset.py`, so the scores show how well each model learns or follows those rules, not how a model does on real tickets. On rewritten tickets the fine-tuned model scores lower than Haiku (77.5% against 89.0% all args right). We did not measure other seeds, other base models, other Haiku prompts, or traffic levels.

## Before you run

1. **Create the data.** The `data/` folder is not in this sample (see [Data and licenses](#data-and-licenses)). Create it from the Bitext dataset:

   ```bash
   pip install datasets
   python src/build_dataset.py --out data --n 4000
   # 3,200 train + 400 validation + 400 test tickets (80/10/10), seed 42
   python src/build_ood_testset.py --test data/test.jsonl --out data/test_ood.jsonl --limit 200
   # 200 rewritten tickets; calls a Bedrock model (default us.anthropic.claude-opus-5-5 in us-west-2)
   ```

   A model writes the rewritten tickets, so a new `test_ood.jsonl` is not identical to the one behind the saved results, and rewritten-wording scores from your own run will differ a little.

2. **Check your account.**
   * Region `us-west-2` (the notebooks set it in step 1).
   * A SageMaker execution role. In SageMaker Studio the notebook finds it. Elsewhere, set `SAGEMAKER_ROLE_ARN` to the role ARN before you start Jupyter.
   * Training job quota for one `ml.g5.2xlarge` instance.
   * Amazon Bedrock model access is needed only for `build_ood_testset.py` and for re-running Haiku. The notebooks themselves do not call Bedrock: Haiku's scores are read from `results_haiku_rerun/haiku_rerun.json`.

3. **Install** the notebook libraries in the environment that runs Jupyter: `sagemaker` 3.x (the run above used 3.28.0), `boto3`, `pandas`, `matplotlib`. The jobs install their own libraries from `src/requirements.txt` and `src/requirements-eval.txt`.

## Run the lab notebook

Open `launch_training_0_6b.ipynb` in the sample folder. Three cells start GPU jobs. Each has a switch at the top:

| Switch | `True` starts | Time | Cost |
|---|---|---|---|
| `RUN_TRAINING` | the fine-tuning job | about 13 minutes of GPU time, plus any wait for a GPU | about $0.34 |
| `RUN_EVAL` | two scoring jobs (familiar and rewritten wording) | about 35 minutes of GPU time in all, plus any wait | about $0.90 |

The switches are `False` in the saved notebook. With `False`, a cell looks in your account for a finished job from an earlier run (names that start with `ticket-router-q06-`) and reports it. **To run your own jobs, set both switches to `True`.** With the switches `False` and no earlier job in your account, the cell stops with an error.

Step 4 reads the saved results in `results_qwen3_06b/` and `results_haiku_rerun/`. Steps 13 and 14 read the results of the scoring jobs you ran and add Haiku's saved results. The notebook creates no endpoints. To clean up, delete the S3 prefix `ticket-router-demo/` in your default SageMaker bucket.

## Layout

| Path | What |
|---|---|
| `launch_training_0_6b.ipynb`, `ticket_router_demo_0_6b.ipynb` | the two notebooks |
| `src/train.py` | the training job: LoRA/QLoRA supervised fine-tuning with `trl` |
| `src/evaluate.py` | the scoring job: accuracy with 95% ranges, response time, cost; also builds the routing-rules prompt |
| `src/build_dataset.py`, `src/build_ood_testset.py` | create `data/` from the Bitext dataset |
| `src/requirements.txt`, `src/requirements-eval.txt` | libraries the two jobs install |
| `tools.json` | the 8 tools the model chooses from |
| `results_qwen3_06b/` | saved scoring results of the run behind the tables above |
| `results_haiku_rerun/haiku_rerun.json` | saved Haiku 5.5 results; `haiku_rerun/haiku_rerun.py` is the script that produced them |
| `qwen3_06b/state.json` | job names, times and billed seconds of that run (account number removed) |

## Data and licenses

* **Code:** the license of this repository (MIT-0).
* **Qwen3-0.6B:** Apache-2.0, downloaded from the Hugging Face Hub by the training job.
* **Tickets:** built from the [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), which is published under CDLA-Sharing-1.0. This sample does not include a copy of the derived files; `build_dataset.py` creates them on your machine. The saved result files and notebook outputs show a few example tickets.
* **Claude Haiku 5.5 and the rewrite model:** used through Amazon Bedrock under its terms.
