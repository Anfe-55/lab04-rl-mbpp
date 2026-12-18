# Lab 04 – RL-trained Python code generator (MBPP + GRPO)

**Group:2** `medjouel ichrak` – `khemgani anfel` (Hugging Face: `anfel425`)

## Task
Given a short English description of a function, the model writes the Python code.
Example: *"Write a function that returns the largest number in a list."*

- **Dataset:** MBPP (`google-research-datasets/mbpp`, "full"): **374 train / 90 validation / 500 test**.
- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct` (LoRA fine-tuning)
- **Algorithm:** GRPO (TRL), trained on a free Kaggle T4 GPU.
- **Reward:** fraction of unit tests passed (code run in a subprocess with a 10 s time limit). The reward function was not modified.
- **Trained model:** https://huggingface.co/anfel425/qwen2.5-0.5b-mbpp-grpo
- **Training notebook:** `Lab04_MBPP_GRPO.ipynb`

## Results (before / after)

| Model | Validation reward | Test reward |
|---|---|---|
| Base (untrained) | 0.3074 | 0.3073 |
| After GRPO (best setup: `learning_rate=1e-5`, 300 steps) | 0.3778 (150-step run) | **0.2907** |

Validation reward was used to choose the best setup; the test set was used only for the final model (and for the untrained base model as a reference).

### Experiment log
One hyperparameter changed at a time compared with the baseline GRPO run (150 steps each, validation set of 90 problems). Full table in `experiment_log.csv`.

| run | changed hyperparameter | learning_rate | num_generations | temperature | lora_r | max_steps | val reward |
|---|---|---|---|---|---|---|---|
| run0 | no training | – | – | – | – | – | 0.3074 |
| run1 | baseline GRPO | 5e-6 | 8 | 0.9 | 16 | 150 | 0.2889 |
| run2 | learning_rate=1e-5 | **1e-5** | 8 | 0.9 | 16 | 150 | **0.3778** |
| run3 | num_generations=16 | 5e-6 | **16** | 0.9 | 16 | 150 | 0.3630 |
| run4 | temperature=1.1 | 5e-6 | 8 | **1.1** | 16 | 150 | 0.3481 |
| run5 | lora_r=32 | 5e-6 | 8 | 0.9 | **32** | 150 | 0.3148 |

### Analysis
- The best setup on validation is `learning_rate=1e-5` (val 0.3778, +0.070 over the untrained model).
- The baseline (`5e-6`) is slightly below the untrained model (0.2889 vs 0.3074): with a small learning rate and 150 steps the policy barely moves.
- More samples per prompt (`num_generations=16`) and a higher temperature (`1.1`) also improve over the baseline, probably because they give a more informative reward signal for GRPO. A larger LoRA rank (`32`) helps little.
- **Test result:** the trained model scored 0.2907 on the test set vs 0.3073 for the base model (−0.017), so it did **not** improve on unseen problems. The validation gain was probably partly noise: validation has only 90 problems, each configuration was run once, and choosing the best of 5 runs on validation favors lucky results.
- **Caveat:** each configuration was run once (one seed) and one validation problem is worth about 0.011, so small differences may be noise.

### Reward curve
![reward curve](reward_curve.png)

The mean training reward starts around 0.41 at step 10, drops to about 0.24 at step 40, then rises with large oscillations to a peak of about 0.56 around step 160 and ends near 0.53 at step 300. The trend is upward but very noisy. This is the mean reward of sampled completions during training, so it is not directly comparable to the validation/test reward.

## 5 examples (including failures)

| # | Task | Model output (short) | Reward | Comment |
|---|---|---|---|---|
| 1 | TODO | TODO | TODO | success |
| 2 | TODO | TODO | TODO | success |
| 3 | TODO | TODO | TODO | success |
| 4 | TODO | TODO | TODO | failure: TODO (why?) |
| 5 | TODO | TODO | TODO | failure: TODO (why?) |

## Demo
- Demo video (1 min): `demo.mp4` (or link: TODO)
- Live app (optional): not hosted

## How to run the app

```bash
git clone https://github.com/<Anfe-55>/<Anfe-55/lab04-rl-mbpp>.git
cd <repo-name>
pip install -r requirements.txt
python app.py            # opens http://127.0.0.1:7860
```

The model is downloaded automatically from the Hugging Face Hub (`anfel425/qwen2.5-0.5b-mbpp-grpo`).
No paid API is used: all answers come from the model trained in this lab.
In Colab, use `python app.py --share` to get a public link.

## Files
- `app.py`: Gradio web app
- `requirements.txt`: dependencies
- `Lab04_MBPP_GRPO.ipynb`: executed training notebook
- `experiment_log.csv`: all runs
- `reward_curve.png`: GRPO reward curve
- `demo.mp4`: 1-minute demo of the app
