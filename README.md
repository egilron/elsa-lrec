# ELSA classification through fine-tuning decoder models
Example code for training and inference as described in our paper for LREC 2026. Our code is based on the Hugging Face example code, and we retain their copyright information. We added text processing, evaluation and logging.

## LREC 2026 Paper
[Entity-Level Sentiment Analysis with Sentence Relevance Detection](https://aclanthology.org/2026.lrec-1.638/)

The repository as published with the paper is commit [4c2a265](https://github.com/egilron/elsa-lrec/tree/4c2a2659f647d002e23d5621244038178d2cbfa8). AI-assisted changes since then:
- `src/pairwise.py`: the default column names for the inference split now match the datasets. Before, the pc demo stopped at an assertion.
- `src/sft_inference.py`: `--dataset` is required (it defaulted to the fulltext dataset), and the SFT run script passes its `DATASET`. The three labels are set in the code instead of being read from the gold labels, and evaluation errors are now printed.
- `src/pairwise.py` and `src/sft.py` start wandb only with `--report_to wandb`.
- The run scripts take tokens from the environment, not from fixed paths.
- `requirements.txt` lists only the packages the code imports.
- The notebooks are reduced to the ELSA analyses. The logs they read are in `our_runs/`.

## Requirements
- Python 3.10 and a GPU. We ran on one 64GB (AMD) GPU.
- The packages in [requirements.txt](requirements.txt), with **TRL 0.13.0**. `src/sft.py` is written for how TRL 0.13 applies a `formatting_func` (the gemma chat turns) and `DataCollatorForCompletionOnlyLM` (loss on the answer only). Later TRL versions prepare datasets with `prompt` and `completion` columns differently, and `DataCollatorForCompletionOnlyLM` is deprecated and due to be removed in TRL 0.20.0. `src/pairwise.py` also runs with TRL 0.13.0.
- Access to the gemma models, which are gated on the Hugging Face Hub. You need an account that has accepted the gemma licence, and its token: set `HF_TOKEN`, or log in once with `hf auth login`. See the comments at the top of the run scripts.

Our runs used LUMI's `pytorch/2.5` module: torch 2.5.1 with ROCm 6.2, TRL 0.13.0 and Python 3.10.
On CPU, with a tiny stand-in model, both run scripts also run end to end with torch 2.7.1, TRL 0.13.0 and the newest versions of the other packages that `requirements.txt` allowed in December 2026 (transformers 4.57.6, peft 0.21.3, accelerate 1.15.0, datasets 5.0.1). That test did not cover GPUs or 4-bit quantization.

We have not tested TRL 0.13.0 with transformers 5, so `requirements.txt` keeps transformers 4.x. Transformers 4.x has known security advisories that are fixed only in transformers 5. Use the code only with models you trust.

## ELSA classification through pairwise comparison (pc)
### Datasets
The ELSA dataset is obtained from `https://github.com/ltgoslo/ELSA`.
We provide four versions with different text extraction methods, under `datasets/elsa_4splits`:
```
elsa_4splits_01_fulltext.dataset            Entire review text included
elsa_4splits_02_pred-rel-sentences.dataset  Relevant sentences only
elsa_4splits_03_pred-rel-spans.dataset      Span from the first to the last relevant sentence
elsa_4splits_04_ent2ent.dataset             Sum of spans from a sentence where the entity is mentioned to where another entity is mentioned
```
In `02` and `03`, relevance is predicted only for the test texts (the `inference` split). The train and dev texts use the gold relevant sentences.

Each text ends with the label to score: `Positive`, `Neutral` or `Negative`. The splits are:
- `train` (3816 pairs) and `dev` (648 pairs), for RewardTrainer. `chosen` is the prompt ending with the true label, and `rejected` is the same prompt ending with one of the other two labels. Each entity has two pairs.
- `test` (494 pairs, not in `02`): pairs for the test entities, in the same format. The scripts do not use this split.
- `inference` (741 rows): each of the 247 test entities three times, once with each label, in `text`. The columns `elsa_id` and `true_sentiment_3` give the entity and its true label. This is the split that is scored.

### Run fine-tuning
Run `bash run_scripts/PC_gemma2-2b-demo.sh` from the repository root. It fine-tunes google/gemma-2-2b on the ent2ent version for 2 epochs with QLoRA (4-bit, LoRA r 16, alpha 32), with the settings of one of our gemma-2-2b runs.

`src/pairwise.py` trains a reward model with TRL's `RewardTrainer`: the model learns to give `chosen` a higher score than `rejected`. The loss on `dev` is computed after every epoch. RewardTrainer drops pairs that are longer than `--max_length` tokens (4096 in the demo) without saying so.

After every epoch, a callback scores each text of the `inference` split with the model being trained, which is 4-bit quantized. For each entity, the label whose text gets the highest score is the prediction.

### Evaluation
The run writes:
- `pc_f1_scores.txt`: one JSON line per evaluation, with F1 per class, weighted average F1 and timing. The last epoch is evaluated twice, after the epoch and in the final `trainer.evaluate()`, so it has two lines.
- `inference/<run>_epoch_<N>_step<K>.json`: the true and the predicted label of each test entity.
- `finetuned/<run>/`: a checkpoint per epoch, and the final LoRA adapter in `final/`.

`analyses_pc.ipynb` shows the F1 per epoch and the confusion matrices of a run. By default it reads our demo run `DEMO_1127_11`: `our_runs/pc_f1_scores.txt` and `inference/DEMO_1127_11_epoch_{1,2}.json`. That run was made with an earlier version of `src/pairwise.py`, which named the prediction files `<run>_epoch_<N>.json`.

## ELSA classification through SFT
### Datasets
The same four text versions in conversational format, under `datasets/SFT_individual`: `elsa_{fulltext,ent2ent,relsents,relspan}_SFT_0sh_norw_p4nn.dataset`.
Each has the splits `train` (1908), `dev` (324) and `test` (247), with the columns `prompt` (a Norwegian prompt with the entity and the text), `completion` (the label: `Positivt`, `Nøytralt` or `Negativt`) and `id`.
As for pc, relevance in `relsents` and `relspan` is predicted only for the test texts.

### Run fine-tuning
`run_scripts/SFT-elsa-fulltext-0shot-5e5lin_gemma-2-9b-it_bs1-ep22-r128-a256-s304.sh` is the script of one of our runs: gemma-2-9b-it on the fulltext version, seed 304. It first runs `src/sft.py`, which fine-tunes the model with TRL's `SFTTrainer` and QLoRA, with the loss on the answer only. It then runs `src/sft_inference.py` for every saved checkpoint, on the dev split and then on the test split.

**The script is written for a SLURM job on LUMI.** It sources `~/.bashrc`, loads LUMI's `pytorch/2.5` module, and stops at the first error (`set -o errexit`). It also uses `scontrol` to find its own file name when it runs under SLURM. On another machine, remove the `source` and `module` lines and use an environment made from `requirements.txt`. Set `HF_HOME` to a folder with room for the model.

**The file name sets the hyperparameters.** `src/parse_bashparams.py` reads them from the script's file name:
- the part between the last two `_` is the model (`gemma-2-9b-it`, loaded as `google/gemma-2-9b-it`);
- the last part gives the batch size (`bs1`), number of epochs (`ep22`), LoRA r (`r128`), LoRA alpha (`a256`) and seed (`s304`);
- the first part only describes the run. The dataset, learning rate and other settings are set inside the script.

To change these settings, copy the script under a new name. The output directory is also named after the script.

### Evaluation
The run writes:
- `sft_logging.txt`: timing after every epoch and once more at the end, from `src/sft.py`.
- `sft_f1_scores.txt`: one JSON line per checkpoint and split, with F1 per class and weighted average F1, from `src/sft_inference.py`. The generated answer (at most 3 tokens) is mapped to a label: answers containing "posi" become `Positivt`, answers containing "nega" become `Negativt`, and all others `Nøytralt`.
- `inference/<run>+<checkpoint>+<split>.json`: the generated answers. `src/sft_inference.py` skips checkpoints that already have this file.
- `finetuned/<run>/checkpoint-<step>/`: a LoRA checkpoint per epoch.

`analyses_sft.ipynb` plots dev and test F1 per checkpoint. For each run, it picks the checkpoint with the best dev F1 and reports its test F1, then the mean and standard deviation over seeds. By default it reads the logs of our 12 gemma-2-9b-it runs in `our_runs/`.

## Logs of our runs
`our_runs/` holds log lines from our runs, so that the notebooks can run without new results:
- `pc_f1_scores.txt`: the demo run `DEMO_1127_11`. It was written by an earlier version of `src/pairwise.py`, which logged fewer fields, to a file named `f1_scores.txt`.
- `sft_f1_scores.txt` and `sft_logging.txt`: our 12 SFT runs, the four text versions with seeds 304, 314 and 324. The settings are in the run names (`SFT-elsa-<text version>-0shot-5e5lin_gemma-2-9b-it_bs1-ep22-r128-a256-s<seed>`).

## Licences
The material this repository builds on comes with these licences:
- **Code:** `src/pairwise.py` and `src/sft.py` are adapted from example scripts of Hugging Face's [TRL](https://github.com/huggingface/trl) library. They keep their copyright headers and are licensed under the [Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0).
- **Data:** the datasets under `datasets/` are derived from [ELSA](https://github.com/ltgoslo/ELSA), which is distributed under the MIT licence. ELSA annotates texts from [NoReC_fine](https://github.com/ltgoslo/norec_fine), which are drawn from the Norwegian Review Corpus [NoReC](https://github.com/ltgoslo/norec). NoReC and NoReC_fine are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): the texts may be shared and adapted for non-commercial purposes, with credit to the source. Their READMEs add that machine-learned models and similar resources created from the data can also be used commercially. Credit NoReC with [Velldal et al. (LREC 2018)](http://www.lrec-conf.org/proceedings/lrec2018/pdf/851.pdf) and NoReC_fine with [Øvrelid et al. (LREC 2020)](https://www.aclweb.org/anthology/2020.lrec-1.618/).
- **Models:** the gemma models that the run scripts download are subject to Google's [Gemma Terms of Use](https://ai.google.dev/gemma/terms), which also cover models fine-tuned from them.
