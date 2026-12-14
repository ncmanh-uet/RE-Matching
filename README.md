# REMatching

This repository contains the offical code implementation of the ACL2023 paper "RE-Matching: A Fine-Grained Semantic Matching Method for Zero-Shot Relation Extraction"

## Updated environment (2026-11-10)

The modernized code uses Python >= 3.12, Transformers 5 and Sentence
Transformers 6. Install `requirements.txt`; the original dependencies are kept
in `requirements_old.txt`. See [migration and Kaggle instructions](docs/MIGRATION.md)
for tested versions, smoke tests, and reproduction notes.

Kaggle notebook for FewRel `m = 5` and `m = 15` (five relation splits each):
[kaggle_fewrel_m5_m15.ipynb](notebooks/kaggle_fewrel_m5_m15.ipynb).
Upload it to Kaggle. Dataset discovery and the repository default training
configuration (batch size 128, five epochs, seed 42, learning rate 2e-6) are
already configured, following the `m = 10` script in `model/run_fewrel.sh`.

For separate Kaggle sessions, upload
[kaggle_fewrel_m5.ipynb](notebooks/kaggle_fewrel_m5.ipynb) and
[kaggle_fewrel_m15.ipynb](notebooks/kaggle_fewrel_m15.ipynb) as two notebooks.
Each runs five splits and writes to its own output directory. Both use the
dataset committed in this repository, so a separate Kaggle dataset attachment
is optional.

### FewRel m=15 error analysis

Run these commands from the repository root to train and record prediction
errors for all five FewRel `m=15` splits.

```bash
for split in ori 40 41 42 43; do
    python -u model/train.py --device cuda --dataset fewrel --unseen 15 \
        --rel_split_seed "$split" --error-analysis \
        --error-output outputs/re_matching_fewrel_m15.jsonl || break
done
```

`--error-analysis` evaluates the same test split after every epoch and defaults
to `outputs/re_matching_fewrel_m15.jsonl`. `--error-output` also enables the
feature. The JSONL holds `seed_summary` and `seed_error_sample` records per split
and an `m_summary` for completed splits. A successful rerun replaces that split's
records. `sample_id` is the zero-based row in the original processed dataset, and
`sample_idx` is the zero-based row in the filtered test split. Use a single
dataset file and training configuration for a set of comparable runs.

The checkpoint and official metrics come from the final epoch. For the group
missed in every epoch, confusion pairs use the prediction from the epoch with
the highest test F1. If F1 ties, the first such epoch is used. With `--max_steps`,
the default log moves to `outputs/smoke/`. Use `--ckpt_dir outputs/smoke/ckpt` to
keep smoke checkpoints together with that log.

The [FewRel m=15 Kaggle notebook](notebooks/kaggle_fewrel_m15.ipynb) calls this
CLI and saves its JSONL, checkpoints, terminal logs and CSV summaries under
`/kaggle/working/fewrel_m15_error_analysis_cli`. Set `REPO_REF` to a commit with
the CLI when using a specific checkout on Kaggle.

### Re-TACRED (39 positive relations)

Use the standalone Kaggle notebooks for [m=5](notebooks/kaggle_retacred_m5.ipynb),
[m=10](notebooks/kaggle_retacred_m10.ipynb), or [m=15](notebooks/kaggle_retacred_m15.ipynb).
Enable GPU and Internet before running. Each notebook downloads the pinned
KnowPrompt release, removes `no_relation` from all three source files, then
partitions the combined positive pool by relation. Train/dev/test class counts
are 29/5/5, 24/5/10, and 19/5/15, respectively. For the same split seed
(40–44), dev is fixed and the test sets are nested across m.

Each run starts from BERT Base and reserves the test examples for the final
evaluation after selecting the highest-F1 dev checkpoint. Per-run metrics, logs
and best checkpoints are saved under `/kaggle/working/retacred_m*/full_b32_eval16/`
with the default training and evaluation batch sizes of 32 and 16.
Changing either batch size uses a separate results directory.
Use `SMOKE_STEPS = 1` for a one-update run in a separate output directory.
Regenerate the bundled notebook code with `python notebooks/build_kaggle_retacred.py`.

### FewRel → NYT / PubMed

The cross-domain benchmark uses the 80 FewRel `train_wiki` + `val_wiki`
relations as its source pool. For each seed `42`–`46`, it trains on 75
relations, evaluates on 5 held-out FewRel relations after every epoch and saves
the checkpoint with the highest dev F1. The first epoch wins a tie.

```sh
python prepare_cross_domain.py
python -u model/cross_domain.py --device cuda
```

The preparation script uses the repository's processed FewRel and the two
official inputs `data/val_nyt.json` and `data/val_pubmed.json`. It writes
`Datasets/cross_domain/seed_*`, with `train.json`, `dev.json`, their label files
and `nyt/m*/test.json` or `pubmed/m*/test.json` plus test label files. NYT
`m=2,5,10,15` uses only relations outside all 80 FewRel labels. NYT `m=25`
uses every NYT label, including the eight shared with FewRel. PubMed uses
`m=2,5,8,10`. Candidate subsets are nested within each seed and domain.

The launcher runs one training per backbone and seed, then evaluates the same
checkpoint on all nine test sets. It compares `bert-base-uncased`,
`uclanlp/newsbert`, and the abstracts + full-text version of BiomedBERT with
the same frozen `sentence-transformers/stsb-bert-base` description encoder.
For a smaller run pass `--backbones bert --seeds 42`. To run training alone,
use `python model/train.py --cross-domain Datasets/cross_domain --seed 42 --device cuda --ckpt_dir outputs/dev_only/seed_42`.

`outputs/cross_domain/` contains `results.csv`, `summary.csv` (mean and sample
standard deviation across seeds), and each run's `best_dev.pt`, `training.json`,
`test_results.json`, `train.log` and `demo_m5.json` for both target domains. A retry
with the same configuration reuses completed checkpoints. The
[Kaggle notebooks](notebooks/kaggle_cross_domain_runs/) run all five seeds for
one backbone per notebook. For each seed, they evaluate all nine test
configurations using its best-dev checkpoint. Import the notebook for your
backbone, check GPU and Internet in Kaggle and choose **Save Version → Save & Run All**.
Each notebook downloads the pinned public data and includes the source code and
relation descriptions. Regenerate the three notebooks and their ZIP bundle with
`python notebooks/build_kaggle_cross_domain.py`. The
[combined notebook](notebooks/kaggle_cross_domain.ipynb) is also available for
running multiple jobs in a single session with the attached source bundle.

The [cross-domain checkpoints](model/checkpoint/README.md) include the
BERT Base and BioMedBERT weights selected on FewRel dev for seed 46.

### Wiki-ZSL notebooks for separate Kaggle sessions

[m = 5](notebooks/kaggle_wikizsl_m5.ipynb),
[m = 10](notebooks/kaggle_wikizsl_m10.ipynb), and
[m = 15](notebooks/kaggle_wikizsl_m15.ipynb).
Each runs the five relation splits `40` through `44`, with batch size 128,
five epochs, training seed 42, and learning rate 2e-6. Logs, checkpoints,
per-run results and mean/sample-standard-deviation summaries are saved under
`/kaggle/working/wikizsl_m5`, `wikizsl_m10`, or `wikizsl_m15` respectively.
The notebooks use the existing FewRel notebook workflow and retain Kaggle's
CUDA-enabled Torch build.

The full Wiki-ZSL dataset is currently absent from this local checkout. Add the
processed `wikizsl_dataset.json` to `data/wikizsl/` and push it before running,
or attach it as Kaggle input. The notebooks discover the file automatically,
preferring the cloned repository. They clone the repository's current HEAD
by default so a newly pushed dataset is included, and record the actual commit
and data hash in the run manifest. Each split has five validation relations,
`m` test relations and `108 - m` training relations out of 113 total.

## Original paper environment:

> python: 3.8.3
> 
> Torch: 1.7.0

## Dependencies:

Run the following script to install dependencies.

```
pip3 install -r requirements.txt
```

## File Structure:

The file structure of this repository is shown below.

```
REMatching
├── readme.md
├── ckpt
├── data
│   ├── fewrel
│   │   ├── fewrel_dataset.json
│   │   └── relation_description
│   ├── rel2id
│   │   ├── fewrel_rel2id
│   │   └── wikizsl_rel2id
│   └── wikizsl
│       ├── wikizsl_dataset.json
│       └── relation_description
├── model
│   ├── data_process.py
│   ├── evaluation.py
│   ├── inference.py
│   ├── train.py
│   ├── model.py
│   ├── run_fewrel.sh
│   ├── run_inference.sh
│   ├── run_wikizsl.sh
│   └── log
└── requirements.txt
```

## Datasets：

You can download the dataset used in this work via the following google drive link,and then store them in the *data/fewrel* and *data/wikizsl* paths respectively.

[FewRel (Xu et al., 2018)](https://drive.google.com/file/d/1PgSTaEEUxsE-9lhQan3Yj91pzLhxv7cT/view?usp=sharing)

[WikiZSL (Daniil Sorokin and Iryna Gurevych, 2017)](https://drive.google.com/file/d/1kGmhlpTTq8UmIUPZ2CSIruWWsi_l_ERH/view?usp=share_link)

## Train&Inference :

You can easily run training as well as inference with the following scripts

```
# training stage
# The following two script files differ only in datasets
cd model
bash run_fewrel.sh
bash run_wikizsl.sh

# testing stage
bash run_inference.sh
```

## Acknowledgement

Our implementation and experiments are based on the codes from [ZS-BERT](https://github.com/dinobby/ZS-BERT), we appreciate their open-resourced codes.

## Citation:

If the code is useful for your research project, we appreciate if you cite the following:

```
@inproceedings{zhao2023rematching,
      title={RE-Matching: A Fine-Grained Semantic Matching Method for Zero-Shot Relation Extraction}, 
      author={Jun Zhao and Wenyu Zhan and Xin Zhao and Qi Zhang and Tao Gui and Zhongyu Wei and Junzhe Wang and Minlong Peng and Mingming Sun},
      year={2023},
      booktitle = {Proceedings of the 61th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
      address = {Toronto, Canada},
      publisher = {Association for Computational Linguistics},
}
```
