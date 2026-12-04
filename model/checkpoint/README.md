# Cross-domain checkpoints

The [checkpoint release](https://github.com/ncmanh-uet/RE-Matching/releases/tag/cross-domain-checkpoints-v1)
contains the BERT Base and BioMedBERT weights for seed 46. Both models were
trained on 75 FewRel relations. Each checkpoint was selected by F1 on the
five held-out FewRel relations and comes from epoch 5.

- **BERT Base** ([weights](https://github.com/ncmanh-uet/RE-Matching/releases/download/cross-domain-checkpoints-v1/bert-seed46-best_dev.pt),
  [metadata](https://github.com/ncmanh-uet/RE-Matching/releases/download/cross-domain-checkpoints-v1/bert-seed46-best_dev.pt.json)).
  FewRel dev F1 was 94.34%.
- **BioMedBERT** ([weights](https://github.com/ncmanh-uet/RE-Matching/releases/download/cross-domain-checkpoints-v1/biomedbert-seed46-best_dev.pt),
  [metadata](https://github.com/ncmanh-uet/RE-Matching/releases/download/cross-domain-checkpoints-v1/biomedbert-seed46-best_dev.pt.json)).
  FewRel dev F1 was 80.37%.

Download both files for a model and keep them in the same directory. The
metadata filename is the weight filename with `.json` appended.
[Executed Kaggle notebooks](../../executed_notebooks/kaggle_cross_domain_runs/)
contain the training and evaluation logs.
