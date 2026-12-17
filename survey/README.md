# Security in multimodal federated learning

[SecMMFL](../README.md) · [Experiments](../README.md#experiments) · [Evaluation guide](../docs/evaluation.md)

Use this reading list to compare **what an adversary can observe or change**. A client that controls its own training examples, a server that sees updates, and an observer that sees predictions have different capabilities. The links below lead to original publications or author resources. The [method index](../README.md#method-index) lists the implementations included in SecMMFL.

## Surveys and benchmarks

| Resource | What to look for | Materials |
| --- | --- | --- |
| [Federated Learning on Multimodal Data](https://pmc.ncbi.nlm.nih.gov/articles/PMC10233193/) | How modality distribution and annotation affect the learning problem | [MMFL literature collection](https://github.com/haopr/MMFL) |
| [A Survey of Security Threats in Federated Learning](https://link.springer.com/article/10.1007/s40747-024-01664-0) | How attack objectives differ between training and inference | [Survey resources](https://github.com/Yunhao-Feng/FederatedLearningSurvey) |
| [FedMultimodal](https://arxiv.org/abs/2306.09486) | How data partitioning, feature extraction, and missing modalities shape evaluation | [Code](https://github.com/usc-sail/fed-multimodal) |
| [SoK on Poisoning Attacks and Defenses in Federated Learning](https://arxiv.org/abs/2502.03801) | How to distinguish data poisoning from model poisoning when evaluating defenses | [FLPoison](https://github.com/vio1etus/FLPoison) |

## Integrity and robustness

| Work | Setting | Question to ask |
| --- | --- | --- |
| [Bad-MFL](https://ieeexplore.ieee.org/abstract/document/11080282) | Cross-modal backdoors | Does the trigger depend on a combination of modalities? |
| [SABRE-FL](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fe99ca7c293fe083c8fe7e85dce2f814-Abstract-Conference.html) | Federated prompt learning | Which client updates can the server reject, and what information does rejection require? |
| [GTAE and STRUM](https://doi.org/10.1609/aaai.v40i30.39732) | Text-attributed federated graphs | Which text and graph changes are permitted at evaluation time? |

**Try a related experiment.** The [feature patch example](../secfl/framework/configs/benchmark/backdoor_feature_patch.json) changes one modality. Inspect the eligible test population before comparing its attack success rate to a cross-modal trigger study.

## Privacy and ownership

| Work | Setting | Question to ask |
| --- | --- | --- |
| [The Hidden Risk](https://proceedings.mlr.press/v306/ma26t.html) | Membership inference under modality imbalance | What information does a modality-specific score add to the joint prediction? |
| [Gradient Inversion of Multimodal Models](https://proceedings.mlr.press/v267/hemo25a.html) | Reconstruction from gradients | Which parts of a document can be inferred from shared gradients? |
| [DP-FPL](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4431224d3762aa655f0aee4eaf04ff16-Abstract-Conference.html) | Private personalized prompts | Which components receive local or global privacy protection? |
| [MFL-Owner](https://doi.org/10.1609/aaai.v39i3.32313) | Watermark-based ownership verification | What counts as a successful ownership claim, and how often is it falsely accepted? |

**Try a related experiment.** The [negative-loss example](../secfl/framework/configs/benchmark/privacy_negative_loss.json) gives the probe model outputs and candidate labels. The probe receives no gradients. Its AUC measures membership discrimination and cannot quantify reconstruction quality.

## Aggregation foundations

- [McMahan et al., AISTATS 2017](https://proceedings.mlr.press/v54/mcmahan17a.html) introduces federated averaging. Check how sample counts enter the [local implementation](../secfl/framework/algorithms/fedavg.py).
- [Yin et al., ICML 2018](https://proceedings.mlr.press/v80/yin18a.html) analyzes robust distributed learning with coordinate-wise estimators. The [SecMMFL implementation](../secfl/framework/defenses/trimmed_mean.py) trims client model coordinates in a federated simulation.
