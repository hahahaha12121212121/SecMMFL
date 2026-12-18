# Security and Privacy in Multimodal Federated Learning

[SecMMFL](../README.md) · [Experiments](../README.md#experiments) · [Evaluation guide](../docs/evaluation.md)

This index follows the three protection objectives in our survey. For each paper, identify the participant, the stage of the attack or defense, the modalities involved, and the information that participant can observe or change. The [method index](../README.md#method-index) links to the implementations distributed with SecMMFL.

## Data privacy

A prediction, a gradient, and an aggregate expose different information. The papers below examine how the choice of shared information interacts with the relationships between modalities.

| Study | Setting | Comparison question |
| --- | --- | --- |
| [The Hidden Risk](https://proceedings.mlr.press/v306/ma26t.html) | Membership inference under modality imbalance | How does the information in a single branch differ from that in a fused prediction? |
| [MMGIA](https://www.ijcai.org/proceedings/2025/886) | Gradient inversion with intermodal correlation | How much does information from one modality improve reconstruction of another? |
| [Gradient Inversion of Multimodal Models](https://proceedings.mlr.press/v267/hemo25a.html) | Document question answering | Which parts of a document can be recovered from shared gradients? |
| [DP-FPL](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4431224d3762aa655f0aee4eaf04ff16-Abstract-Conference.html) | Personalized federated prompts | Which local and global components receive privacy protection? |
| [MASA](https://doi.org/10.1109/TMC.2025.3548954) | Modality-aware secure aggregation | What can the aggregation parties observe, and which collusion assumptions matter? |

**Related experiment** · The [membership inference example](../secfl/framework/configs/benchmark/privacy_negative_loss.json) scores a labeled example from the global classifier's output. The evaluator keeps membership labels separate from the information available to the probe.

## Model integrity and robustness

A client can alter training data or the update it sends. After deployment, a change to an input can affect the prediction without changing the model. Comparing these settings requires specifying when the intervention occurs and what the attacker controls.

| Study | Setting | Comparison question |
| --- | --- | --- |
| [FLPoison](https://arxiv.org/abs/2502.03801) | Data and model poisoning in federated learning | How does the same defense perform across different attack capabilities? |
| [Bad-MFL](https://doi.org/10.1109/JIOT.2025.3589136) | Cross-modal backdoors | Does the trigger depend on a combination of modalities? |
| [SABRE-FL](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fe99ca7c293fe083c8fe7e85dce2f814-Abstract-Conference.html) | Federated prompt learning | Which observations allow the server to reject a client update? |
| [GTAE and STRUM](https://doi.org/10.1609/aaai.v40i30.39732) | Text-attributed federated graphs | What changes to the text or graph are permitted during evaluation? |

**Related experiments** · Compare [clean and perturbed updates](../secfl/framework/configs/benchmark/byzantine_sign_flip.json), [two aggregation rules under one attack](../secfl/framework/configs/benchmark/byzantine_trimmed_mean.json), or the effect of an [image feature patch](../secfl/framework/configs/benchmark/backdoor_feature_patch.json) on a joint prediction.

## Protocol, system, and model ownership security

A record of participation, a verified update, and a watermark each support a different claim. The relevant evidence depends on who performs the check and what that party can observe.

| Study | Setting | Comparison question |
| --- | --- | --- |
| [Distributed ledgers for multimodal federated learning](https://doi.org/10.1109/ICDMW60847.2023.00136) | Auditable collaboration in UAV delivery | What does the record establish about the source and processing of an update? |
| [EIFFeL](https://arxiv.org/abs/2112.12727) | Verification under secure aggregation in federated learning | Which conditions can a verifier check while keeping individual updates private? |
| [MFL-Owner](https://doi.org/10.1609/aaai.v39i3.32313) | Watermark-based ownership verification and tracing | What evidence links a model copy to a particular service recipient? |

## Surveys and benchmarks

| Resource | What to look for | Materials |
| --- | --- | --- |
| [Federated Learning on Multimodal Data](https://pmc.ncbi.nlm.nih.gov/articles/PMC10233193/) | How modality distribution and annotation affect the learning problem | [MMFL literature collection](https://github.com/haopr/MMFL) |
| [A Survey of Security Threats in Federated Learning](https://link.springer.com/article/10.1007/s40747-024-01664-0) | How attack objectives differ between training and inference | [Survey resources](https://github.com/Yunhao-Feng/FederatedLearningSurvey) |
| [FedMultimodal](https://arxiv.org/abs/2306.09486) | How data partitioning, feature extraction, and missing modalities shape evaluation | [Code](https://github.com/usc-sail/fed-multimodal) |
| [SoK on Poisoning Attacks and Defenses in Federated Learning](https://arxiv.org/abs/2502.03801) | How to distinguish data poisoning from model poisoning when evaluating defenses | [FLPoison](https://github.com/vio1etus/FLPoison) |

## Aggregation foundations

- [McMahan et al., AISTATS 2017](https://proceedings.mlr.press/v54/mcmahan17a.html) introduce federated averaging. Check how sample counts enter the [local implementation](../secfl/framework/algorithms/fedavg.py).
- [Yin et al., ICML 2018](https://proceedings.mlr.press/v80/yin18a.html) analyze robust distributed learning with coordinate-wise estimators. The [SecMMFL implementation](../secfl/framework/defenses/trimmed_mean.py) trims client model coordinates in a federated simulation.
