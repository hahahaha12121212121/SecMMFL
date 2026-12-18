# SecMMFL

**Security and Privacy in Multimodal Federated Learning**

[Research areas](#research-areas) · [Paper index](survey/README.md) · [Experiments](#experiments) · [Quick start](#quick-start) · [Evaluation guide](docs/evaluation.md)

SecMMFL is the research framework accompanying our survey on security and privacy in multimodal federated learning. It connects threat models, attacks, and defenses with evaluation protocols for comparing methods under the same assumptions.

What can a participant learn from a shared update? How can a change to one modality affect a fused prediction? Which checks remain possible when individual updates are hidden? These questions guide the [paper index](survey/README.md) and the [comparison criteria](docs/evaluation.md#comparison-criteria).

## Research areas

| Protection objective | Topics covered in the survey |
| --- | --- |
| [Data privacy](survey/README.md#data-privacy) | Membership and property inference, input and label recovery, selective sharing, differential privacy, and secure aggregation |
| [Model integrity and robustness](survey/README.md#model-integrity-and-robustness) | Poisoning, cross-modal backdoors, evasion at inference time, and robust aggregation |
| [Protocol, system, and model ownership security](survey/README.md#protocol-system-and-model-ownership-security) | Trust in participants, auditable collaboration, update verification, ownership verification, and tracing |

## Experiments

The examples use paired synthetic image and text features. Choose a research question below to inspect its threat model and configuration. Paired runs share a data split, model initialization, and client schedule for each seed.

| Research question | Configuration | What to measure |
| --- | --- | --- |
| How much do reversed updates change the global classifier? | [Sign flip vs. clean training](secfl/framework/configs/benchmark/byzantine_sign_flip.json) | Accuracy and macro F1 |
| Does trimming extreme updates improve robustness? | [Trimmed mean vs. FedAvg](secfl/framework/configs/benchmark/byzantine_trimmed_mean.json) | Paired accuracy change under sign flips |
| Can a patch in the image features steer a joint prediction? | [Single-modality backdoor](secfl/framework/configs/benchmark/backdoor_feature_patch.json) | Target success rate and clean accuracy |
| Can prediction loss reveal training membership? | [Negative-loss probe](secfl/framework/configs/benchmark/privacy_negative_loss.json) | ROC AUC and true positive rate at a 1% false positive rate limit |

## Quick start

Compare FedAvg and a coordinate-wise trimmed mean when one of five clients reverses its update. The example generates its own features and requires no pretrained weights.

Run the following commands from the repository root with Python 3.10–3.12.

```bash
cd secfl/framework
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --verify-smoke --config configs/benchmark/byzantine_trimmed_mean.json
```

On Windows PowerShell, activate the environment with `./.venv/Scripts/Activate.ps1`. Use `python main.py --list-benchmark` to browse the catalog or replace `--verify-smoke` with `--validate-only` to inspect a configuration.

In the results directory, open `metrics.csv`. The `accuracy` row in `paired_candidate_minus_baseline` gives the mean change from FedAvg to trimmed mean. Multiply by 100 to express the change in percentage points. The [evaluation guide](docs/evaluation.md) explains how to interpret the paired results.

## Method index

The [two-tower classifier](secfl/framework/src/models.py) learns one representation per modality and concatenates them before classification. The [federated engine](secfl/framework/src/federated.py) coordinates local training, upload, aggregation, and evaluation.

| Stage | Implementation | Role |
| --- | --- | --- |
| Local batch | [Feature patch](secfl/framework/attacks/baselines.py) | Modify one modality on selected examples |
| Local optimization | [Gradient clipping and noise](secfl/framework/defenses/local.py) | Bound or perturb batch gradients |
| Client upload | [Sign flip](secfl/framework/attacks/baselines.py) | Reverse and scale an update relative to the global model |
| Server processing | [Update clipping](secfl/framework/defenses/updates.py) | Bound the norm of a client update |
| Aggregation | [FedAvg](secfl/framework/algorithms/fedavg.py) · [Trimmed mean](secfl/framework/defenses/trimmed_mean.py) | Compare sample-weighted averaging with coordinate-wise trimming |
| Evaluation | [Negative loss](secfl/framework/evaluators/privacy_probes.py) | Score labeled candidates for membership inference |

See the [catalog](secfl/framework/benchmarks/catalog.json) for compatible tasks and the [tests](secfl/framework/tests) for checks on pairing, scheduling, and evaluation.

## Research and citation

For the broader literature, see the [survey index](survey/README.md). When reporting results, cite the original studies behind the methods you use and include the SecMMFL commit, configuration, protocol, and seeds.
