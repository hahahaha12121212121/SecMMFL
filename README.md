# SecMMFL

**Security in Multimodal Federated Learning**

[Quick start](#quick-start) · [Experiments](#experiments) · [Method index](#method-index) · [Reading list](survey/README.md) · [Evaluation guide](docs/evaluation.md)

SecMMFL brings together a **curated reading list** and a **CPU benchmark** for studying security in multimodal federated learning. The benchmark uses paired image and text features to explore model poisoning, feature backdoors, and membership inference.

Start with the [research papers](survey/README.md) to compare threat models, or run one of the [four examples](#experiments) to see how a specific change affects a federated classifier. All examples use synthetic inputs and require no external datasets or model weights.

## Quick start

**How does robust aggregation change accuracy under the same attack?** Compare FedAvg and a coordinate-wise trimmed mean with one of five clients reversing its update. Each pair uses the same data split, initialization, and client schedule.

Use Python 3.10–3.12 in a virtual environment. Run these commands from the repository root.

```bash
cd secfl/framework
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python main.py --verify-smoke --config configs/benchmark/byzantine_trimmed_mean.json
```

On Windows PowerShell, replace the activation line with `./.venv/Scripts/Activate.ps1`. To inspect the experiment before installing PyTorch, run `python main.py --list-benchmark` or use `--validate-only` in place of `--verify-smoke`.

The command prints a results directory. In `metrics.csv`, look for the `accuracy` row under `paired_candidate_minus_baseline`. Multiply its mean by 100 to get the change in **percentage points**. A positive value favors the trimmed mean in this example. [See the full protocol and output guide](docs/evaluation.md).

## Experiments

Select a configuration below and pass its path relative to `secfl/framework` to `--config`.

| Research question | Configuration | What to measure |
| --- | --- | --- |
| How much do reversed updates change the global classifier? | [Sign flip vs. clean training](secfl/framework/configs/benchmark/byzantine_sign_flip.json) | Accuracy and macro F1 |
| Does trimming extreme updates improve robustness? | [Trimmed mean vs. FedAvg](secfl/framework/configs/benchmark/byzantine_trimmed_mean.json) | Paired accuracy change under sign flips |
| Can a patch in the image features steer a joint prediction? | [Single-modality backdoor](secfl/framework/configs/benchmark/backdoor_feature_patch.json) | Target success rate and clean accuracy |
| Can prediction loss reveal training membership? | [Negative-loss probe](secfl/framework/configs/benchmark/privacy_negative_loss.json) | ROC AUC and true positive rate at a 1% false positive rate limit |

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

The [reading list](survey/README.md) covers the broader literature, including prompt learning, ownership protection, and graph learning. The tables above describe the executable feature benchmark. Its synthetic examples illustrate the evaluation procedure and do not establish performance on real datasets.

When reporting results, cite the papers behind the methods you use. Record the SecMMFL commit, configuration, protocol, and seeds so that others can reconstruct the comparison.
