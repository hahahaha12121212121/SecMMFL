# Evaluation guide

[SecMMFL](../README.md) · [Paper index](../survey/README.md) · [Method catalog](../secfl/framework/benchmarks/catalog.json)

## Comparison criteria

Start by identifying the claim being evaluated. A privacy result depends on what the observer sees. An integrity result depends on what the attacker can change. An ownership claim depends on the evidence available to the verifier.

| Dimension | What to record |
| --- | --- |
| Participants and stage | Who observes or acts, and whether the action occurs during training, aggregation, inference, or after release |
| Modality relationships | Which modalities each client holds, how records are paired, and where fusion occurs |
| Visibility and control | Access to inputs, labels, predictions, gradients, individual updates, or aggregates, and which of these can be changed |
| Assumptions and resources | Auxiliary data, trusted parties, collusion assumptions, client participation, and communication budget |
| Evidence | Evaluation population, denominators, utility, uncertainty across seeds, and the cost of each check |

For example, a detector that inspects individual updates relies on a different observation from a verifier that sees only an aggregate. Report the information disclosed by each check alongside detection rates and false rejections. For multimodal predictions, record which branches contribute to each measurement and report branch and fused outcomes separately when available.

## The shared protocol

All four examples use the [same feature protocol](../secfl/framework/configs/benchmark/protocols). They generate paired image and text vectors from class centers with independent noise. The [classifier](../secfl/framework/src/models.py) maps each vector to a 16-dimensional hidden representation, concatenates the two, and predicts one of three classes.

| Parameter | Setting |
| --- | --- |
| Inputs | 8 image features and 6 text features per example |
| Samples | 150 training, 45 validation, 60 test |
| Federation | 5 clients with IID partitions, all participating in each of 3 rounds |
| Local training | 1 epoch per round, batch size 16, learning rate 0.1 |
| Seeds | 42, 43, 44 |
| Evaluation | Validation after each round, test on the final model |

The small synthetic sample is designed to check the mechanics of a comparison. For each seed, the [runner](../secfl/framework/benchmarks/runner.py) executes both sides of a pair separately. The [comparator](../secfl/framework/benchmarks/compare.py) checks protocol compatibility, including the training schedule and the settings that must remain fixed.

## Follow one comparison

Run commands from `secfl/framework` after [installing the dependencies](../README.md#quick-start).

```bash
python main.py --validate-only --config configs/benchmark/byzantine_trimmed_mean.json
python main.py --verify-smoke --config configs/benchmark/byzantine_trimmed_mean.json
```

The first command reports six planned runs. For each seed, the second runs the following pair.

| Setting | Baseline | Candidate |
| --- | --- | --- |
| Affected clients | 1 of 5 | Same client |
| Change to the client update | Multiply the update by −5 | Same change |
| Aggregation | FedAvg, weighted by local sample count | Trim the highest and lowest values of each coordinate and average the remaining three |

The configuration uses `baseline.name = none`. In a defense comparison this means no **additional defense**. Both sides retain the attack in `security.attack`. In an attack comparison the baseline is clean.

## Read the output

Each invocation creates a new directory under `validation/benchmark_runs/` unless you specify `--output`.

| File | What it tells you |
| --- | --- |
| `config.json` and `resolved_plans.json` | Requested configuration and the resolved settings for each run |
| `seed_results.json` | Per-seed metrics and comparison records |
| `metrics.csv` | Summary by group and metric, including the number of observed and missing values |
| `summary.json` | Completion status, protocol hash, run records, and aggregates |

For a pair, subtract the baseline metric from the candidate metric **within each seed**, then average the differences. The CSV group `paired_candidate_minus_baseline` reports that mean and the sample standard deviation. For fractional accuracy, an illustrative change from 0.70 to 0.74 is +0.04, or +4 percentage points. Missing values stay missing. One observed seed has no sample standard deviation.

## Metric definitions

- **Accuracy and macro F1** measure clean classification. Macro F1 averages over the full class vocabulary. A class with a zero F1 denominator contributes zero.
- **Backdoor attack success rate** counts triggered predictions that reach the target among test examples whose true class differs from the target. The per-run report also includes the rate restricted to those originally classified correctly.
- **Membership inference** uses negative per-example loss. Higher scores indicate more likely membership. The evaluator compares training and test samples and reports ROC AUC and the highest empirical true positive rate at or below 1% false positive rate. With 60 nonmembers, one false positive is already 1.67%, so only zero-false-positive points qualify.
- **Communication** counts logical payload bytes in the simulation. Network overhead is outside this measurement.

Gradient clipping and noise operate on batch gradients. These components alone provide no certified differential privacy budget. See the [metric definitions](../secfl/framework/schemas/metric_schema.json) and [probe implementation](../secfl/framework/evaluators/privacy_probes.py).

## Verify a change

```bash
python -m unittest discover -s tests
```

When comparing a new defense, keep both the attack and its budget fixed. Save the configuration, commit, and seed list with the result. Check the per-seed differences before interpreting the mean.
