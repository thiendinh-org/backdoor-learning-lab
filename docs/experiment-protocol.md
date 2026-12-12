# Experiment protocol

Status: protocol for the existing single-ratio runs; measured results are recorded separately and await review. The Wiki's multi-ratio E2 has completed exploratory runs; results await review. See `configs/default.json` for executable settings and `docs/research-plan.md` for research questions.

## Data and leakage

Use torchvision GTSRB train and official test partitions. The training partition is split by class and original track into train, clean validation and clean defense subsets, approximately 70/20/10 by track, with a fixed seed per run. All frames of a track stay in one subset. Verify class/track counts and inspect sample identifiers; image-level duplicates outside track are not automatically detected. Test remains untouched by training and checkpoint selection. Resize RGB images to 32×32 with torchvision's resize and convert to float [0,1], without normalization.

The [BA-7 source and split review](../reports/ba7-data-review.md) identifies the pinned loader's archive selection, observed counts, sample trace and verification limits. Preserve that dataset variant when describing or comparing these runs, rather than referring to an unspecified GTSRB training release.

## Conditions

- **Clean:** train the CNN with original labels and images.
- **Attack:** start from the same seeded initialization and training configuration; randomly select 10% of train size from non-target examples (or fewer if unavailable), place an all-white 4×4 patch in the bottom-right corner, and replace labels with target 0.
- **Defense:** start from the attack checkpoint and fine-tune on the held-out trusted clean defense subset. Clean data provenance and assumed integrity must be acknowledged.

See the [BA-9 poison review](../reports/ba9-poison-review.md) for the existing trigger/config, recorded poison-index checks and synthetic pixel tests. Jira's normalization wording still needs reviewer confirmation against this protocol's unnormalized `[0,1]` tensors; the review does not change historical training behavior.

Validation clean accuracy selects the best epoch. Keep the same validation rule for all three models. Calculate CA as correct predictions / all clean test samples. Calculate targeted ASR as target predictions / triggered test samples with original labels different from target. Record numerator and denominator.

## Runs and artifacts

Run the predeclared seeds 42, 123 and 2026 using the same config. Each run saves code commit, config, Python/PyTorch version, device, split and poison indices, per-epoch history, model weights, counts and metrics. The three seeds change both split and initialization; their variability reflects both effects. CUDA determinism is best effort; document hardware and nondeterministic operations. Do not commit data and checkpoints.

## Analysis and limitations

Show per-run CA and ASR, mean and sample standard deviation, plus pre/post-defense differences. Use `scripts/aggregate.py` only on outputs from the same commit and configuration. Do not infer effectiveness until actual runs complete and are reviewed. A single trigger, target, architecture and data source do not establish generality; clean fine-tuning can fail against adaptive attacks. GTSRB class imbalance, limited seeds, trusted clean data availability, test overlap and possible data leakage should be discussed. No baseline should be selected on test results.

The historical 2026-12-09 results used a 3×3 patch and must not be relabelled as this 4×4 experiment. Runs with the updated code save path/label manifests and audit index and track partitioning before training.

## E2: poisoning ratio analysis

E2 is required to answer the Wiki's RQ2. The historical 4×4 runs used 10%; seeds alone are not ratio levels. The new [exploratory E2 results](../reports/results-e2-ratio.md) use three pre-recorded levels and three seeds; they await review. See [E2 protocol](poisoning-ratio-e2.md) for controls, artifact validation and limits. Do not combine legacy 3×3 runs with the 4×4 comparison.
