# Experiment protocol

Status: proposed and under execution; no results are asserted here. See `configs/default.json` for executable settings and `docs/research-plan.md` for research questions.

## Data and leakage

Use torchvision GTSRB train and official test partitions. The training partition is split by class and original track into train, clean validation and clean defense subsets, approximately 70/20/10 by track, with a fixed seed per run. All frames of a track stay in one subset. Verify class/track counts and inspect sample identifiers; image-level duplicates outside track are not automatically detected. Test remains untouched by training and checkpoint selection. Resize RGB images to 32×32 with torchvision's resize and convert to float [0,1], without normalization.

## Conditions

- **Clean:** train the CNN with original labels and images.
- **Attack:** start from the same seeded initialization and training configuration; randomly select 10% of train size from non-target examples (or fewer if unavailable), place an all-white 4×4 patch in the bottom-right corner, and replace labels with target 0.
- **Defense:** start from the attack checkpoint and fine-tune on the held-out trusted clean defense subset. Clean data provenance and assumed integrity must be acknowledged.

Validation clean accuracy selects the best epoch. Keep the same validation rule for all three models. Calculate CA as correct predictions / all clean test samples. Calculate targeted ASR as target predictions / triggered test samples with original labels different from target. Record numerator and denominator.

## Runs and artifacts

Run the predeclared seeds 42, 123 and 2026 using the same config. Each run saves code commit, config, Python/PyTorch version, device, split and poison indices, per-epoch history, model weights, counts and metrics. The three seeds change both split and initialization; their variability reflects both effects. CUDA determinism is best effort; document hardware and nondeterministic operations. Do not commit data and checkpoints.

## Analysis and limitations

Show per-run CA and ASR, mean and sample standard deviation, plus pre/post-defense differences. Use `scripts/aggregate.py` only on outputs from the same commit and configuration. Do not infer effectiveness until actual runs complete and are reviewed. A single trigger, target, architecture and data source do not establish generality; clean fine-tuning can fail against adaptive attacks. GTSRB class imbalance, limited seeds, trusted clean data availability, test overlap and possible data leakage should be discussed. No baseline should be selected on test results.

The historical 2026-12-09 results used a 3×3 patch and must not be relabelled as this 4×4 experiment. Runs with the updated code save path/label manifests and audit index and track partitioning before training.
