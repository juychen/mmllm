# Whole-list DMR Shapley with the mix50 model

This run uses the pooled6-derived M_final checkpoint from epoch 3 of the 50/50 island and outside-island fine-tune. Its path, SHA-256, parent, track inputs, and training BED are in each group's manifest.json.

From the repository root, run the following in the evo2 environment with free GPU indices. Change the output directory for an independent experiment.

```sh
bash dispatch_dmr_grp.sh --full output/dmr_shapley_full_mix50_20261214 0 1 7
```

The command takes a per-directory lock. Repeating it resumes completed 512-window chunks when the manifest matches. The older dispatcher without --full uses a different analysis restricted to model dataset windows. The full mode keeps its inputs and results separate from that analysis.

## Window and segment definitions

- Use each region's entire dmr_16kb_bins/*.16kb_sites.bed. Keep distinct DMR IDs even for coincident centres. Each DMR is assigned to one model window, shared across MC, MW and both heads.
- Start from the input bin IDs and split bins when two full flanks and the G of the final potential CpG do not fit. Centre the 16,384 bp model window on the span of its assigned DMR centres. Distinct windows can overlap.
- Plans and output coordinates are zero-based with half-open intervals. A DMR's 501 bp scoring segment starts at floor((start+end)/2) minus 250. All forward CpGs whose C lies in that segment contribute. The sequence loader alone uses a one-based inclusive start.
- Pair each eligible DMR with a same-window 501 bp control. Exclude the brain's entire union of called intervals and scoring segments. Minimize the absolute difference in CpG counts, then the difference in distance to the model window midpoint. A control can serve more than one DMR ID. Use paired_dmr to join within a group and head.
- Mask the union of the assigned scoring segments and their controls once per input window. Both heads use this same mask. Each of the 16 coalitions changes the sequence, the other modification, ATAC and RNA as specified by its four bits. Each head's own query trunk stays fixed. Absent sequence shuffles A/T, absent tracks permute nonzero values within the window. The attribution concerns the prediction under this perturbation scheme. It does not estimate a causal effect.
- The runner checks both joint outputs against the original per-head implementation on the first batch in each group. Positions, DMR means, controls, identifiers and reference sequence are checked again after all jobs finish.

## Reading the output

- REGION.plan.csv contains one row per original ID, including no_cpg entries. pool6_overlap and mix50_overlap refer to the entire input window's overlap with the exported splits of each training stage. A window with no training overlap may still overlap validation data.
- coverage.csv describes planned counts. no_cpg.csv lists unscorable IDs. No zero attribution is imputed.
- GROUP/dmr_shapley_HEAD.csv contains the mean and sample standard deviation of four signed Shapley values and six interactions across the scoring segment's forward CpGs. A single-CpG segment has an undefined sample standard deviation.
- GROUP/dmr_shapley_positions_HEAD.csv contains per-CpG signed values. GROUP/dmr_shapley_control_HEAD.csv contains the corresponding control summaries. Use the DMR ID, brain, condition and prediction head to identify an observation.
- match is exact for equal CpG counts and nearest for the closest attainable positive count. The latter pairs are retained for sensitivity checks. Shared or overlapping windows and repeated controls limit independence.
- After verification, paired_window_summary.csv compares absolute segment means for exact matches. First average separately within each input window, then give each window equal weight. Results cover all exact matches and a subset excluding overlap with either training set. They are descriptive. verified.csv is produced only after all six groups and both heads pass audit.

To recheck completed files, run `python audit_dmr_full.py output/dmr_shapley_full_mix50_20261214`. Add `--plan-only` to check the input and control coordinates alone.
