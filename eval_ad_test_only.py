# -*- coding: utf-8 -*-
"""Test-split-only evaluation of an existing checkpoint.

run_multiquery_pretraining.py always evaluates the 14,175-window validation split
before the 6,485-window test split; for a fixed checkpoint that validation pass is
pure waste (multi-hour because of per-window sequence loading). This script reuses
the module's data/model/evaluate code but touches the test loader only.
"""
import json
import sys

import torch

import run_multiquery_pretraining as M

DATA = "/data1st1/junyi/methdata/GSE46710_mmllm_input"
SAMPLE = "Ad_Front"
CKPT = ("output/GSE46710_mbwhole_hg19/Ad_Front_ft30ep/"
        "2026-12-02-12-53-39_Ad_Front_best_80000.pt")
OUT = "output/GSE46710_mbwhole_hg19/Ad_Front_evaltest/test_only.json"

ARGV = [
    "--sample-sizes", "all", "--use-all-input-groups",
    "--dmr-csv", f"{DATA}/CpGwin_hg19.bed", "--test-bed", f"{DATA}/CpGwin_hg19_test.bed",
    "--genome-fasta", "/data2st1/junyi/ref/hg19.chr.fa",
    "--target-length", "16384", "--num-blocks", "2", "--hidden-dim", "64",
    "--fusion-type", "cross_hyena",
    "--query-tracks", "5mc", "5hmc", "--context-mode", "all-others",
    "--mask-fraction", "0.15", "--mask-width-budget", "--mask-widths", "0,10,25,50,100",
    "--ignore-zero-targets", "--mask-neighborhood-bp", "50", "--mask-mode", "cpg_forward",
    "--train-loss-mask", "hide_cpg", "--whole-track-loss", "--whole-track-target", "5hmc",
    "--drop-p-5mc", "0.1", "--drop-p-5hmc", "0.1", "--drop-p-atac", "0.0",
    "--drop-p-rna", "0.0", "--drop-p-seq", "0.0",
    "--m5c-bedgraph", f"{DATA}/{SAMPLE}_5mC.bedgraph.gz",
    "--hm5c-bedgraph", f"{DATA}/{SAMPLE}_5hmC.bedgraph.gz",
    "--atac-bw", f"{DATA}/zero_hg19.bw", "--rna-coverage-bw", f"{DATA}/zero_hg19.bw",
    "--num-epochs", "0", "--learning-rate", "1e-4",
    "--batch-size", "64", "--num-workers", "8",
    "--init-from-checkpoint", CKPT,
    "--no-export-test-h5ad",
    "--output-csv", "output/GSE46710_mbwhole_hg19/Ad_Front_evaltest/testonly_results.csv",
    "--output-json", "output/GSE46710_mbwhole_hg19/Ad_Front_evaltest/testonly_summary.json",
]

sys.argv = ["eval_ad_test_only"] + ARGV
args = M.parse_args()
args.timestamp = args.timestamp or "testonly"
M.set_random_seed(args.seed)
args.sample_sizes = M.resolve_sample_sizes(args.sample_sizes, args)
query_tracks, context_tracks = M.resolve_track_layout(args)
print("query", query_tracks, "context", context_tracks, flush=True)

prepared = M.prepare_data(args.sample_sizes[0], args, query_tracks + context_tracks)
print("prepared usable_dmrs", prepared.usable_dmrs, "test_loader", prepared.test_loader is not None, flush=True)

device = torch.device("cuda:0")
model = M.MultiQueryMaskedPretrainingModel(
    seq_len=prepared.seq_len,
    hidden_dim=args.hidden_dim,
    use_positional_encoding=args.use_positional_encoding,
    num_blocks=args.num_blocks,
    fusion_type=args.fusion_type,
    num_queries=len(query_tracks),
    num_context_tracks=len(context_tracks),
    context_mode=args.context_mode,
).to(device)
epoch, _ = M.load_model_from_checkpoint(model, CKPT, device)
print(f"loaded {CKPT} (epoch {epoch})", flush=True)
model.eval()

metrics = M.evaluate(
    model, prepared.test_loader, device, args.mask_fraction,
    query_tracks, context_tracks, amp=args.amp, mask_seed=args.seed + 2000,
    mask_neighborhood_bp=args.mask_neighborhood_bp,
    loss_mask_mode="hide_cpg",
    ignore_zero_targets=args.ignore_zero_targets,
)
payload = {
    "checkpoint": CKPT,
    "checkpoint_epoch": epoch,
    "sample": SAMPLE,
    "test_windows": len(prepared.test_loader.dataset),
    "mask_seed": args.seed + 2000,
    "test_r2": {n: metrics[f"val_{n}_r2"] for n in query_tracks},
    "test_pearsonr": {n: metrics[f"val_{n}_pearsonr"] for n in query_tracks},
    "test_loss": {n: metrics[f"val_{n}_loss"] for n in query_tracks},
    "test_total_loss": metrics["val_total_loss"],
}
print("FINAL TEST METRICS:", json.dumps(payload, indent=1), flush=True)
json.dump(payload, open(OUT, "w"), indent=1)
print("wrote", OUT, flush=True)
