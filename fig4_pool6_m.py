"""Run the frozen POOL6 5mC head on same-DNA ablations and both cyclic swaps."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyBigWig
import pysam
import torch

import data
from models import MultiQueryMaskedPretrainingModel
from fig4_screen_m import (BRAINS, CKPT, FLANK, LENGTH, MIN_CPG, SAMPLES, VALIDATION, WIDTH,
                         common, contig, pileup_path, sha)

# Each key identifies (ATAC donor, 5hmC-context donor, unmask centre). Pool6 has no brain ID.
# Joint swaps reuse the corresponding donor's E prediction exactly.
ARMS = ("A", "C", "D", "E", "F", "swap_ATAC_1", "swap_ATAC_2",
        "swap_5hmC_1", "swap_5hmC_2", "swap_both_1", "swap_both_2")


def inputs(arm, target):
    if arm.startswith("swap_"):
        _, track, step = arm.split("_")
        donor = (target + int(step)) % 3
        return (target if track == "5hmC" else donor, target if track == "ATAC" else donor, False)
    return (target if arm in ("C", "E", "F") else None,
            target if arm in ("D", "E", "F") else None, arm == "F")


KEYS = list(dict.fromkeys(inputs(arm, b) for arm in ARMS for b in range(3)))


def load_model(path, genome, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    if (args["target_length"] != LENGTH or args["query_tracks"] != ["5mc", "5hmc"]
            or args["context_mode"] != "all-others" or not args["whole_track_loss"]
            or args["whole_track_target"] != "5hmc" or Path(args["genome_fasta"]).resolve() != genome.resolve()):
        raise ValueError("Expected POOL6 whole-track checkpoint with matching reference")
    model = MultiQueryMaskedPretrainingModel(
        seq_len=LENGTH, **{k: args[k] for k in ("hidden_dim", "num_blocks", "fusion_type",
                                                "context_mode", "use_positional_encoding")})
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    tokens = [*model.query_mask_tokens, *model.context_track_mask_tokens, model.query_pos_tokens[0]]
    if any(not torch.count_nonzero(t) for t in tokens):
        raise ValueError("Untrained absence or position token")
    return model.eval().requires_grad_(False).to(device), args, ckpt["epoch"]


def read_methylation(tab, chrom, lo):
    """Personal 5hmC (context channel) in percent; both strands, as in training."""
    track = np.zeros(LENGTH, np.float32)
    for line in tab.fetch(contig(tab, chrom), lo, lo+LENGTH):
        f = line.split("\t")
        if f[3] == "h" and int(f[9]) > 0:
            track[int(f[1])-lo] = 100. * int(f[11]) / int(f[9])
    return track


def read_window(fasta, meth, atac, config, row):
    lo = row.start0 - FLANK
    seq = fasta.fetch(row.chrom, lo, lo+LENGTH).upper()
    if len(seq) != LENGTH:
        raise ValueError("Truncated reference")
    bases = data.sequence_to_base_ids(seq, LENGTH, dict(A=0, C=1, G=2, T=3))
    dna = torch.nn.functional.one_hot(bases, 4).float()
    m = torch.from_numpy(np.stack([read_methylation(t, row.chrom, lo) for t in meth]))
    # Preserve POOL6's existing bigWig alignment and window-wise minmax convention.
    a = np.stack([data.read_track_region(t, "bigwig", row.chrom, lo+1, lo+LENGTH+1,
                                         clip_at_zero=config["clip_at_zero"])[:LENGTH] for t in atac])
    a = data.scale_atac_tensor(torch.tensor(a, dtype=torch.float32), config["atac_scaling"])
    if not torch.isfinite(a).all() or not torch.isfinite(m).all():
        raise ValueError("Invalid track values")
    return dna, m, a


def forward(model, dna, m, atac, m_present, a_present, hide):
    # Target 5mC is masked as a whole track; m carries the 5hmC context track.
    # position_mask hides the context track at the centre; substitute the 5hmC
    # position token at exactly the normalization output where the model applies it.
    def mask_methylation(module, args, hidden):
        return torch.where(hide, model.query_pos_tokens[1].view(1, 1, -1), hidden)

    hook = model.query_norms[1].register_forward_hook(mask_methylation)
    try:
        # No observations are passed to either hidden channel, even as placeholders.
        empty, absent = torch.zeros_like(m), torch.zeros_like(m_present)
        return model([empty, m.masked_fill(hide, 0)], dna, [atac, empty],
                     query_present=[absent, m_present], track_present=[a_present, absent])[0][..., 0]
    finally:
        hook.remove()


@torch.inference_mode()
def predict(model, dna, m, atac, cols, batch_size, check=False):
    device = next(model.parameters()).device
    dna, m, atac = [x.to(device) for x in (dna, m, atac)]
    center = torch.zeros((1, LENGTH, 1), dtype=torch.bool, device=device)
    center[:, FLANK:FLANK+WIDTH] = True
    out = {}
    for offset in range(0, len(KEYS), batch_size):
        keys = KEYS[offset:offset+batch_size]
        a_idx, m_idx, full = zip(*keys)
        def fetch(track, indices):
            present = torch.tensor([i is not None for i in indices], device=device).float()[:, None, None]
            return track[[i or 0 for i in indices], :, None] * present, present
        x, mp = fetch(m, m_idx)
        y, ap = fetch(atac, a_idx)
        hide = center & ~torch.tensor(full, device=device)[:, None, None]
        pred = forward(model, dna.expand(len(keys), -1, -1), x, y, mp, ap, hide)
        if not torch.isfinite(pred).all():
            raise ValueError("Nonfinite POOL6 output")
        out.update(zip(keys, pred[:, cols].cpu().double().numpy()))
    if check:
        # D is identical to a native shared position mask when ATAC and RNA are absent.
        z = torch.zeros_like(m[:, :, None])
        no = torch.zeros((3, 1, 1), device=device)
        ref = model([z, m[:, :, None]], dna.expand(3, -1, -1), [z, z],
                    position_mask=center.float(), query_present=[no, 1-no], track_present=[no, no])[0]
        np.testing.assert_allclose(np.stack([out[inputs("D", b)] for b in range(3)]),
                                   ref[:, cols, 0].cpu().numpy(), atol=2e-4, rtol=1e-5)
    return out


def scoring_sites(row, pos, counts, sample):
    sl = slice(row.offset, row.offset+row.n_ref)
    calls = counts[sl]
    disc, mw, mc = common(calls)
    # The historical example is reported separately on the validation trio's own support.
    secondary = sample == "MC39B"
    mask = (mc if secondary else mw) if row.reviewed else (disc & mw & mc if secondary else disc & mw)
    if not row.reviewed and mask.sum() != getattr(row, "n_" + sample):
        raise ValueError("Frozen support mismatch")
    idx = 9 if secondary else 6
    return pos[sl][mask], calls[mask, idx:idx+3]


def evaluate(root, checkpoint, device, batch_size, samples, name):
    frozen = json.loads((root / "frozen.json").read_text())
    for f, expected in frozen["files"].items():
        if sha(root / f) != expected:
            raise ValueError(f"{f} changed after screening")
    plan = pd.read_csv(root / "pilot.tsv", sep="\t")
    with np.load(root / "counts.npz") as archive:
        pos, counts = archive["pos"], archive["counts"]
        if list(archive["samples"]) != list(SAMPLES):
            raise ValueError("Unexpected sample order")
    out = root / name
    out.mkdir(exist_ok=False)
    genome = Path(frozen["args"]["genome"])
    model, config, epoch = load_model(checkpoint, genome, device)
    meta = dict(checkpoint=str(checkpoint), sha256=sha(checkpoint), epoch=epoch, device=str(device),
                batch_size=batch_size, torch_version=str(torch.__version__), frozen=sha(root / "frozen.json"),
                code={f: sha(f) for f in ("models.py", "data.py", "fig4_screen_m.py", "fig4_pool6_m.py")},
                samples=samples, genome=str(genome), atac={}, scaling=config["atac_scaling"],
                masked=["5mC", "rna"], target="5mC", brain_label=False,
                methylation="individual CG pileup 5mC (%)", context="individual CG pileup 5hmC (%)")
    records, regions, tracks = [], [], {}
    started = time.monotonic()
    for sample in samples:
        with ExitStack() as stack:
            fa = stack.enter_context(pysam.FastaFile(str(genome)))
            atac, meth = [], []
            for b in BRAINS:
                file, = [p for p in config["atac_bw"] if Path(p).name == f"{b}_{sample[:2]}_track.bw"]
                meta["atac"][f"{sample}-{b}"] = file
                bw = pyBigWig.open(file)
                stack.callback(bw.close)
                atac.append(bw)
                path = pileup_path(Path(frozen["args"]["modkit"]), f"{sample}-{b}")
                meth.append(stack.enter_context(pysam.TabixFile(str(path))))
            done = 0
            for row in plan.itertuples(index=False):
                sites, calls = scoring_sites(row, pos, counts, sample)
                if len(sites) < MIN_CPG:
                    continue
                dna, ctx, a = read_window(fa, meth, atac, config, row)
                cols = sites - row.start0 + FLANK
                cpg = data.find_forward_cpg_positions(dna.argmax(-1)[None])[0]
                if not cpg[cols].all() or not ((cols >= FLANK) & (cols < FLANK+WIDTH)).all():
                    raise ValueError("Scoring site is not a forward reference CpG inside the target")
                np.testing.assert_allclose(ctx[:, cols].numpy().T, 100.*calls[:, :, 1]/calls[:, :, 0], atol=1e-5)
                preds = predict(model, dna, ctx, a, cols, batch_size, check=done == 0)
                base = dict(sample=sample, chrom=row.chrom, start0=row.start0, end0=row.end0,
                            pilot=row.pilot, random_subset=row.random_subset, label=row.label,
                            n_cpg=len(sites), representative=row.representative)
                if row.representative or row.reviewed:
                    tracks[f"{sample}_{row.start0}"] = torch.stack([ctx, a]).numpy()
                for i, b in enumerate(BRAINS):
                    h = 100. * calls[:, i, 3] / calls[:, i, 2]
                    p = {arm: preds[inputs(arm, i)] for arm in ARMS}
                    regions.append(dict(**base, brain=b, obs=h.mean(), ctx=ctx[i, cols].mean().item(),
                                        **{k: v.mean() for k, v in p.items()}))
                    for j, site in enumerate(sites):
                        records.append(dict(**base, brain=b, pos0=site, depth=calls[j, i, 2],
                                            count_m=calls[j, i, 3], obs=h[j], ctx=ctx[i, cols[j]].item(),
                                            **{k: v[j] for k, v in p.items()}))
                done += 1
                if done == 1 or done % 10 == 0:
                    print(sample, done, "windows", round(time.monotonic()-started, 1), "s", flush=True)
            print(sample, "scored", done, "of", len(plan), flush=True)
    if not regions:
        raise ValueError("No scorable windows")
    np.savez_compressed(out / "tracks.npz", **tracks)
    for key, rows in [("sites", records), ("regions", regions)]:
        pd.DataFrame(rows).to_csv(out / f"{key}.tsv", sep="\t", index=False, float_format="%.10g")
    (out / "inference.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--checkpoint", type=Path, default=CKPT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--samples", nargs="+", choices=VALIDATION, default=list(VALIDATION))
    p.add_argument("--name", default="pool6")
    opts = p.parse_args()
    if opts.batch_size < 1 or len(set(opts.samples)) != len(opts.samples):
        p.error("Expected positive batch size and distinct samples")
    evaluate(opts.root, opts.checkpoint, torch.device(opts.device), opts.batch_size, opts.samples, opts.name)
