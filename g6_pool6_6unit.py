"""Run the frozen POOL6 model on the 6-pooled-unit design (both marks).

Six units = {AMY,HIP,PFC} x {MW,MC} group tracks (mean of 3 animals).  The target
modification is hidden as a whole track; RNA is absent; the other modification
is the context query and ATAC is the context track.  Arms (per target unit u):
A (DNA only), C (ATAC), D (other-mod flanks only), E (ATAC + other-mod flanks),
F (ATAC + full other-mod), plus cyclic region donor swaps (2 rotations) and
condition donor swaps for ATAC / other-mod.  swap_both predictions are the E
predictions of the donor units, read off in the analysis.
"""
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
from g6_data import BRAINS, CONDS, FLANK, LENGTH, METH, WIDTH, UNITS

MARKS = (("h", "5hmC"), ("m", "5mC"))
TGT_Q = {"5hmC": 1, "5mC": 0}
OTHER = {"5hmC": "m", "5mC": "h"}


def key_for(t, arm):
    """(atac_donor, other_donor, full) for target unit t and arm name."""
    r, c = t % 3, t // 3
    if arm == "A":
        return (None, None, False)
    if arm == "C":
        return (t, None, False)
    if arm == "D":
        return (None, t, False)
    if arm == "E":
        return (t, t, False)
    if arm == "F":
        return (t, t, True)
    if arm.startswith("swap_ATAC_r"):
        return (((r + int(arm[-1])) % 3 + 3 * c), t, False)
    if arm.startswith("swap_other_r"):
        return (t, ((r + int(arm[-1])) % 3 + 3 * c), False)
    if arm == "swap_ATAC_cond":
        return (r + 3 * (1 - c), t, False)
    if arm == "swap_other_cond":
        return (t, r + 3 * (1 - c), False)
    raise ValueError(arm)


ARMS = ("A", "C", "D", "E", "F", "swap_ATAC_r1", "swap_ATAC_r2", "swap_other_r1",
        "swap_other_r2", "swap_ATAC_cond", "swap_other_cond")
KEYS = list(dict.fromkeys(key_for(t, a) for t in range(6) for a in ARMS))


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
    tokens = [*model.query_mask_tokens, *model.context_track_mask_tokens, *model.query_pos_tokens]
    if any(not torch.count_nonzero(t) for t in tokens):
        raise ValueError("Untrained absence or position token")
    return model.eval().requires_grad_(False).to(device), args, ckpt["epoch"]


def read_bedgraph(tab, chrom, lo):
    """Group track (merged bedGraph) values over [lo, lo+LENGTH); 0 where missing."""
    track = np.zeros(LENGTH, np.float32)
    name = chrom if chrom in tab.contigs else chrom.removeprefix("chr")
    for line in tab.fetch(name, lo, lo + LENGTH):
        f = line.split("\t")
        track[int(f[1]) - lo] = float(f[3])
    return track


def read_window(fasta, group_tabs, atac_bws, config, row, other_mk):
    lo = row.start0 - FLANK
    seq = fasta.fetch(row.chrom, lo, lo + LENGTH).upper()
    if len(seq) != LENGTH:
        raise ValueError("Truncated reference")
    bases = data.sequence_to_base_ids(seq, LENGTH, dict(A=0, C=1, G=2, T=3))
    dna = torch.nn.functional.one_hot(bases, 4).float()
    o = torch.from_numpy(np.stack([read_bedgraph(t, row.chrom, lo) for t in group_tabs]))
    a = np.stack([data.read_track_region(bw, "bigwig", row.chrom, lo + 1, lo + LENGTH + 1,
                                         clip_at_zero=config["clip_at_zero"])[:LENGTH] for bw in atac_bws])
    a = data.scale_atac_tensor(torch.tensor(a, dtype=torch.float32), config["atac_scaling"])
    if not torch.isfinite(a).all() or not torch.isfinite(o).all():
        raise ValueError("Invalid track values")
    return dna, o, a


def forward(model, dna, o, atac, o_present, a_present, hide, tgt_q):
    ctx_q = 1 - tgt_q

    def mask_context(module, args, hidden):
        return torch.where(hide, model.query_pos_tokens[ctx_q].view(1, 1, -1), hidden)

    hook = model.query_norms[ctx_q].register_forward_hook(mask_context)
    try:
        empty = torch.zeros_like(o)
        zero_p = torch.zeros_like(o_present)
        q = [empty, empty]
        q[ctx_q] = o.masked_fill(hide, 0)
        qp = [zero_p, zero_p]
        qp[ctx_q] = o_present
        return model(q, dna, [atac, empty], query_present=qp, track_present=[a_present, zero_p])[tgt_q][..., 0]
    finally:
        hook.remove()


@torch.inference_mode()
def predict(model, dna, o, atac, cols, batch_size, tgt_q, check=False):
    device = next(model.parameters()).device
    dna, o, atac = [x.to(device) for x in (dna, o, atac)]
    center = torch.zeros((1, LENGTH, 1), dtype=torch.bool, device=device)
    center[:, FLANK:FLANK + WIDTH] = True
    out = {}
    for offset in range(0, len(KEYS), batch_size):
        keys = KEYS[offset:offset + batch_size]
        a_idx, o_idx, full = zip(*keys)

        def fetch(track, indices):
            present = torch.tensor([i is not None for i in indices], device=device).float()[:, None, None]
            return track[[i or 0 for i in indices], :, None] * present, present

        x, op = fetch(o, o_idx)
        y, ap = fetch(atac, a_idx)
        hide = center & ~torch.tensor(full, device=device)[:, None, None]
        pred = forward(model, dna.expand(len(keys), -1, -1), x, y, op, ap, hide, tgt_q)
        if not torch.isfinite(pred).all():
            raise ValueError("Nonfinite POOL6 output")
        out.update(zip(keys, pred[:, cols].cpu().double().numpy()))
    if check:
        ctx_q = 1 - tgt_q
        nb = o.shape[0]
        z = torch.zeros((nb, LENGTH, 1), dtype=o.dtype, device=device)
        no = torch.zeros((nb, 1, 1), device=device)
        q = [z.clone(), z.clone()]
        q[ctx_q] = o[:, :, None]
        qp = [no.clone(), no.clone()]
        qp[ctx_q] = 1 - no
        ref = model(q, dna.expand(nb, -1, -1).contiguous(), [z, z],
                    position_mask=center.float(), query_present=qp, track_present=[no, no])[tgt_q]
        np.testing.assert_allclose(np.stack([out[KEYS[KEYS.index(key_for(t, "D"))]] for t in range(6)]),
                                   ref[:, cols, 0].cpu().numpy(), atol=2e-4, rtol=1e-5)
    return out


def common_mask(counts, members):
    valid = counts[:, :, 0]
    m = np.ones(len(counts), bool)
    for u in range(6):
        m &= (valid[:, members[u]] >= 5).all(axis=1)
    return m


def evaluate(root, checkpoint, device, batch_size):
    frozen = json.loads((root / "frozen.json").read_text())
    for f, expected in frozen["files"].items():
        from g6_data import sha
        if sha(root / f) != expected:
            raise ValueError(f"{f} changed after screening")
    plan = pd.read_csv(root / "pilot.tsv", sep="\t")
    counts = np.load(root / "counts18.npz", allow_pickle=True)
    pos, calls18, samples = counts["pos"], counts["counts"], [str(s) for s in counts["samples"]]
    gv = np.load(root / "group_values.npz")
    members = [[samples.index(s) for s in __import__("g6_data").MEMBERS[(b, c)]] for b, c in UNITS]
    common = common_mask(calls18, members)
    out = root / "pool6"
    out.mkdir(exist_ok=False)
    genome = Path("/data2st1/junyi/ref/GRCm38.p6.genome.fa")
    model, config, epoch = load_model(checkpoint, genome, device)
    gdata = __import__("g6_data")
    meta = dict(checkpoint=str(checkpoint), sha256=gdata.sha(checkpoint), epoch=epoch, device=str(device),
                batch_size=batch_size, torch_version=str(torch.__version__), frozen=gdata.sha(root / "frozen.json"),
                code={f: gdata.sha(f) for f in ("models.py", "data.py", "g6_data.py", "g6_pool6_6unit.py")},
                units=[f"{b}_{c}" for b, c in UNITS], marks=[m for _, m in MARKS], genome=str(genome),
                atac={}, scaling=config["atac_scaling"], masked=["target_mod", "rna"], brain_label=False,
                methylation="group tracks (mean of 3 animals per brain x condition)",
                context="group tracks; other modification; ATAC group track",
                keys=len(KEYS), arms=list(ARMS))
    atac_files = {}
    for b, c in UNITS:
        file, = [p for p in config["atac_bw"] if Path(p).name == f"{b}_{c}_track.bw"]
        atac_files[(b, c)] = file
        meta["atac"][f"{b}_{c}"] = file
    regions, site_rows, tracks = [], [], {}
    started = time.monotonic()
    for mk, mname in MARKS:
        tgt_q = TGT_Q[mname]
        other_mk = OTHER[mname]
        plan_m = plan[plan["mark"] == mname].reset_index(drop=True)
        with ExitStack() as stack:
            fa = stack.enter_context(pysam.FastaFile(str(genome)))
            atac_bws = []
            for b, c in UNITS:
                bw = pyBigWig.open(atac_files[(b, c)])
                stack.callback(bw.close)
                atac_bws.append(bw)
            gtabs = [stack.enter_context(pysam.TabixFile(str(METH / f"{c}_{b}.CG.{mk}.bedGraph.gz")))
                     for b, c in UNITS]
            done = 0
            for row in plan_m.itertuples(index=False):
                sl = slice(int(row.offset), int(row.offset) + int(row.n_ref))
                mask = common[sl]
                if not (row.pilot == "example"):
                    if mask.sum() != row.n6 or mask.sum() < 8:
                        raise ValueError("Frozen n6 mismatch")
                sites = pos[sl][mask]
                gidx = sl.start + np.flatnonzero(mask)
                if row.pilot == "example" and len(sites) < 5:
                    continue
                dna, o, a = read_window(fa, gtabs, atac_bws, config, row, other_mk)
                cols = sites - int(row.start0) + FLANK
                cpg = data.find_forward_cpg_positions(dna.argmax(-1)[None])[0]
                if not cpg[cols].all() or not ((cols >= FLANK) & (cols < FLANK + WIDTH)).all():
                    raise ValueError("Scoring site is not a forward reference CpG inside the target")
                # target and context values at scoring sites come from the group tracks
                tgt_obs = {u: gv[f"{u[0]}_{u[1]}_{mk}"][gidx].astype(float) for u in UNITS}
                ctx_obs = {u: gv[f"{u[0]}_{u[1]}_{other_mk}"][gidx].astype(float) for u in UNITS}
                # cross-check: group track values at scoring sites == mean of the 3 animals
                # counts layout per site: [valid_5hmC, mod_5hmC, valid_5mC, mod_5mC]
                off = {"h": (0, 1), "m": (2, 3)}
                for ui, (b, c) in enumerate(UNITS):
                    for mk2, ref in ((mk, tgt_obs[(b, c)]), (other_mk, ctx_obs[(b, c)])):
                        vc, mc = off[mk2]
                        mean3 = np.mean([100. * calls18[gidx, j, mc] / calls18[gidx, j, vc]
                                         for j in members[ui]], axis=0)
                        np.testing.assert_allclose(ref, mean3, atol=1e-4, rtol=1e-5)
                preds = predict(model, dna, o, a, cols, batch_size, tgt_q, check=done == 0)
                base = dict(mark=mname, chrom=row.chrom, start0=int(row.start0), end0=int(row.end0),
                            pilot=row.pilot, label=row.label, strict=bool(row.strict),
                            representative=bool(row.representative), n_cpg=len(sites))
                if row.representative or row.pilot == "example":
                    lo = int(row.start0) - FLANK
                    allp = pos[sl]
                    c500 = (allp >= row.start0) & (allp < row.start0 + WIDTH)
                    for ui, (b, c) in enumerate(UNITS):
                        obs_u = gv[f"{b}_{c}_{mk}"][sl][c500]
                        ctx_u = gv[f"{b}_{c}_{other_mk}"][sl][c500]
                        atac_u = a[ui].numpy()[allp[c500] - lo]
                        tracks[f"{mname}|{row.chrom}:{int(row.start0)}|{b}_{c}|pos0"] = allp[c500]
                        tracks[f"{mname}|{row.chrom}:{int(row.start0)}|{b}_{c}|obs"] = obs_u
                        tracks[f"{mname}|{row.chrom}:{int(row.start0)}|{b}_{c}|ctx"] = ctx_u
                        tracks[f"{mname}|{row.chrom}:{int(row.start0)}|{b}_{c}|atac"] = atac_u
                for ui, (b, c) in enumerate(UNITS):
                    t = ui
                    arm = {name: float(np.mean(preds[key_for(t, name)])) for name in ARMS}
                    regions.append(dict(**base, unit=f"{b}_{c}", brain=b, cond=c,
                                        obs=float(np.mean(tgt_obs[(b, c)])),
                                        ctx=float(np.mean(ctx_obs[(b, c)])),
                                        atac=float(np.mean(a[ui].numpy()[cols])),
                                        **arm))
                    for j, site in enumerate(sites):
                        site_rows.append(dict(**base, unit=f"{b}_{c}", brain=b, cond=c,
                                              pos0=int(site),
                                              depth=int(min(calls18[gidx[j], m, 0] for m in members[ui])),
                                              obs=float(tgt_obs[(b, c)][j]), ctx=float(ctx_obs[(b, c)][j]),
                                              **{name: float(preds[key_for(t, name)][j]) for name in ARMS}))
                done += 1
                if done == 1 or done % 10 == 0:
                    print(mname, done, "windows", round(time.monotonic() - started, 1), "s", flush=True)
            print(mname, "scored", done, "of", len(plan_m), flush=True)

    if not regions:
        raise ValueError("No scorable windows")
    np.savez_compressed(out / "tracks.npz", **tracks)
    pd.DataFrame(site_rows).to_csv(out / "sites.tsv", sep="\t", index=False, float_format="%.10g")
    pd.DataFrame(regions).to_csv(out / "regions.tsv", sep="\t", index=False, float_format="%.10g")
    (out / "inference.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--checkpoint", type=Path,
                   default=Path("output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    evaluate(a.root, a.checkpoint, torch.device(a.device), a.batch_size)
