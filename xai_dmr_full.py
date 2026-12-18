"""Score complete per-brain DMR plans, keeping each DMR ID and its paired control."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import data
import run_xai_modality_shapley as X
from dmr_full_plan import CKPT, LENGTH, RADIUS, WIDTH, REGIONS
from run_multiquery_pretraining import resolve_track_layout

HEADS = ("5mc", "5hmc")
CHUNK = 512


def load_group(merged, region, condition):
    i = 2 * REGIONS.index(region) + ("MC", "MW").index(condition)
    paths = {k: merged[key][i] for k, key in zip(X.CANONICAL_TRACK_ORDER,
             ("m5c_bedgraph", "hm5c_bedgraph", "atac_bw", "rna_coverage_bw"))}
    for k, path in paths.items():
        label = f"{condition}_{region}" if k in HEADS else f"{region}_{condition}"
        if label not in Path(path).name or not Path(path).is_file():
            raise ValueError(f"Unexpected {label} {k} path: {path}")
    return paths


def prepare_batch(rows, base_ids):
    cpg = data.find_forward_cpg_positions(base_ids).numpy()
    mask = np.zeros(cpg.shape, dtype=np.float32)
    selections = []
    for i, group in enumerate(rows):
        for site in group:
            for control in (False, True):
                pos = site.control_start if control else site.segment_start
                count = site.control_n_cpg if control else site.n_cpg
                if control and not count:
                    continue
                lo = pos - site.window_start
                hi = lo + WIDTH
                cols = lo + np.flatnonzero(cpg[i, lo:hi])
                if lo < 0 or hi >= LENGTH or len(cols) != count:
                    raise ValueError(f"Reference CpG mismatch for {site.dmr} at {pos}")
                if count:
                    mask[i, lo:hi] = 1
                    selections.append((i, site, control, cols))
    return torch.from_numpy(mask[..., None]), selections


def coalitions(model, tracks, seq, ids, mask, seed, device, check=False):
    # Independent RNG streams keep the same locus reproducible on retries.
    rng = [np.random.default_rng([seed, k]) for k in range(5)]
    shuffle_seq = X.sequence_absence(seq, ids, rng[4]).to(device)
    shuffle = [X.permuted_track(t, rng[k]).to(device) for k, t in enumerate(tracks)]
    seq, mask = seq.to(device), mask.to(device)
    tracks = [t.to(device) for t in tracks]
    values = [{}, {}]
    for code in range(16):
        context = [tracks[k] if code & (1 << k) else shuffle[k] for k in (2, 3)]
        pred = model(tracks[:2], seq if code & 1 else shuffle_seq, context,
                     position_mask=mask, context_queries=None if code & 2 else shuffle[:2])
        for h in range(2):
            values[h][code] = pred[h].squeeze(-1)
    if check:
        for h, head in enumerate(HEADS):
            players = X.resolve_players(["seq", "other", "atac", "rna"], head,
                                        list(HEADS), ["atac", "rna"], model.context_specs)
            absent = dict(enumerate([shuffle_seq, shuffle[1-h], *shuffle[2:]]))
            ref = X.run_coalitions(model, players, absent, tracks, seq, mask, h, 2, 2, "permute", None)
            for code in range(16):
                torch.testing.assert_close(values[h][code], ref[code])
        print("Verified both heads against the original 16-coalition implementation", flush=True)
    return values


def summarize(values, other, selections):
    players = ["seq", other, "atac", "rna"]
    phi = X.shapley_values(values, 4)
    pairs = X.pairwise_shapley_interaction(values, 4)
    names = ["phi_" + p for p in players] + [f"inter_{players[a]}_{players[b]}" for a, b in pairs]
    residual = (sum(phi) - (values[15] - values[0])).abs().max().item()
    if not residual < 1e-3:
        raise ValueError(f"Shapley efficiency error: {residual}")
    matrix = torch.stack([*phi, *pairs.values()]).cpu().numpy()
    main, controls, positions = [], [], []
    for i, site, control, cols in selections:
        v = matrix[:, i, cols]
        if not np.isfinite(v).all():
            raise ValueError(f"Nonfinite attribution at {site.dmr}")
        row = site._asdict()
        if control:
            pos = site.control_start
            row.update(dmr=f"CTRL|{site.chr}:{pos}-{pos+WIDTH}", paired_dmr=site.dmr,
                       segment_start=pos, center=pos+RADIUS, n_cpg=len(cols))
        else:
            for col, scores in zip(cols, v.T):
                positions.append(dict(dmr=site.dmr, chr=site.chr, center=site.center,
                                      pos=site.window_start+col, **dict(zip(names[:4], scores[:4]))))
        row.update(zip(names, v.mean(axis=1)))
        sd = v.std(axis=1, ddof=1) if len(cols) > 1 else [np.nan]*len(names)
        row.update(zip(["sd_"+k.removeprefix("phi_") for k in names], sd))
        (controls if control else main).append(row)
    return main, controls, positions


def files(head):
    return [f"dmr_shapley_{p}{head}.csv" for p in ("", "control_", "positions_")]


@torch.inference_mode()
def run(args):
    region, condition = args.group.split("_")
    planfile = args.root / f"{region}.plan.csv"
    plan = pd.read_csv(planfile, dtype={"chr": str})
    windows = plan.drop_duplicates("window_id").reset_index(drop=True)
    if args.limit:
        windows = windows.head(args.limit)
        plan = plan[plan.window_id < len(windows)]
    windows["start_expanded"] = windows.window_start + 1
    windows["end_expanded"] = windows.window_start + LENGTH
    windows["chr"] = "chr" + windows.chr
    np.testing.assert_array_equal(windows.window_id, np.arange(len(windows)))
    groups = [[] for _ in range(len(windows))]
    for row in plan.itertuples(index=False):
        groups[row.window_id].append(row)
    checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
    merged = dict(checkpoint["args"], _checkpoint_path=str(CKPT))
    if (Path(merged["dmr_csv"]).name != "mix50_5050.bed" or
            "pooled6_mbwhole_best" not in merged["init_from_checkpoint"] or
            int(checkpoint["epoch"]) != 3):
        raise ValueError("Expected the pooled6-derived M_final checkpoint")
    print("Checkpoint", CKPT, "trained on", merged["dmr_csv"], flush=True)
    q, c = resolve_track_layout(argparse.Namespace(**merged))
    entry = dict(query_tracks=q, context_tracks=c)
    if "mix50_overlap" not in plan:
        raise ValueError("Missing mix50 split annotations. Regenerate the plans in a fresh directory.")
    device = X.resolve_device(args.device)
    paths = load_group(merged, region, condition)
    output = args.root / ("smoke" if args.limit else "") / args.group
    output.mkdir(exist_ok=True, parents=True)
    meta = dict(ckpt=str(CKPT), init=merged["init_from_checkpoint"],
                training_bed=merged["dmr_csv"], epoch=checkpoint["epoch"], sha256=X.sha256_of_file(CKPT), plan=X.sha256_of_file(planfile),
                inputs=paths, group=args.group, windows=len(windows), dmrs=len(plan),
                seed=merged["seed"], batch=args.batch_size, chunk=CHUNK, width=WIDTH,
                absence="permute", seq_shuffle="at", genome=merged["genome_fasta"],
                code={p:X.sha256_of_file(p) for p in ("models.py", "xai_dmr_full.py",
                     "run_xai_modality_shapley.py", "data.py", "dmr_full_plan.py")})
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError(f"Refusing to mix different runs in {output}")
    manifest.write_text(json.dumps(meta, indent=2))
    model, query, context = X.build_model(merged, entry, device)
    if query + context != X.CANONICAL_TRACK_ORDER or model.context_mode != "all-others":
        raise ValueError("Incompatible checkpoint")
    parts = output / "parts"
    parts.mkdir(exist_ok=True)
    starts = list(range(0, len(windows), CHUNK))
    todo = [s for s in starts if not (parts / str(s) / "done").exists()]
    indices = [i for s in todo for i in range(s, min(s+CHUNK, len(windows)))]
    print(args.group, "windows", len(windows), "remaining", len(indices), "DMR IDs", len(plan), paths)
    if CHUNK % args.batch_size:
        raise ValueError("batch size must divide the chunk size")
    _, loader = X.make_loader(merged, windows, indices, query + context, args.batch_size,
                              args.workers, overrides=paths)
    stream = iter(loader)
    start_time = time.monotonic()
    done = 0
    for s in todo:
        directory = parts / str(s)
        directory.mkdir(exist_ok=True)
        buffers = {name: [] for head in HEADS for name in files(head)}
        for j in range(s, min(s+CHUNK, len(windows)), args.batch_size):
            tracks, seq, ids = X.split_batch(next(stream), 4)
            mask, selections = prepare_batch(groups[j:j+len(ids)], ids)
            values = coalitions(model, tracks, seq, ids, mask, int(merged["seed"])+j,
                                 device, check=done == 0)
            for h, head in enumerate(HEADS):
                rows = summarize(values[h], HEADS[1-h], selections)
                for name, records in zip(files(head), rows):
                    buffers[name].extend(records)
            done += len(ids)
            if done == len(ids) or done % 128 == 0 or done == len(indices):
                print(f"{args.group} windows {len(windows)-len(indices)+done}/{len(windows)} "
                      f"rate={done/(time.monotonic()-start_time):.2f}/s", flush=True)
        for name, records in buffers.items():
            pd.DataFrame(records).to_csv(directory / name, index=False)
        (directory / "done").touch()
    for head in HEADS:
        for name in files(head):
            path = output / name
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as writer:
                for s in starts:
                    with (parts / str(s) / name).open("rb") as fh:
                        header = fh.readline()
                        if not header.strip():
                            continue
                        if not writer.tell():
                            writer.write(header)
                        writer.write(fh.read())
            tmp.replace(path)
        ids = pd.read_csv(output / files(head)[0], usecols=["dmr"]).dmr
        if ids.duplicated().any() or set(ids) != set(plan.loc[plan.n_cpg > 0, "dmr"]):
            raise ValueError("Output IDs do not match eligible plan")
    print("Finished", args.group, len(ids), "DMRs per head", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=[f"{r}_{c}" for r in REGIONS for c in ("MC","MW")])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    run(p.parse_args())
