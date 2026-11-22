#!/usr/bin/env python
"""Per-CpG support strata for the unified val matrix.

Question: the 5hmC head scores well when the neighbouring CpGs are visible. Does
the score survive when the *neighbourhood is empty* -- i.e. when no other CpG
sits inside the hole around the scored CpG (isolated CpG / "0-neighbour" site)?

Implementation notes
--------------------
* Same windows, same eval mask seed (2007 + batch index), same 15% CpG budget,
  same loss coverage as ``eval_holegrid_val.py``, so the ``all`` rows here must
  reproduce that matrix.
* For every scored forward C we record, inside its own window:
    - ``n_in``    number of *other* CpG C inside +/-bp of the scored position
                  (these are hidden by the hole; bp=0 -> always 0)
    - ``gap``     distance to the nearest other CpG (bp)
    - ``vis_gap`` distance to the nearest *visible* CpG (not covered by the
                  position mask; inf when the window has none)
* Statistics are pooled per (model, task, track, stratum) with the same moment
  accumulator as the rest of the val suite.
"""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import run_multiquery_pretraining as R
from eval_wholetrack_val import DeviceWorker, WithCoverage, moments, scores

INF = float("inf")
STRATA = [
    "all",
    "in0", "in1_2", "in3_5", "in6p",              # other CpGs inside the hole
    "gap_lt50", "gap_50_100", "gap_100_250", "gap_gt250",   # nearest CpG
    "vis_lt50", "vis_50_100", "vis_100_250", "vis_gt250", "vis_none",  # nearest visible CpG
]


class StrataWorker(DeviceWorker):
    def __init__(self, device, entries, seq_len, tasks):
        super().__init__(device, entries, seq_len, tasks)
        self.sums = {(tag, task, name, stratum): torch.zeros(8, dtype=torch.float64, device=self.device)
                     for tag, *_ in self.models for task in tasks
                     for name in ("5mc", "5hmc") for stratum in STRATA}

    def _strata_masks(self, cpg, hide, keep, bp):
        """Return {stratum: (B,L) bool} for this task's mask."""
        b, length = cpg.shape
        out = {name: torch.zeros((b, length), dtype=torch.bool) for name in STRATA}
        cpg_np = cpg.cpu().numpy()
        hide_np = hide.cpu().numpy().reshape(b, length)
        keep_np = keep.cpu().numpy()
        for i in range(b):
            pos = np.nonzero(cpg_np[i])[0]
            if pos.size == 0:
                continue
            vis = pos[hide_np[i, pos] == 0]
            scored = np.nonzero(keep_np[i])[0]
            if scored.size == 0:
                continue
            j = np.searchsorted(pos, scored)
            left = np.where(j > 0, scored - pos[np.maximum(j - 1, 0)], INF)
            right = np.where(j + 1 < pos.size, pos[np.minimum(j + 1, pos.size - 1)] - scored, INF)
            gap = np.minimum(left, right)
            if bp > 0:
                hi = np.searchsorted(pos, scored + bp, side="right")
                lo = np.searchsorted(pos, scored - bp, side="left")
                n_in = hi - lo - 1
            else:
                n_in = np.zeros_like(scored)
            if vis.size:
                k = np.searchsorted(vis, scored)
                vleft = np.where(k > 0, scored - vis[np.maximum(k - 1, 0)], INF)
                vright = np.where(k < vis.size, vis[np.minimum(k, vis.size - 1)] - scored, INF)
                vis_gap = np.minimum(vleft, vright)
            else:
                vis_gap = np.full(scored.shape, INF)

            def put(name, sel):
                if sel.any():
                    out[name][i, scored[sel]] = True

            out["all"][i, scored] = True
            if bp > 0:
                put("in0", n_in == 0)
                put("in1_2", (n_in >= 1) & (n_in <= 2))
                put("in3_5", (n_in >= 3) & (n_in <= 5))
                put("in6p", n_in >= 6)
            put("gap_lt50", gap < 50)
            put("gap_50_100", (gap >= 50) & (gap < 100))
            put("gap_100_250", (gap >= 100) & (gap < 250))
            put("gap_gt250", gap >= 250)
            put("vis_lt50", vis_gap < 50)
            put("vis_50_100", (vis_gap >= 50) & (vis_gap < 100))
            put("vis_100_250", (vis_gap >= 100) & (vis_gap < 250))
            put("vis_gt250", (vis_gap >= 250) & np.isfinite(vis_gap))
            put("vis_none", ~np.isfinite(vis_gap))
        return {k: v.to(self.device) for k, v in out.items()}

    @torch.inference_mode()
    def step(self, batch, masks):
        torch.cuda.set_device(self.device)
        queries = [x.to(self.device, non_blocking=True) for x in batch[:2]]
        context = [x.to(self.device, non_blocking=True) for x in batch[2:4]]
        sequence = batch[4].to(self.device, non_blocking=True)
        cpg = R.find_forward_cpg_positions(batch[5]).to(self.device)
        masks = {task: m.to(self.device) for task, m in masks.items()}
        yes = torch.ones(queries[0].shape[0], 1, 1, device=self.device)
        no = torch.zeros_like(yes)
        hole_tasks = [t for t in self.tasks if t != "selftrack"]
        repeats = len(hole_tasks)
        if repeats:
            sq = [q.repeat(repeats, 1, 1) for q in queries]
            sc = [c.repeat(repeats, 1, 1) for c in context]
            ss = sequence.repeat(repeats, 1, 1)
            sm = torch.cat([masks[t] for t in hole_tasks])
        bs = queries[0].shape[0]
        for tag, model, args, _epoch in self.models:
            grid = {}
            if repeats:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                    combined = model(sq, ss, sc, position_mask=sm)
                grid = {t: [p[k * bs:(k + 1) * bs] for p in combined]
                        for k, t in enumerate(hole_tasks)}
            for task in self.tasks:
                hide = masks[task]
                keep = cpg & hide.squeeze(-1).bool()
                if task == "selftrack":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                        preds = model(queries, sequence, context, position_mask=hide,
                                      query_present=[yes, no], track_present=[yes, yes],
                                      sequence_present=yes)
                else:
                    preds = grid[task]
                bp = 0 if task == "selftrack" else int(task[4:])
                smasks = self._strata_masks(cpg, hide, keep, bp)
                for i, name in enumerate(("5mc", "5hmc")):
                    p = preds[i].squeeze(-1).float()
                    y = queries[i].squeeze(-1)
                    if not bool(torch.isfinite(p[keep]).all()):
                        raise ValueError(f"{tag}/{task}: nonfinite predictions")
                    for stratum, m in smasks.items():
                        m = m & keep
                        if bool(m.any()):
                            self.sums[tag, task, name, stratum] += moments(p, y, m)
        torch.cuda.synchronize(self.device)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--devices", default="cuda:0")
    ap.add_argument("--tasks", default="hole0,hole10,hole25,hole50,hole100,selftrack")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-batches", type=int, default=0)
    opts = ap.parse_args()
    torch.set_num_threads(2)
    out = Path(opts.out)
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}")
    manifest = json.loads(Path(opts.manifest).read_text())
    entries = []
    for tag in opts.models.split(","):
        entry = manifest[tag]
        if entry["cohort"] != "current_val":
            raise ValueError("Legacy split cannot be mixed into this comparison")
        args = Namespace(**json.loads(Path(entry["metadata"]).read_text())["args"])
        if args.mask_fraction != 0.15:
            raise ValueError("This grid fixes mask fraction at 0.15")
        entries.append((tag, entry, args))
    ref_args = Namespace(**vars(entries[0][2]))
    ref_args.batch_size, ref_args.num_workers = 32, opts.num_workers
    prep_dir = out.parent / ("data_" + out.stem)
    prep_dir.mkdir(parents=True, exist_ok=True)
    ref_args.output_csv, ref_args.timestamp = str(prep_dir / "eval.csv"), "validation"
    meta = json.loads(Path(entries[0][1]["metadata"]).read_text())
    prepared = R.prepare_data(int(meta["results"][0]["num_dmrs"]), ref_args,
                              ["5mc", "5hmc", "atac", "rna"])
    loader = torch.utils.data.DataLoader(
        WithCoverage(prepared.val_loader.dataset), batch_size=32, shuffle=False,
        num_workers=opts.num_workers, pin_memory=True,
        prefetch_factor=2 if opts.num_workers else None)
    devices, tasks = opts.devices.split(","), opts.tasks.split(",")
    for task in tasks:
        if task != "selftrack" and (not task.startswith("hole") or not task[4:].isdigit()):
            raise ValueError(f"Unknown task {task}")
    workers = [StrataWorker(device, entries[i::len(devices)], prepared.seq_len, tasks)
               for i, device in enumerate(devices) if entries[i::len(devices)]]
    start, seen = time.time(), 0
    print(json.dumps({"event": "start", "models": opts.models, "tasks": tasks,
                      "windows": prepared.val_regions, "batches": len(loader)}), flush=True)
    with ThreadPoolExecutor(max_workers=len(workers)) as executor:
        for i, batch in enumerate(loader):
            masks = {task: R.sample_cpg_pair_masks(batch[5], 0.15,
                     0 if task == "selftrack" else int(task[4:]), seed=2007 + i)[0]
                     for task in tasks}
            futures = [executor.submit(worker.step, batch, masks) for worker in workers]
            for future in futures:
                future.result()
            seen += batch[0].shape[0]
            if (i + 1) % 20 == 0:
                print(json.dumps({"event": "progress", "batches": i + 1, "windows": seen,
                                  "seconds": round(time.time() - start)}), flush=True)
            if opts.max_batches and i + 1 >= opts.max_batches:
                break
    protocol = {"split": "val", "n_windows": seen, "expected_windows": prepared.val_regions,
                "complete": seen == prepared.val_regions, "batch_size": 32, "eval_mask_seed": 2007,
                "mask_fraction": 0.15, "loss_mask_mode": "hide_cpg",
                "val_bed_sha256": hashlib.sha256((prep_dir / "validation_val_regions.bed").read_bytes()).hexdigest(),
                "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "seconds": round(time.time() - start)}
    with out.open("w") as handle:
        for worker in workers:
            for tag, _model, _args, epoch in worker.models:
                for (model_tag, task, name, stratum), sums in worker.sums.items():
                    if model_tag == tag:
                        row = {"model": tag, "epoch": epoch, "task": task, "track": name,
                               "stratum": stratum, **scores(sums), **protocol}
                        handle.write(json.dumps(row) + "\n")
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
