"""Build the eval-only meta that reproduces pool6's own CpG-island split.

pool6 was trained with `auto_3way` (no --test-bed): 63,205 / 9,520 / 7,412
windows, where the genomic-order tail happens to be chr8/9/X/Y.  Re-running the
same split is the only way to score a fine-tune snapshot on the *identical*
island val windows, so the delta against pool6 is paired.

  meta_island_auto.json  --split val  -> 9,520 windows  (island val, picking)
                         --split test -> 7,412 windows  (island test)
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="pool6 results json")
ap.add_argument("--dmr", required=True, help="cCRE_cpg.bed used by pool6")
ap.add_argument("--out-dir", required=True)
ap.add_argument("--num-dmrs", type=int, default=480822)
opts = ap.parse_args()

base = json.loads(Path(opts.base).read_text(encoding="utf-8"))
out = Path(opts.out_dir)
out.mkdir(parents=True, exist_ok=True)
meta = json.loads(Path(opts.base).read_text(encoding="utf-8"))
args = dict(meta["args"])
args["dmr_csv"] = opts.dmr
args["test_bed"] = None
args["output_csv"] = str(out / "eval_scratch_islandauto_results.csv")
args["timestamp"] = "evalislandauto"
meta["args"] = args
meta["results"][0]["num_dmrs"] = int(opts.num_dmrs)
path = out / "meta_island_auto.json"
path.write_text(json.dumps(meta), encoding="utf-8")
print(f"{path}  num_dmrs={opts.num_dmrs:,}  split=auto_3way")
