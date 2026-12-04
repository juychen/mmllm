"""Build eval-only metas that re-point pool6's data frame at genome-wide tiles.

`eval_unified_suite.py` rebuilds the split from the meta's `args` (dmr_csv /
test_bed / output_csv), so one meta per evaluation bed is all that is needed.
`output_csv` is redirected to a scratch dir: prepare_data() rewrites the split
BEDs next to output_csv, and we must not clobber the real run's split files.
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="results json of the run to evaluate")
ap.add_argument("--pool-plus-test", required=True, help="genomewide_pool_plus_test.bed")
ap.add_argument("--out-dir", required=True)
ap.add_argument("--tag", default="pool6")
ap.add_argument("--beds", nargs="+", required=True, help="TAG=BED evaluation beds")
opts = ap.parse_args()

base = json.loads(Path(opts.base).read_text(encoding="utf-8"))
out = Path(opts.out_dir)
out.mkdir(parents=True, exist_ok=True)
n_rows = sum(1 for line in open(opts.pool_plus_test, encoding="utf-8") if line.strip())
meta0 = dict(base["args"])
n_groups = 6 if meta0.get("use_all_input_groups") else 1
num_dmrs = n_rows * n_groups

for item in opts.beds:
    tag, bed = item.split("=", 1)
    meta = json.loads(Path(opts.base).read_text(encoding="utf-8"))
    args = dict(meta["args"])
    args["dmr_csv"] = opts.pool_plus_test
    args["test_bed"] = bed
    args["output_csv"] = str(out / f"eval_scratch_{tag}_results.csv")
    args["timestamp"] = f"eval{tag}"
    meta["args"] = args
    meta["results"][0]["num_dmrs"] = int(num_dmrs)
    path = out / f"meta_gw_{tag}.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    print(f"{tag}: {path}  num_dmrs={num_dmrs:,}  test_bed={bed}")
