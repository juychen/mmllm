"""Run with python tests/test_dmr_full.py from the repository root."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmr_full_plan import LENGTH, RADIUS, WIDTH, control_candidates, choose_control, windows
from xai_dmr_full import prepare_batch, summarize


class FullDMRTests(unittest.TestCase):
    def test_shared_window_and_boundary(self):
        span = LENGTH - WIDTH - 1
        sites = pd.DataFrame(dict(chr=["1"]*4, bin_id=[1]*4,
                                  center=[20000, 20000, 20000+span, 20001+span]))
        result = list(windows(sites, {"1": 100000}))
        self.assertEqual([len(x[2]) for x in result], [3, 1])
        for _, start, rows in result:
            for site in rows:
                self.assertGreaterEqual(site.center - RADIUS, start)
                self.assertLess(site.center + RADIUS + 1, start + LENGTH)

    def test_exact_match_and_interval_boundaries(self):
        cpg = np.zeros(LENGTH, dtype=bool)
        cpg[::100] = True
        # A called DMR covering offsets 501..1499. Touching is allowed.
        allowed, counts = control_candidates(cpg, 10000, np.array([[10501], [11500]]))
        self.assertIn(0, allowed)
        self.assertIn(1500, allowed)
        self.assertFalse(np.any((allowed > 0) & (allowed < 1500)))
        self.assertEqual(choose_control(allowed, counts, 5, 600)[1], 5)
        self.assertEqual(choose_control(allowed, counts, 10, 600)[1], 6)
        self.assertEqual(choose_control(allowed, counts, 0, 600), (-1, 0))

    def test_offset_to_genome_and_same_center(self):
        rows = pd.DataFrame(dict(dmr=["5mC|a", "5hmC|b"], chr=["2"]*2, center=[11250]*2,
                                 n_cpg=[2]*2, window_start=[10000]*2, segment_start=[11000]*2,
                                 control_start=[12000]*2, control_n_cpg=[1]*2))
        ids = torch.zeros((1, LENGTH), dtype=torch.long)
        for col in [10, 1000, 1500, 2000]:
            ids[0, col:col+2] = torch.tensor([1, 2])
        mask, selections = prepare_batch([list(rows.itertuples(index=False))], ids)
        self.assertEqual(mask.sum().item(), 2*WIDTH)
        self.assertEqual(len(selections), 4)
        values = {k: torch.full((1, LENGTH), float(k.bit_count()), dtype=torch.float64) for k in range(16)}
        dmr, ctrl, pos = summarize(values, "5mc", selections)
        self.assertEqual([x["pos"] for x in pos], [11000, 11500]*2)
        self.assertEqual([x["dmr"] for x in dmr], list(rows.dmr))
        self.assertEqual([x["paired_dmr"] for x in ctrl], list(rows.dmr))
        self.assertAlmostEqual(dmr[0]["phi_atac"], 1)
        self.assertAlmostEqual(dmr[0]["inter_5mc_atac"], 0)
        with self.assertRaises(ValueError):
            prepare_batch([list(rows.itertuples(index=False))], torch.zeros_like(ids))


if __name__ == "__main__":
    unittest.main()
