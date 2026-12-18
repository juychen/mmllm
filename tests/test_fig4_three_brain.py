"""Run with python tests/test_fig4_three_brain.py from the repository root."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fig4_screen import (BRAINS, FLANK, LENGTH, WIDTH, classify, common, grid, screen, select)
from fig4_pool6 import KEYS, forward, inputs
from models import MultiQueryMaskedPretrainingModel


class ScreenTests(unittest.TestCase):
    def test_brains_thresholds_and_stable(self):
        for i, b in enumerate(BRAINS):
            h = np.roll([15., 0., 5.], i)
            self.assertEqual(classify(h), b + "_high")
            self.assertEqual(classify(15-h), b + "_low")
        self.assertEqual(classify([0., 0., 3.]), "stable")
        self.assertEqual(classify([0., 6., 16.]), "other")
        self.assertEqual(classify([0., 5., 14.99]), "other")

    def test_supported_zeros_and_no_selection_on_validation_values(self):
        calls = np.zeros((8, 12, 4), dtype=int)
        calls[:, :, 0] = 5
        calls[:, :2, 1] = 1
        bins = [("chr9", 25000, 8, 0)]
        df = screen(bins, calls)
        self.assertEqual(df.label[0], "AMY_high")
        self.assertEqual(df.h_PFC[0], 0)
        calls[:, 6:, 1] = 5
        pd.testing.assert_frame_equal(df, screen(bins, calls))
        calls[2, 6, 0] = 4
        self.assertEqual(screen(bins, calls).label[0], "AMY_high")
        self.assertEqual(screen(bins, calls).n_MW51E[0], 7)
        calls[1, 4, 0] = 0
        self.assertEqual(screen(bins, calls).label[0], "insufficient_depth")
        d, mw, mc = common(calls)
        self.assertEqual((d & mw & mc).sum(), 6)

    def test_centered_window_and_train_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {k: Path(tmp)/k for k in ["train", "val", "test"]}
            lo = 50000-FLANK
            def line(a):
                return f"chr8\t{a+1}\t{a+LENGTH}\t12\n"
            paths["test"].write_text(line(lo)+line(lo)+line(lo+WIDTH))
            paths["train"].write_text(line(lo-LENGTH))
            paths["val"].write_text(line(lo+LENGTH+WIDTH))
            np.testing.assert_array_equal(list(grid(paths))[0][1], [50000, 50500])
            paths["train"].write_text(line(lo-LENGTH+1))
            np.testing.assert_array_equal(list(grid(paths))[0][1], [50500])
            paths["val"].write_text(line(lo+LENGTH+WIDTH-1))
            self.assertFalse(list(grid(paths)))

    def test_pilot_excludes_reviewed_and_low_coverage(self):
        df = pd.DataFrame(dict(chrom="chr9", start0=np.arange(6)*500, reviewed=[True]+[False]*5,
                               n_MW51E=[8, 7, 8, 8, 9, 10], effect=[10, 11, 14, 12, 17, 0],
                               label=["AMY_high"]*5+["stable"], n_discovery=10, depth=12,
                               h_mean=5, annotation="promoter"))
        plan = select(df, 1, 0, 5)
        self.assertEqual(list(plan.index), [2, 5])
        self.assertTrue(plan.representative[2])


class ModelTests(unittest.TestCase):
    def test_two_cyclic_swaps(self):
        self.assertEqual(len(KEYS), 19)
        for i in range(3):
            for step in [1, 2]:
                j = (i+step) % 3
                self.assertEqual(inputs(f"swap_ATAC_{step}", i), (j, i, False))
                self.assertEqual(inputs(f"swap_5mC_{step}", i), (i, j, False))
                self.assertEqual(inputs(f"swap_both_{step}", i), inputs("E", j))
            self.assertEqual(inputs("A", i), (None, None, False))

    def test_center_hidden_only_in_methylation(self):
        torch.manual_seed(12)
        model = MultiQueryMaskedPretrainingModel(seq_len=48, hidden_dim=8, num_blocks=1,
                                                 context_mode="all-others").eval()
        # Mimic a trained whole-track checkpoint. The default zero query token
        # nulls CrossHyena’s multiplicative gate at initialization.
        torch.nn.init.normal_(model.query_mask_tokens[1])
        dna = torch.randn(2, 48, 4)
        m, a = torch.randn(2, 48, 1), torch.randn(2, 48, 1)
        yes = torch.ones(2, 1, 1)
        no = torch.zeros_like(yes)
        hide = torch.zeros_like(m, dtype=torch.bool)
        hide[:, 12:24] = True
        with torch.no_grad():
            base = forward(model, dna, m, a, yes, yes, hide)
            torch.testing.assert_close(base, forward(model, dna, m+100*hide, a, yes, yes, hide))
            self.assertFalse(torch.equal(base, forward(model, dna, m, a+100*hide, yes, yes, hide)))
            d = forward(model, dna, m, a, yes, no, hide)
            ref = model([m, m], dna, [a, a], position_mask=hide.float(),
                        query_present=[yes, no], track_present=[no, no])[1][..., 0]
            torch.testing.assert_close(d, ref)
            full = forward(model, dna, m, a, yes, yes, hide & False)
            ref = model([m, m], dna, [a, a], query_present=[yes, no],
                        track_present=[yes, no])[1][..., 0]
            torch.testing.assert_close(full, ref)
            self.assertFalse(model.query_norms[0]._forward_hooks)


if __name__ == "__main__":
    unittest.main()
