#!/usr/bin/env python
"""Diagnostic: hide both C and G of selected CpGs, without a flank buffer.

Keeps the same seed-2007, batch-32 selection as the existing hole0 protocol.
This is explicitly a separate condition, not a silent change to hole0.
"""
import hashlib
import json
from pathlib import Path
import sys

import eval_holegrid_val as E


def main():
    if '--tasks' not in sys.argv or sys.argv[sys.argv.index('--tasks') + 1] != 'hole0':
        raise SystemExit('This diagnostic requires --tasks hole0')
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    original = E.R.sample_cpg_pair_masks

    def paired(base_ids, fraction, bp, seed=None):
        if bp != 0:
            raise ValueError('Only the unbuffered paired-CpG diagnostic is supported')
        _hide, selected_c = original(base_ids, fraction, 0, seed=seed)
        hide = selected_c.clone()
        hide[:, 1:] = torch.maximum(hide[:, 1:], selected_c[:, :-1])
        return hide, selected_c

    import torch
    E.R.sample_cpg_pair_masks = paired
    E.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    for row in rows:
        row['task'] = 'paired_cpg0'
        row['position_mask_definition'] = 'selected C and its adjacent G; no flank buffer'
        row['diagnostic_code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    print('[paired diagnostic done]', flush=True)


if __name__ == '__main__':
    main()
