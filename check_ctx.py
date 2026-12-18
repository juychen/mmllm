"""Compare the unmasked context-swap results with the old masked run, and print closer stats."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option('display.width', 280)
pd.set_option('display.max_columns', 40)

p = argparse.ArgumentParser()
p.add_argument('--dir', required=True)
p.add_argument('--old', required=True)
a = p.parse_args()
d = Path(a.dir)
old = Path(a.old)

s = pd.read_csv(d / 'summary.tsv', sep='\t')
q = s[(s.region != 'All') & (s.mark != 'Both')].copy()
print('=== closer stats (own-context vs swapped)')
for cfg in ['swap_atac', 'swap_rna', 'swap_other', 'swap_all']:
    z = q[q.config == cfg]
    if not len(z):
        continue
    cols = [c for c in ['matched_closer_MW', 'swapped_closer_MW', 'tie_MW', 'closer_frac_MW',
                        'matched_closer_MC', 'swapped_closer_MC', 'tie_MC', 'closer_frac_MC',
                        'matched_closer_both', 'swapped_closer_both'] if c in z.columns]
    print(f'--- {cfg}')
    print(z[['region', 'mark', 'covered'] + cols].round(3).to_string(index=False))

print('\n=== old masked summary (correct ATAC = arm that should reproduce atac_only)')
o = pd.read_csv(old / 'summary.tsv', sep='\t')
print(list(o.columns))
oc = o[(o.region != 'All') & (o.mark != 'Both')]
print(oc[['region', 'mark', 'config', 'N', 'concordance', 'balanced', 'r', 'mae_delta', 'level_mae']].round(3).to_string(index=False))

print('\n=== validation: atac_only (new) vs same-Arm cols old')
# old summary has 'same' metrics for the arm with both atac and meth? we compare numeric columns by hand
new = q[q.config == 'atac_only'][['region', 'mark', 'N', 'concordance', 'r', 'mae_delta', 'level_mae']]
print(new.round(6).to_string(index=False))
occ = o[(o.region != 'All') & (o.mark == 'Both')]
print('\nold both-mark (candidate-level) rows:')
print(occ[['region', 'mark', 'config', 'N', 'concordance', 'balanced', 'r', 'mae_delta', 'level_mae']].round(3).to_string(index=False))
