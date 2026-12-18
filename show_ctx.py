"""Print compact context-swap tables."""
import argparse
from pathlib import Path

import pandas as pd

pd.set_option('display.width', 260)
pd.set_option('display.max_columns', 40)

p = argparse.ArgumentParser()
p.add_argument('--dir', required=True)
a = p.parse_args()
d = Path(a.dir)

s = pd.read_csv(d / 'summary.tsv', sep='\t')
q = s[s.region != 'All'].copy()
q['group'] = q['region'] + ' ' + q['mark']
for metric in ['balanced', 'r', 'mae_delta', 'level_mae', 'majority', 'N']:
    print(f'\n=== {metric}')
    print(q.pivot(index='config', columns='group', values=metric).round(3).to_string())
print('\n=== calls/covered per region mark (from summary, matched row)')
print(q[q.config == 'matched'][['region', 'mark', 'calls', 'covered', 'N', 'up', 'down', 'majority']].to_string(index=False))

o = pd.read_csv(d / 'other_modality.tsv', sep='\t')
print('\n=== other modality')
print(o.round(3).to_string(index=False))

f = pd.read_csv(d / 'context_following.tsv', sep='\t')
print('\n=== context following')
print(f.round(3).to_string(index=False))

b = pd.read_csv(d / 'direction_by_other.tsv', sep='\t')
b = b[b.region != 'All']
print('\n=== direction by other (matched, swap_other, other_only, atac_only, swap_atac, swap_rna)')
sel = ['matched', 'swap_other', 'other_only', 'atac_only', 'swap_atac', 'swap_rna', 'swap_all']
t = b[b.config.isin(sel)].pivot_table(index=['region', 'mark', 'state'], columns='config', values='balanced')
print(t.round(3).to_string())
print('\n=== direction by other: N')
print(b[b.config == 'matched'].pivot_table(index=['region', 'mark', 'state'], values='N').to_string())

for fn in ['naive_baselines.tsv', 'direction_by_context.tsv', 'prediction_sensitivity.tsv']:
    if (d / fn).exists():
        z = pd.read_csv(d / fn, sep='\t')
        print(f'\n=== {fn}')
        print(z.round(3).to_string(index=False))
