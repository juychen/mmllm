"""Print old masked-run summary rows and compare with new atac_only arm."""
import argparse
from pathlib import Path

import pandas as pd

pd.set_option('display.width', 280)
pd.set_option('display.max_columns', 40)

p = argparse.ArgumentParser()
p.add_argument('--old', required=True)
p.add_argument('--new', required=True)
a = p.parse_args()

o = pd.read_csv(Path(a.old) / 'summary.tsv', sep='\t')
print('subsets:', sorted(o.subset.unique()))
print('regions:', sorted(o.region.unique()))
print('marks:', sorted(o.mark.unique()))
cols = ['subset', 'region', 'mark', 'N', 'concordance', 'balanced', 'r', 'mae_matched', 'mae_swapped', 'mae_DNA', 'mae_delta', 'gain_level', 'gain_delta']
oc = o[(o.region != 'All') & (o.mark != 'Both') & (o.subset == 'own')]
print('\nold candidates rows:')
print(oc[cols].round(3).to_string(index=False))

n = pd.read_csv(Path(a.new) / 'summary.tsv', sep='\t')
nq = n[(n.region != 'All') & (n.mark != 'Both') & (n.config == 'atac_only')]
print('\nnew atac_only rows:')
print(nq[['region', 'mark', 'N', 'concordance', 'balanced', 'r', 'mae_delta', 'level_mae']].round(3).to_string(index=False))

print('\nold candidates subset counts:')
print(oc.groupby(['region', 'mark'])[['N', 'concordance']].agg(['count', 'max']).to_string())

