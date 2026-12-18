"""Condition-matched, swapped and DNA-only predictions on group-level CG DMRs."""
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyBigWig
import pysam
import torch
from torch.utils.data import DataLoader, Dataset
from models import MultiQueryMaskedPretrainingModel
from data import scale_atac_tensor

L = 16384
MARKS = ('5mC','5hmC')
CONDITIONS = ('MW','MC')
MODELS = {
 'pool6': 'output/ALL_GROUPS/cCRE_cpg_mixedbudget_whole/scratch30ep/2026-11-17-20-13-29_pooled6_mbwhole_best_480822.pt',
 'mix50': 'output/ALL_GROUPS/mix50_island_outside/scratch3ep/2026-12-07-16-07-30_M_gwft_best_758436.pt'
}
BASES = np.zeros(256, dtype=np.uint8)
BASES[list(b'ACGT')] = np.arange(4)

def make_windows(frame, sizes):
    """Keep whole DMRs inside 16kb, using the same flanks for both conditions."""
    windows = []
    for chrom, sub in frame.groupby('chr', sort=False):
        records = []
        def emit():
            midpoint = (records[0][1] + right) // 2
            left = max(0,min(midpoint - L//2, sizes['chr'+chrom]-L-2))
            assert left < records[0][1] and right < left + L
            windows.append((chrom, left, records))
        for i, start, end in sub[['start','end']].itertuples():
            if records and end > records[0][1]+12000:
                emit()
                records = []
            right = max(right,end) if records else end
            records.append((i,start,end))
        if records:
            emit()
    return windows

def coverage(tab, chrom, start, end):
    out = np.full(end-start,np.nan)
    for line in tab.fetch(chrom,start,end):
        _, a, b, value = line.split()[:4]
        out[max(int(a)-start,0):min(int(b),end)-start] = float(value)
    return out

class Windows(Dataset):
    def __init__(self, root, brain, windows):
        self.root, self.brain, self.windows = root, brain, windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        if not hasattr(self, 'fa'):
            self.fa = pysam.FastaFile(str(self.root/'GRCm38.p6.genome.fa'))
            self.bw = [pyBigWig.open(str(self.root/'atac'/f'{self.brain}_{g}_track.bw')) for g in CONDITIONS]
            self.tabs = [pysam.TabixFile(str(self.root/'processed_meth'/f'{g}_{self.brain}.CG.{m}.bedGraph.gz'))
                         for m in ('m','h') for g in CONDITIONS]
        chrom, lo, records = self.windows[index]
        seq = np.frombuffer(self.fa.fetch('chr'+chrom,lo,lo+L).upper().encode(),dtype=np.uint8)
        assert len(seq)==L
        cpg = (seq[:-1]==67) & (seq[1:]==71)
        # Match the training loader's +1 bigWig offset. DNA and truth use BED coordinates.
        atac = np.stack([bw.values('chr'+chrom if 'chr'+chrom in bw.chroms() else chrom,
                                   lo+1,lo+L+1,numpy=True) for bw in self.bw])
        atac = np.nan_to_num(atac, nan=0.)
        sites = []
        for i,a1,b in records:
            a = a1 - 1  # source calls are 1-based closed. Reference tracks use BED.
            relative = np.flatnonzero(cpg[a-lo:b-lo])
            obs = np.stack([coverage(t,chrom,a,b)[relative] for t in self.tabs]).reshape(2,2,-1)
            for k, mark in enumerate(MARKS):
                paired = np.isfinite(obs[k]).all(axis=0)
                y = obs[k][:,paired].mean(axis=1) if paired.any() else [np.nan]*2
                sites.append((i, k, lo, len(relative), relative[paired]+a-lo, y))
        return BASES[seq], atac, sites

def collate(batch):
    return (torch.from_numpy(np.stack([x[0] for x in batch])),
            torch.from_numpy(np.stack([x[1] for x in batch])),
            [x[2] for x in batch])

def load_model(path):
    ckpt = torch.load(path,map_location='cpu',weights_only=False)
    cfg = ckpt['args']
    assert (cfg['query_tracks']==['5mc','5hmc'] and cfg['target_length']==L
            and not cfg['clip_at_zero'] and cfg['atac_scaling']=='minmax'
            and cfg['context_mode']=='all-others')
    net = MultiQueryMaskedPretrainingModel(seq_len=L,**{k:cfg[k] for k in
        ('hidden_dim','num_blocks','fusion_type','context_mode','use_positional_encoding')})
    net.load_state_dict(ckpt['model_state_dict'],strict=True)
    return net.requires_grad_(False).eval().cuda()

@torch.inference_mode()
def forward(net, bases, atac, check):
    n = len(bases)
    dna = torch.eye(4,device='cuda')[bases.cuda().long()].repeat(3,1,1)
    at = scale_atac_tensor(atac.cuda().transpose(0,1).reshape(2*n,L),'minmax')
    at = torch.cat([at,torch.zeros_like(at[:n])])[:,:,None]
    no = torch.zeros((3*n,1,1),device='cuda')
    present = no.clone()
    present[:2*n]=1
    empty = torch.zeros_like(at)
    def predict(signal, hidden, flag):
        return torch.stack(net([hidden,hidden],dna,[signal,hidden],query_present=[no,no],
                               track_present=[flag,no]),dim=0).squeeze(-1)
    y = predict(at,empty,present)
    if check:
        # Hidden inputs cannot influence predictions. Swapping the input swaps output.
        perm = torch.arange(3*n, device='cuda').reshape(3,n)[[1,0,2]].flatten()
        alt = at[perm]
        alt[2*n:] = 0.8
        z = predict(alt,torch.ones_like(empty),present)
        torch.testing.assert_close(z,y[:,perm],atol=2e-4,rtol=1e-5)
    if not y.isfinite().all():
        raise ValueError('Nonfinite predictions')
    return y.reshape(2,3,n,L).cpu().numpy()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('brain',choices=['AMY','HIP','PFC'])
    p.add_argument('--model',choices=MODELS,default='pool6')
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument('--limit',type=int)
    p.add_argument('--affected',action='store_true',help='Recompute windows with a forward CpG at the left boundary only')
    args=p.parse_args()
    df = pd.read_csv(args.out/'input_calls.tsv',sep='\t',dtype={'chr':str})
    df = df[df.region.eq(args.brain)].sort_values(['chr','start','end','mod']).reset_index(drop=True)
    assert not df.dmr.duplicated().any() and df['mod'].isin(MARKS).all()
    with pysam.FastaFile(str(args.root/'GRCm38.p6.genome.fa')) as fa:
        windows=make_windows(df,dict(zip(fa.references,fa.lengths)))[:args.limit]
    if args.shards>1:
        windows=windows[args.shard::args.shards]
    if args.affected:
        with pysam.FastaFile(str(args.root/'GRCm38.p6.genome.fa')) as fa:
            windows=[w for w in windows if any(fa.fetch('chr'+w[0],a-1,a+1).upper()=='CG'
                                               for _,a,_ in w[2])]
    print(args.brain, len(df),len(windows),MODELS[args.model],flush=True)
    it=iter(DataLoader(Windows(args.root,args.brain,windows),batch_size=args.batch,
                       collate_fn=collate,num_workers=args.workers))
    net=load_model(MODELS[args.model])
    rows=[]
    start=time.monotonic()
    for step,(dna,atac,sites) in enumerate(it):
        pred=forward(net,dna,atac,step==0)
        for j,group in enumerate(sites):
            for i,k,lo,nref,cols,y in group:
                values=pred[k,:,j][:,cols].mean(axis=1,dtype=np.float64) if len(cols) else [np.nan]*3
                rows.append((i,MARKS[k],lo,nref,len(cols),*y,*values))
        if step%20==0:
            print(step,len(rows),round(time.monotonic()-start,1),flush=True)
    res=pd.DataFrame(rows,columns=['idx','mark','window_start','nref','n','obs_MW','obs_MC',
                                   'pred_MW','pred_MC','pred_DNA']).join(df,on='idx')
    assert args.affected or args.limit or args.shards>1 or (len(res)==2*len(df) and not res.duplicated(['dmr','mark']).any())
    path=args.out/(args.model+'_'+args.brain+(f'_{args.shard}' if args.shards>1 else '')+('_patch' if args.affected else '')+('_test' if args.limit else '')+'.tsv')
    res.drop(columns='idx').to_csv(path,sep='\t',index=False)
    print('done',path,len(res),time.monotonic()-start)

if __name__=='__main__':
    main()
