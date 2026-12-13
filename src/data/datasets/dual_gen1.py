from copy import copy
from pathlib import Path
import torch
from torch.utils.data import Dataset
from data.datasets.gen1_hdf5_loader import GEN1ShardedDataset


class PairedGEN1(Dataset):
    def __init__(self,args,mode,short_path):
        long=copy(args);long.augmentation=False
        short=copy(long);short.sample_size=100000;short.path=str(short_path)
        self.long=GEN1ShardedDataset(long,mode); self.short=GEN1ShardedDataset(short,mode)
        if self.long.samples!=self.short.samples:raise ValueError("GEN1 window indices do not match")

    def __len__(self):return len(self.long)

    def __getitem__(self,index):
        x,t=self.long[index][:2];y,u=self.short[index][:2]
        if not torch.equal(t['boxes'],u['boxes']) or not torch.equal(t['labels'],u['labels']):
            raise ValueError("GEN1 label mismatch between windows")
        return [(x,t,y)]


class MixedGEN1(Dataset):
    def __init__(self,original,paired,train_short=False):
        self.original=original
        self.paired=paired
        self.train_short=train_short
    def __len__(self):return len(self.original)+len(self.paired)
    def __getitem__(self,i):
        if i>=len(self.original):
            j=i-len(self.original)
            group=self.paired[j]
            if self.train_short and j%2:
                return [(short,target,None) for _,target,short in group]
            return group
        z=self.original[i]
        return [(z[k],z[k+1],None) for k in (0,2) if len(z)>k and z[k] is not None]


def paired_collate(batch):
    samples=[s for group in batch for s in group]
    return torch.stack([s[0] for s in samples]),[s[1] for s in samples],{i:s[2] for i,s in enumerate(samples) if s[2] is not None}
