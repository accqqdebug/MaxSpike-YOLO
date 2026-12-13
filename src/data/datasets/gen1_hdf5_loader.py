"""Read RVT's original GEN1 event archives using the SpikSSD dataset interface."""
import numpy as np
import os
import torch

from data.datasets.gen1_od_dataset import GEN1DetectionDataset


class HDF5EventLoader:
    def __init__(self, path):
        import h5py
        import hdf5plugin
        self.file = h5py.File(path + '.h5', 'r')
        self.events = self.file['events']
        self.timestamps = self.events['t'][:]
        self.current_time = 0

    def seek_time(self, timestamp):
        self.current_time = timestamp

    def load_delta_t(self, duration):
        start = np.searchsorted(self.timestamps, self.current_time, side='left')
        end = np.searchsorted(self.timestamps, self.current_time + duration, side='left')
        result = np.empty(end - start, dtype=[('t', '<i8'), ('x', '<u2'),
                                               ('y', '<u2'), ('p', 'i1')])
        for field in result.dtype.names:
            result[field] = self.events[field][start:end]
        result['p'] = (result['p'] > 0).astype(np.int8)
        self.current_time += duration
        return result


class GEN1HDF5DetectionDataset(GEN1DetectionDataset):
    def build_dataset(self, path, save_file):
        import data.datasets.gen1_od_dataset as dataset
        old_loader = dataset.PSEELoader
        dataset.PSEELoader = HDF5EventLoader
        try:
            return super().build_dataset(path, save_file)
        finally:
            dataset.PSEELoader = old_loader


class GEN1ShardedDataset(GEN1DetectionDataset):
    """Author preprocessing cached by sequence to avoid loading a full split into RAM."""

    def __init__(self,args,mode='train'):
        import zipfile, io
        from pathlib import Path
        folder=Path(args.path)
        if mode=='train':
            key={'pilot_train100':'pair100','pilot_train200':'pair200'}.get(folder.name,'train')
        else:
            split='val' if mode=='val' or 'val_as_test' in folder.name else 'test'
            key=split+str(args.sample_size//1000)
        self.archive=Path(os.environ['GEN1_ARCHIVES'])/(key+'.zip')
        self.key=key
        with zipfile.ZipFile(self.archive) as z:
            samples=torch.load(io.BytesIO(z.read('index' if 'index' in z.NameToInfo else z.namelist()[0])))
            if len(z.infolist()) != len(samples)+1:
                raise ValueError(f"Incomplete dataset archive: {self.archive}")
        expected={'train':72146,'pair100':3066,'pair200':3066,'val100':20329,'val200':20329,'test100':30605,'test200':30605}[key]
        assert len(samples)==expected
        folder.mkdir(parents=True,exist_ok=True)
        filename=folder/(f"gen1_{mode}_{args.sample_size//1000}_{(args.sample_size//args.T)/1000}ms_{args.tbin}tbin.pt")
        torch.save(samples,filename)
        super().__init__(args,mode)
        self.reader=None
        print('FULL SPLIT',key,len(self.samples),flush=True)

    def read_record(self,index):
        import zipfile,io
        if self.reader is None:
            self.reader=zipfile.ZipFile(self.archive)
        raw=self.reader.read(str(index))
        return torch.load(io.BytesIO(raw))

    def __getitem__(self,index):
        previous=self.samples[index]
        self.samples[index]=self.read_record(index)
        try:return super().__getitem__(index)
        finally:self.samples[index]=previous

    def build_dataset(self, path, save_file):
        raise RuntimeError('Run prepare_gen1_shards.py before training.')
