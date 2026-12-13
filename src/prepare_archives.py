"""Build the seven T=5 record archives from raw GEN1 annotation and event files."""
import argparse
import io
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from data.datasets.gen1_hdf5_loader import HDF5EventLoader
from data.datasets.gen1_od_dataset import GEN1DetectionDataset
from prophesee_utils.io.psee_loader import PSEELoader

COUNTS = dict(train=72146, pair100=3066, pair200=3066,
              val100=20329, val200=20329, test100=30605, test200=30605)


def annotations(path):
    boxes = np.load(path)
    boxes.dtype.names = tuple('t' if n == 'ts' else n for n in boxes.dtype.names)
    if not len(boxes):
        return []
    return np.split(boxes, np.unique(boxes['t'], return_index=True)[1][1:])


def select_pairs(paths):
    pools = {True: [], False: []}
    for path in paths:
        for group in annotations(path):
            timestamp = int(group['t'][0])
            if timestamp >= 200000:
                pedestrian = ((group['class_id'] == 1) & (group['h'] >= 20)
                              & (group['w'] >= 20)).any()
                pools[bool(pedestrian)].append((path.name, timestamp))
    selected = set()
    rng = np.random.default_rng(277)
    for pedestrian, count in [(True, 800), (False, 2272)]:
        pool = pools[pedestrian]
        for index in rng.choice(len(pool), min(count, len(pool)), replace=False):
            selected.add(pool[index])
    return selected


def detector(duration):
    obj = GEN1DetectionDataset.__new__(GEN1DetectionDataset)
    obj.tbin, obj.C, obj.T = 2, 4, 5
    obj.sample_size = duration
    obj.quantization_size = [duration // 5, 1, 1]
    obj.h = obj.quantized_h = 240
    obj.w = obj.quantized_w = 304
    return obj


def serialize(value):
    buf = io.BytesIO()
    torch.save(value, buf)
    return buf.getvalue()


def empty_sample(target):
    return ((torch.empty(0, 3, dtype=torch.int16),
             torch.empty(0, 4, dtype=torch.bool)), target)


def build(raw, output, split):
    paths = sorted((raw / split).glob('*_bbox.npy'))
    if not paths:
        raise FileNotFoundError(f'No *_bbox.npy files under {raw / split}')
    paired = select_pairs(paths) if split == 'train' else set()
    keys = ['train', 'pair100', 'pair200'] if split == 'train' else [split+'100', split+'200']
    short, long = detector(100000), detector(200000)
    index = {k: [] for k in keys}
    with ExitStack() as stack:
        zips = {k: stack.enter_context(ZipFile(output / (k+'.partial'), 'w',
                     compression=ZIP_DEFLATED, compresslevel=1)) for k in keys}
        for path in paths:
            stem = path.name[:-9]
            dat = str(path.with_name(stem+'_td.dat'))
            reader = HDF5EventLoader(dat) if Path(dat+'.h5').exists() else PSEELoader(dat)
            local = dict.fromkeys(keys, 0)

            def append(key, record):
                zips[key].writestr(str(len(index[key])), serialize(record))
                index[key].append((stem+'.pt', local[key]))
                local[key] += 1

            try:
                for group in annotations(path):
                    short_sample = short.create_sample(reader, group)
                    if split == 'train':
                        if short_sample is not None:
                            append('train', short_sample)
                        if (path.name, int(group['t'][0])) not in paired:
                            continue
                    long_sample = long.create_sample(reader, group)
                    if split == 'train' and long_sample is None:
                        continue
                    target = short.create_targets(group)
                    prefix = 'pair' if split == 'train' else split
                    append(prefix+'100', short_sample if short_sample is not None else empty_sample(target))
                    append(prefix+'200', long_sample if long_sample is not None else empty_sample(target))
            finally:
                if isinstance(reader, HDF5EventLoader):
                    reader.file.close()
                elif hasattr(reader, '_file'):
                    reader._file.close()
        for k in keys:
            if len(index[k]) != COUNTS[k]:
                raise ValueError(f'{k}: got {len(index[k])}, expected {COUNTS[k]}; check raw split')
            zips[k].writestr('index', serialize(index[k]))
    for k in keys:
        (output / (k+'.partial')).replace(output / (k+'.zip'))
        print(f'{k}: {len(index[k])} windows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split', required=True, choices=['train','val','test'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    build(args.raw, args.output, args.split)
