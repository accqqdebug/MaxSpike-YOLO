"""Sample the first two 5D-PANet output levels in the original view."""
import torch
from torchvision.ops import roi_align


def neck_readout(features, boxes, shape):
    channels=[]; borders=[]
    for feature in features[:2]:
        h,w=feature.shape[-2:]
        scale=boxes.new_tensor([w/shape[1],h/shape[0],w/shape[1],h/shape[0]])
        patch=roi_align(feature.detach().float(),[boxes*scale],(3,3),sampling_ratio=2,aligned=True)
        assert patch.shape[1]==128
        channels.append(patch.mean((-1,-2)))
        # Keep left and right regions separate. Group pooling reduces the boundary readout size.
        spatial=patch.reshape(len(boxes),16,8,3,3).mean(2)
        borders.append(spatial.mean(2)[:,:,[0,2]].flatten(1))
    return torch.cat(channels+borders,1)
