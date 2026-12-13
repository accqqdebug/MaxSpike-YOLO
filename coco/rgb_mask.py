import torch

def foreground(targets,seq):
    """Rasterize the union of all GT rectangles on the pixel-center lattice."""
    h,w=seq.shape[-2:];stride=w+1;plane=(h+1)*stride
    grid=torch.zeros(len(targets)*plane,device=seq.device,dtype=torch.int32)
    boxes = [target['boxes'] for target in targets]
    b = (torch.cat(boxes) - .5).ceil().long()
    offsets = torch.cat([b.new_full((len(box),), i * plane) for i, box in enumerate(boxes)])
    x0, x1 = b[:,0].clamp(0,w), b[:,2].clamp(0,w)
    y0, y1 = b[:,1].clamp(0,h), b[:,3].clamp(0,h)
    indices = torch.stack((y0*stride+x0, y1*stride+x1, y1*stride+x0, y0*stride+x1)) + offsets
    signs=grid.new_tensor([1,1,-1,-1])[:,None].expand_as(indices)
    grid.index_add_(0,indices.flatten(),signs.reshape(-1))
    sums=grid.view(len(targets),h+1,w+1).cumsum(1).cumsum(2)
    return (sums[:,:h,:w]>0)[:,None].float()
