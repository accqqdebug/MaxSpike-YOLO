from pathlib import Path
import torch

def load_head_ablation(module, parent, screened):
    additions = (
        ('head.classification_head.task_features', module.head.classification_head.task_features),
        ('head.regression_head.task_features', module.head.regression_head.task_features),
        ('neck.head_bottlenecks', module.neck.head_bottlenecks),
        ('proposal_head', module.proposal_head),
    )
    if len(screened) != len(additions): raise ValueError('Expected four screened 0124 parameter groups')
    state = dict(parent)
    for (prefix, layer), weights in zip(additions, screened):
        layer.load_state_dict(weights, strict=True)
        state.update({prefix+'.'+k:v for k,v in weights.items()})
    module.load_state_dict(state, strict=True)

def initialize_joint(module, root):
    ckpt = Path((root/'predecessor'/'best_for_test.txt').read_text().strip())
    load_head_ablation(module, torch.load(ckpt,map_location='cpu')['state_dict'],torch.load(root/'weights.pt',map_location='cpu'))
    print('Initialized from group 6 validation-best and screened 0124:',ckpt,flush=True)
