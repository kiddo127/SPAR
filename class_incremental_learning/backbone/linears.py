'''
Reference:
https://github.com/hshustc/CVPR19_Incremental_Learning/blob/master/cifar100-class-incremental/modified_linear.py
'''
import torch
from torch import nn
from torch.nn import functional as F
from timm.models.layers import trunc_normal_

fc_bias = True
with_norm = False


class SimpleContinualLinear(nn.Module):
    def __init__(self, embed_dim, nb_classes, with_norm=with_norm, cosine_scale=0.0):
        super().__init__()

        self.embed_dim = embed_dim
        self.with_norm = with_norm
        self.cosine_scale = cosine_scale
        heads = []

        single_head = []
        if with_norm:
            single_head.append(nn.LayerNorm(embed_dim))

        single_head.append(nn.Linear(embed_dim, nb_classes, bias=fc_bias))
        head = nn.Sequential(*single_head)

        heads.append(head)
        self.heads = nn.ModuleList(heads)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def update(self, nb_classes, freeze_old=True):
        single_head = []
        if self.with_norm:
            single_head.append(nn.LayerNorm(self.embed_dim))

        _fc = nn.Linear(self.embed_dim, nb_classes, bias=fc_bias)
        trunc_normal_(_fc.weight, std=.02)
        if _fc.bias is not None:
            nn.init.constant_(_fc.bias, 0)
        single_head.append(_fc)
        new_head = nn.Sequential(*single_head)

        if freeze_old:
            for p in self.heads.parameters():
                p.requires_grad = False

        self.heads.append(new_head)

    def forward(self, x):
        out = []
        for ti in range(len(self.heads)):
            if self.cosine_scale > 0:
                lin = self.heads[ti][-1]
                out.append(self.cosine_scale * F.linear(
                    F.normalize(x, p=2, dim=1),
                    F.normalize(lin.weight, p=2, dim=1)))
            else:
                out.append(self.heads[ti](x))
        out = {'logits': torch.cat(out, dim=1)}
        return out
