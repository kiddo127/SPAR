import torch
from torch import nn
from backbone.linears import SimpleContinualLinear

import timm
import torch.nn.functional as F
import math
from timm.models.vision_transformer import Attention
from timm.models.layers import Mlp
from utils.rank_scheduler import compute_rank


class LoRAMlp(Mlp):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.,
                 rank_min=None, rank_max=None, **kwargs):
        super().__init__(in_features, hidden_features=hidden_features, out_features=out_features, drop=drop, **kwargs)

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self._cur_task = 0
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.role = 'student'
        self.norm = nn.Identity()  # timm>=0.9 Mlp has norm; timm<0.9 does not
        self.rank_min = rank_min
        self.rank_max = rank_max
        self.scores = []

        self.lora_A = None
        self.lora_B = None

    def add_task(self):
        self._cur_task += 1
        r = compute_rank(self._cur_task, self.hidden_features,
                         rank_min=self.rank_min, rank_max=self.rank_max,
                         scores=self.scores)
        self.lora_A = nn.Linear(self.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, self.hidden_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def merge_lora(self):
        if self.lora_A is None:
            return
        self.fc1.weight.data += self.lora_B.weight.data @ self.lora_A.weight.data
        self.lora_A = None
        self.lora_B = None

    def forward(self, x):
        if self.role == 'student' and self.lora_A is not None:
            lora_x = F.linear(x, self.lora_B.weight @ self.lora_A.weight)
        else:
            lora_x = 0

        x = self.fc1(x) + lora_x
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)

        return x


class LoRAAttention(Attention):
    def __init__(self, dim, num_heads=8, qkv_bias=True,
                 rank_min=None, rank_max=None, **kwargs):
        super().__init__(dim, num_heads=num_heads, qkv_bias=qkv_bias, **kwargs)

        self._cur_task = 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.role = 'student'
        self.rank_min = rank_min
        self.rank_max = rank_max
        self.scores = []

        self.lora_A = None
        self.lora_B = None

    def add_task(self):
        self._cur_task += 1

        dim = self.dim
        qkv_dim = self.dim * 3

        r = compute_rank(self._cur_task, qkv_dim,
                         rank_min=self.rank_min, rank_max=self.rank_max,
                         scores=self.scores)
        self.lora_A = nn.Linear(dim, r, bias=False)
        self.lora_B = nn.Linear(r, qkv_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def merge_lora(self):
        if self.lora_A is None:
            return
        self.qkv.weight.data += self.lora_B.weight.data @ self.lora_A.weight.data
        self.lora_A = None
        self.lora_B = None

    def forward(self, x, attn_mask=None):
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        if self.role == 'student' and self.lora_A is not None:
            lora_qkv = F.linear(x, self.lora_B.weight @ self.lora_A.weight).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            qkv = qkv + lora_qkv

        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if attn_mask is not None:
            attn = attn + attn_mask

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


def get_backbone(args, pretrained=True):
    name = args["backbone_type"].lower()
    if name == "pretrained_vit_b16_224" or name == "vit_base_patch16_224":
        model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
    elif name == "pretrained_vit_b16_224_in21k" or name == "vit_base_patch16_224_in21k":
        model = timm.create_model("vit_base_patch16_224_in21k", pretrained=True, num_classes=0)
    else:
        raise ValueError("Unknown backbone_type {}".format(args["backbone_type"]))
    model.out_dim = 768
    return model.eval()


class BaseNet(nn.Module):
    def __init__(self, args, pretrained):
        super(BaseNet, self).__init__()

        self.backbone = get_backbone(args, pretrained)

        rank_min = args.get('rank_min', None)
        rank_max = args.get('rank_max', None)

        for block in self.backbone.blocks:
            attn = block.attn
            dim = attn.qkv.in_features
            num_heads = attn.num_heads
            qkv_bias = attn.qkv.bias is not None
            attn_drop_rate = attn.attn_drop.p
            proj_drop_rate = attn.proj_drop.p

            lora_attn = LoRAAttention(
                dim=dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop_rate,
                proj_drop=proj_drop_rate,
                rank_min=rank_min,
                rank_max=rank_max,
            )

            lora_attn.qkv.weight.data = attn.qkv.weight.data.clone()
            if qkv_bias:
                lora_attn.qkv.bias.data = attn.qkv.bias.data.clone()

            lora_attn.proj.weight.data = attn.proj.weight.data.clone()
            if attn.proj.bias is not None:
                lora_attn.proj.bias.data = attn.proj.bias.data.clone()

            block.attn = lora_attn

        for block in self.backbone.blocks:
            mlp = block.mlp
            in_features = mlp.fc1.in_features
            hidden_features = mlp.fc1.out_features
            out_features = mlp.fc2.out_features
            drop1_rate = mlp.drop1.p if hasattr(mlp, 'drop1') else 0.0
            drop2_rate = mlp.drop2.p if hasattr(mlp, 'drop2') else 0.0
            drop_rate = max(drop1_rate, drop2_rate)

            lora_mlp = LoRAMlp(
                in_features=in_features,
                hidden_features=hidden_features,
                out_features=out_features,
                drop=drop_rate,
                rank_min=rank_min,
                rank_max=rank_max,
            )

            lora_mlp.fc1.weight.data = mlp.fc1.weight.data.clone()
            if mlp.fc1.bias is not None:
                lora_mlp.fc1.bias.data = mlp.fc1.bias.data.clone()

            lora_mlp.fc2.weight.data = mlp.fc2.weight.data.clone()
            if mlp.fc2.bias is not None:
                lora_mlp.fc2.bias.data = mlp.fc2.bias.data.clone()

            block.mlp = lora_mlp

        self.fc = None
        self._device = args["device"][0]

        self.model_type = 'vit'

    @property
    def feature_dim(self):
        return self.backbone.out_dim

    def extract_vector(self, x):
        return self.backbone(x)

    def forward(self, x):
        x = self.backbone(x)
        out = self.fc(x)
        out.update({"features": x})

        return out

    def update_fc(self, nb_classes):
        pass

    def generate_fc(self, in_dim, out_dim):
        pass


class SPARNet(BaseNet):

    def __init__(self, args, pretrained=True, fc_with_ln=False):
        super().__init__(args, pretrained)
        self.fc_with_ln = fc_with_ln
        self.cosine_scale = args.get('cosine_scale', 0.0)

    def update_fc(self, nb_classes, freeze_old=True):
        if self.fc is None:
            self.fc = self.generate_fc(self.feature_dim, nb_classes)
        else:
            self.fc.update(nb_classes, freeze_old=freeze_old)

    def generate_fc(self, in_dim, out_dim):
        fc = SimpleContinualLinear(in_dim, out_dim, cosine_scale=self.cosine_scale)
        return fc

    def forward(self, x, bcb_no_grad=False, fc_only=False):
        if fc_only:
            return self.fc(x)
        if bcb_no_grad:
            with torch.no_grad():
                x = self.backbone(x)
        else:
            x = self.backbone(x)
        out = self.fc(x)
        out.update({"features": x})
        return out
