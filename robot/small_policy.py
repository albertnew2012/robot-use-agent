"""A small policy for the toy airplane, trained from scratch on this repo's demonstrations (train/train_small.py).

Two pictures (front and wrist camera), the hand's state and the step's sentence go in; the next HORIZON actions
come out in one go. It is the recipe of ACT (Zhao et al. 2023, "action chunking with transformers") without its
variational part: a ResNet-18 per camera, a transformer encoder over the picture patches, and a decoder with one
query per future action, trained with an L1 loss. About 25 million weights, against 3 billion in GR00T N1.7, so it
trains in an hour or two on one 24 GB card and answers in a few milliseconds inside the simulator's own process.
The sentence is not read as language: each of the seven sentences the demonstrations use has a learned vector.
"""
import math
import os

import torch
import torch.nn as nn

RESNET = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")  # torchvision's ImageNet weights


def position_code(h, w, d):
    """A sine and cosine code for each cell of a feature map, so that the transformer knows where a patch is."""
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    freq = torch.exp(torch.arange(d // 4, dtype=torch.float32) * (-math.log(10000.0) / (d // 4)))
    parts = [f(v[..., None] * freq) for v in (x, y) for f in (torch.sin, torch.cos)]
    return torch.cat(parts, -1).reshape(h * w, d)


def trunk(pretrained):
    """ResNet-18 up to its third stage: a 256 pixel picture becomes 16 x 16 cells of 256 numbers."""
    import torchvision

    net = torchvision.models.resnet18(weights=None, norm_layer=torchvision.ops.FrozenBatchNorm2d)
    if pretrained and os.path.exists(RESNET):
        net.load_state_dict(torch.load(RESNET, map_location="cpu"))
    return nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)


class SmallPolicy(nn.Module):
    def __init__(self, tasks, horizon=24, d=384, heads=6, enc=4, dec=5, state_dim=8, action_dim=7, pretrained=False):
        super().__init__()
        self.config = dict(tasks=list(tasks), horizon=horizon, d=d, heads=heads, enc=enc, dec=dec, state_dim=state_dim,
                           action_dim=action_dim)
        self.tasks, self.horizon = list(tasks), horizon
        self.trunks = nn.ModuleList([trunk(pretrained) for _ in range(2)])
        self.proj = nn.ModuleList([nn.Conv2d(256, d, 1) for _ in range(2)])
        self.camera = nn.Parameter(torch.zeros(2, d))
        self.state = nn.Sequential(nn.Linear(state_dim, d), nn.GELU(), nn.Linear(d, d))
        self.task = nn.Embedding(len(self.tasks), d)
        make = dict(d_model=d, nhead=heads, dim_feedforward=4 * d, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**make), enc, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**make), dec, norm=nn.LayerNorm(d))
        self.query = nn.Parameter(torch.randn(horizon, d) * 0.02)
        self.task_query = nn.Embedding(len(self.tasks), d)  # the sentence also goes straight to every action's query
        nn.init.zeros_(self.task_query.weight)
        self.head = nn.Linear(d, action_dim)
        self.register_buffer("pos", position_code(16, 16, d), persistent=False)
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))

    def forward(self, image, wrist, state, task):
        """image, wrist: (B, 3, 256, 256) with values 0 to 255. state: (B, 8). task: (B,) index into self.tasks.
        Returns (B, horizon, 7): the next actions, in the simulator's own units (the gripper as -1 open, +1 closed)."""
        tokens = []
        for i, x in enumerate((image, wrist)):
            cells = self.proj[i](self.trunks[i]((x.float() / 255.0 - self.pixel_mean) / self.pixel_std))
            tokens.append(cells.flatten(2).transpose(1, 2) + self.pos + self.camera[i])
        tokens.append(self.state((state.float() - self.state_mean) / self.state_std)[:, None])
        tokens.append(self.task(task)[:, None])
        memory = self.encoder(torch.cat(tokens, 1))
        return self.head(self.decoder(self.query + self.task_query(task)[:, None], memory))


def load(path, device="cpu"):
    """The policy as train/train_small.py saved it, ready to answer."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = SmallPolicy(**saved["config"])
    fill(model, saved["model"])
    return model.to(device).eval()


def fill(model, weights):
    """Load saved weights. Policies saved before the sentence went to the queries lack that one table: it stays zero."""
    missing = model.load_state_dict(weights, strict=False)
    assert set(missing.missing_keys) <= {"task_query.weight"} and not missing.unexpected_keys, missing
