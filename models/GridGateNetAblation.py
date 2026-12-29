"""Single-intervention ablations of the original 32-channel GridGateNet."""

import torch
from torch import nn

from models.GridGateNet import ASPPModule, GridBlock, GridGateNet


def replace_module(model, name, replacement):
    parent, _, key = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, key, replacement)


class SingleStreamGridBlock(nn.Module):
    """Replace the GridBlock convolutions while retaining its two attention paths."""

    def __init__(self, block):
        super().__init__()
        first = block.branch_node[0]
        inputs, outputs = first.in_channels, block.fusion[0].out_channels
        target = sum(p.numel() for layer in
                     (block.branch_h, block.branch_v, block.branch_node, block.fusion)
                     for p in layer.parameters())
        hidden = max(1, round((target - 3 * outputs) / (9 * inputs + outputs + 3)))
        kwargs = dict(device=first.weight.device, dtype=first.weight.dtype)
        self.stream = nn.Sequential(
            nn.Conv2d(inputs, hidden, 3, padding=1, **kwargs),
            nn.BatchNorm2d(hidden, **kwargs),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, outputs, 1, **kwargs),
            nn.BatchNorm2d(outputs, **kwargs),
            nn.ReLU(inplace=True),
        )
        self.ca = block.ca
        self.sa = block.sa

    def forward(self, x):
        out = self.stream(x)
        return out * self.ca(out) * self.sa(out)


class UnweightedGridBlock(nn.Module):
    """Use the original direction branches and fusion without attention."""

    def __init__(self, block):
        super().__init__()
        self.branch_h = block.branch_h
        self.branch_v = block.branch_v
        self.branch_node = block.branch_node
        self.fusion = block.fusion

    def forward(self, x):
        return self.fusion(torch.cat([self.branch_h(x), self.branch_v(x), self.branch_node(x)], dim=1))


class GridGateNet_SingleStream(GridGateNet):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__(in_channels, out_channels)
        blocks = [(name, layer) for name, layer in self.named_modules() if isinstance(layer, GridBlock)]
        devices = sorted({p.device.index for p in self.parameters() if p.is_cuda})
        with torch.random.fork_rng(devices=devices):
            for name, block in blocks:
                replace_module(self, name, SingleStreamGridBlock(block))


class GridGateNet_WithoutASPP(GridGateNet):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__(in_channels, out_channels)
        (name,) = (name for name, layer in self.named_modules() if isinstance(layer, ASPPModule))
        replace_module(self, name, nn.Identity())


class GridGateNet_WithoutGridAttention(GridGateNet):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__(in_channels, out_channels)
        blocks = [(name, layer) for name, layer in self.named_modules() if isinstance(layer, GridBlock)]
        for name, block in blocks:
            replace_module(self, name, UnweightedGridBlock(block))


ABLATIONS = {cls.__name__: cls for cls in (
    GridGateNet_SingleStream, GridGateNet_WithoutASPP, GridGateNet_WithoutGridAttention,
)}
