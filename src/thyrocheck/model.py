"""FibonacciNet: a CNN whose stage widths follow the Fibonacci sequence.

NOTE: This is an implementation written from the *idea* of Fibonacci-scaled
channel widths with residual blocks. If you are following a specific research
paper, compare the stage widths / block layout below with the paper and adjust
FIB_WIDTHS and ResBlock accordingly before reporting results as "the paper's model".
"""
import torch
import torch.nn as nn

FIB_WIDTHS = (8, 13, 21, 34, 55)  # Fibonacci channel widths per stage


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=False)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + (x if self.skip is None else self.skip(x)))


class FibonacciNet(nn.Module):
    def __init__(self, num_classes=2, in_channels=3, widths=FIB_WIDTHS, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, widths[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=False))
        stages, cin = [], widths[0]
        for i, w in enumerate(widths):
            stages.append(ResBlock(cin, w, stride=1 if i == 0 else 2))
            stages.append(ResBlock(w, w))
            cin = w
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(cin, num_classes))

    @property
    def target_layer(self):
        """Last conv block, used by Grad-CAM."""
        return self.stages[-1]

    def forward(self, x):
        return self.head(self.pool(self.stages(self.stem(x))))
