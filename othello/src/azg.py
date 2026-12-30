"""The public 64 MB alpha-zero-general Othello 8x8 network (16.0M float32 weights)."""
import os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from arena import planes, ROOT

CKPT = os.path.join(ROOT, "opponents/azg/pretrained_models_othello_pytorch_8x8_100checkpoints_best.pth.tar")

class AZG(nn.Module):
    def __init__(self, ch=512, n=8):
        super().__init__()
        self.conv1 = nn.Conv2d(1, ch, 3, padding=1); self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv3 = nn.Conv2d(ch, ch, 3); self.conv4 = nn.Conv2d(ch, ch, 3)
        self.bn1, self.bn2, self.bn3, self.bn4 = (nn.BatchNorm2d(ch) for _ in range(4))
        self.fc1 = nn.Linear(ch * (n - 4) ** 2, 1024); self.fc_bn1 = nn.BatchNorm1d(1024)
        self.fc2 = nn.Linear(1024, 512); self.fc_bn2 = nn.BatchNorm1d(512)
        self.fc3 = nn.Linear(512, n * n + 1); self.fc4 = nn.Linear(512, 1)
    def forward(self, s):
        s = s.view(-1, 1, 8, 8)
        for c, b in ((self.conv1, self.bn1), (self.conv2, self.bn2), (self.conv3, self.bn3), (self.conv4, self.bn4)):
            s = F.relu(b(c(s)))
        s = s.flatten(1)
        s = F.relu(self.fc_bn1(self.fc1(s))); s = F.relu(self.fc_bn2(self.fc2(s)))
        return F.softmax(self.fc3(s), 1), torch.tanh(self.fc4(s)).squeeze(1)

class AZGNet:
    def __init__(self, device="cuda", batch=2048, half=True):
        self.m = AZG(); sd = torch.load(CKPT, map_location="cpu", weights_only=True)["state_dict"]
        self.m.load_state_dict(sd); self.m.eval().to(device)
        self.half = half and device == "cuda"; self.dev, self.batch, self.evals = device, batch, 0
        if self.half: self.m = self.m.half()
        self.m = self.m.to(memory_format=torch.channels_last)
    @torch.inference_mode()
    def predict(self, P, O):
        self.evals += len(P); pi, v = [], []
        for i in range(0, len(P), self.batch):
            x = torch.from_numpy(planes(P[i:i+self.batch].copy(), O[i:i+self.batch].copy())).to(self.dev)
            a, b = self.m(x.half() if self.half else x); pi.append(a.float()); v.append(b.float())
        return torch.cat(pi).cpu().numpy(), torch.cat(v).cpu().numpy()
    def value(self, P, O): return self.predict(P, O)[1]
