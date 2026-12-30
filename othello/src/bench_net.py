import time, torch, sys
from bulknet import BulkNet; from loopnet import LoopNet
s = torch.randint(0, 2, (8192, 3, 8, 8)).float().cuda()
for name, net in [(b, BulkNet(b)) for b in ("transport", "walk", "diffuse", "random", "learned", "none")] + [("real 60", LoopNet("real", 60)), ("d4 8", LoopNet("d4", 8))]:
    net = net.cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        net(s, 3); torch.cuda.synchronize(); t = time.time()
        for _ in range(10): net(s, 3)
        torch.cuda.synchronize(); print(f"{name:10s} {81920/(time.time()-t)/1e3:8.0f}K evals/s")
