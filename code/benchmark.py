"""Deployment benchmark for LSFNet: FLOPs, latency (GPU/CPU), peak memory.
Run: python benchmark.py  (writes results/v3/benchmark_log.json)"""
import sys, time, json, torch
sys.path.insert(0, '.')
from model import LSFNet, count_params

out = {}
m = LSFNet()
x = torch.randn(1, 1, 256, 256)
from thop import profile
flops, params = profile(m, inputs=(x,), verbose=False)
out['flops_G_256'] = round(flops / 1e9, 2)
out['params_M'] = round(params / 1e6, 3)

if torch.cuda.is_available():
    dev = torch.device('cuda')
    m = m.to(dev).eval(); x = x.to(dev)
    with torch.no_grad():
        for _ in range(20): m(x)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(200): m(x)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 200
    out['gpu'] = torch.cuda.get_device_name(0)
    out['gpu_latency_ms'] = round(dt * 1000, 2)
    out['gpu_fps'] = round(1 / dt, 1)
    out['peak_vram_MB'] = round(torch.cuda.max_memory_allocated() / 1e6)

m = LSFNet().eval(); xc = torch.randn(1, 1, 256, 256)
with torch.no_grad():
    for _ in range(5): m(xc)
t0 = time.time()
with torch.no_grad():
    for _ in range(20): m(xc)
dt = (time.time() - t0) / 20
out['cpu_latency_ms'] = round(dt * 1000, 1)
out['cpu_fps'] = round(1 / dt, 2)
out['protocol'] = 'batch=1, 256x256, FP32, warmup 20/5, iters 200/20, thop FLOPs, torch.cuda.max_memory_allocated'
print(json.dumps(out, indent=2))
json.dump(out, open('../results/v3/benchmark_log.json', 'w'), indent=2)
