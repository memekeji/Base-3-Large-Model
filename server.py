"""
视频生成大模型服务入口
"""
import argparse, torch, logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("video_model")

def parse_args():
    p = argparse.ArgumentParser(description="视频生成大模型")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", type=str, default="auto", choices=["auto","cuda","cpu"])
    p.add_argument("--benchmark", action="store_true")
    return p.parse_args()

def get_device(arg):
    if arg == "cpu": return torch.device("cpu")
    if arg == "cuda" and torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def print_info(device):
    print("\n[视频生成大模型]")
    print("  Device: " + str(device))
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        gb = p.total_memory/(1024**3)
        print("  GPU: " + p.name + " | " + str(round(gb,1)) + " GB VRAM")

def run_benchmark(device):
    from trivita.model.diffusion import TernaryVideoDiffusion
    from trivita.utils.memory import MemoryManager
    import time
    print("\n[Benchmark]")
    model = TernaryVideoDiffusion().to(device).eval()
    mem = MemoryManager()
    est = mem.estimate_model_memory(model)
    pc = est["param_count"]
    tg = est["ternary_param_gb"]
    fg = est["float32_equivalent_gb"]
    tt = est["total_estimate_gb"]
    print("  Params: " + str(pc))
    print("  Ternary VRAM: " + str(round(tg,2)) + " GB")
    print("  Float32 equivalent: " + str(round(fg,2)) + " GB")
    print("  Total est: " + str(round(tt,2)) + " GB")
    if device.type == "cuda":
        d = torch.randn(1,16,4,40,64,device=device)
        t = torch.tensor([500],device=device)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            _=model.unet(d,t)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        peak = torch.cuda.max_memory_allocated()/(1024**3)
        print("  UNet step: " + str(round(elapsed*1000,1)) + "ms")
        print("  Peak VRAM: " + str(round(peak,2)) + " GB")
        if peak<=10.0:
            print("  [OK] <12GB limit")

def start_api(host, port):
    print("\n[API] http://" + host + ":" + str(port))
    print("  Docs: http://" + host + ":" + str(port) + "/docs")
    import uvicorn
    from trivita.api.server import create_app
    uvicorn.run(create_app(), host=host, port=port, log_level="info")

def main():
    args=parse_args()
    device=get_device(args.device)
    print_info(device)
    if args.benchmark:
        run_benchmark(device)
        return
    start_api(args.host, args.port)

if __name__=="__main__":
    main()
