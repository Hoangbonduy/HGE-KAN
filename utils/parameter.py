"""CA-MLP complexity and GPU benchmark (L=512, T=96)."""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.CA_MLP import Model

CONFIGS = {
    "ETTh1": ("ETTh1", "ETT-small", "ETTh1.csv", 7, 3, 3, .5, "h"),
    "ETTh2": ("ETTh2", "ETT-small", "ETTh2.csv", 7, 3, 3, .5, "h"),
    "ETTm1": ("ETTm1", "ETT-small", "ETTm1.csv", 7, 2, 7, 8, "t"),
    "ETTm2": ("ETTm2", "ETT-small", "ETTm2.csv", 7, 2, 7, .5, "t"),
    "weather": ("weather", "weather", "weather.csv", 21, 3, 3, .5, "t"),
    "Exchange": ("custom", "exchange_rate", "exchange_rate.csv", 8, 3, 7, .5, "h"),
}

def make_config(name, data_root, batch_size, workers):
    data, folder, filename, channels, depth, kernel, wavelets, freq = CONFIGS[name]
    return SimpleNamespace(data=data, root_path=os.path.join(data_root, folder),
        data_path=filename, model="CA_MLP", task_name="long_term_forecast",
        model_id=name, features="M", target="OT", seasonal_patterns="Monthly",
        embed="timeF", freq=freq, seq_len=512, label_len=0, pred_len=96,
        enc_in=channels, dec_in=channels, c_out=channels, d_model=16, d_ff=32,
        factor=1, dropout=.1, e_layers=depth, kernel_size=kernel,
        num_wavelets=wavelets, batch_size=batch_size, num_workers=workers)

class ProfileWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, marks):
        return self.model(x, marks, None, None)

def inputs(config, batch, device):
    return (torch.randn(batch, config.seq_len, config.enc_in, device=device),
            torch.rand(batch, config.seq_len, 5 if config.freq == "t" else 4, device=device))

def profile_complexity(config):
    try:
        from thop import profile
    except ImportError:
        raise SystemExit("Missing THOP: pip install thop")
    model = Model(config).eval()
    params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        macs, _ = profile(ProfileWrapper(model), inputs=inputs(config, 1, "cpu"), verbose=False)
    return params, macs

def inference_ms(config, device, warmup, repeats):
    model = Model(config).to(device).eval()
    x, marks = inputs(config, config.batch_size, device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x, marks, None, None)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            model(x, marks, None, None)
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000 / repeats

def train_epoch(config, device, learning_rate):
    from data_provider.data_factory import data_provider
    _, loader = data_provider(config, "train")
    if not len(loader):
        raise ValueError("Training loader has no batches")
    model = Model(config).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for x, y, x_mark, _ in loader:
        x = x.float().to(device)
        y = y.float().to(device)[:, -config.pred_len:, :]
        x_mark = x_mark.float().to(device)
        optimizer.zero_grad()
        loss = criterion(model(x, x_mark, None, None), y)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - start,
            torch.cuda.max_memory_allocated(device) / (1024 ** 2),
            len(loader.dataset), len(loader))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all"] + list(CONFIGS), default="all")
    parser.add_argument("--device", default="cpu", help="cpu for complexity; cuda or cuda:N for GPU measurements")
    parser.add_argument("--data-root", default=os.path.join(ROOT, "dataset"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--train-epoch", action="store_true", help="measure one training epoch on real data")
    args = parser.parse_args()
    if args.batch_size < 1 or args.warmup < 1 or args.repeats < 1 or args.num_workers < 0:
        parser.error("batch size, warmup and repeats must be positive; workers must be nonnegative")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("device must be cpu or cuda[:index]")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this PyTorch environment")
    if args.train_epoch and device.type != "cuda":
        parser.error("--train-epoch requires CUDA")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device), "| PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
    print("L=512 T=96; MACs are THOP estimates for batch 1; some functional operations excluded.")
    print("Inference: synthetic input, batch", args.batch_size, "| warmup", args.warmup, "| repeats", args.repeats)
    names = list(CONFIGS) if args.dataset == "all" else [args.dataset]
    for name in names:
        config = make_config(name, args.data_root, args.batch_size, args.num_workers)
        params, macs = profile_complexity(config)
        print(f"\\n{name}: params={params:,}, MACs={macs:,.0f} ({macs / 1e6:.3f} M)")
        if device.type == "cuda":
            latency = inference_ms(config, device, args.warmup, args.repeats)
            print(f"  inference={latency:.3f} ms/batch")
            if args.train_epoch:
                path = os.path.join(config.root_path, config.data_path)
                if not os.path.isfile(path):
                    print(f"  training measurement skipped: dataset not found: {path}")
                    continue
                seconds, memory, samples, batches = train_epoch(config, device, args.learning_rate)
                print(f"  train epoch={seconds:.3f} s, peak allocated GPU={memory:.1f} MiB; "
                      f"{samples} windows, {batches} batches (includes data loading)")

if __name__ == "__main__":
    main()
