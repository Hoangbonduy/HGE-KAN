"""Train and score the spectral residual EBM on ETTm1 96→96 on DirectML."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Etth2.etth2_96_spectral_EBM import verify_energy
from check_etth2_e1_base_ci import SEED
from run_etth2_residual_pair import SCHEDULE, record_run
from train_etth2_ebm_tier2 import ROOT, config, data_provider, write_json
from models.HGE_KAN_Spectral_Residual_EBM import Model
from utils.directml import acquire_directml_device, show_fallback_warnings

OUTPUT = ROOT / "results" / "ettm1_96_spectral_ebm_directml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = acquire_directml_device(args.gpu)
    schedule = SimpleNamespace(**SCHEDULE)
    cfg = config(96, 25, schedule.batch_size)
    cfg.data, cfg.data_path, cfg.freq = "ETTm1", "ETTm1.csv", "15min"
    dataset = Path(cfg.root_path) / cfg.data_path
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    verify_energy(cfg)
    batches = {split: data_provider(cfg, split)[1] for split in ("train", "val", "test")}

    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    model = Model(cfg).to(device)
    torch.manual_seed(SEED)
    print(f"ETTm1 96→96 | seed {SEED} | DirectML {adapter} ({device})", flush=True)
    run = record_run(model, batches, schedule, device, args.output / "spectral_ebm")
    write_json(args.output / "summary.json", {
        "data": cfg.data, "seq_len": cfg.seq_len, "pred_len": cfg.pred_len,
        "model": "HGE_KAN_Spectral_Residual_EBM", "seed": SEED, "low_modes": Model.low_modes,
        "device": str(device), "adapter": adapter, "schedule": SCHEDULE, "loss": "denorm_mse",
        "windows": {split: len(loader.dataset) for split, loader in batches.items()},
        **run,
    })


if __name__ == "__main__":
    main()
