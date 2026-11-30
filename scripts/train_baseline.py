import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_trustworthy_ai.config import load_config
from ecg_trustworthy_ai.training.experiment import run_baseline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the reproducible Conv1D baseline on PTB-XL folds 1-8."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "baseline.yaml",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="persistent raw-waveform cache directory (default: data/interim/ptbxl_baseline_cache)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="override the configured epoch count (useful for a deliberately short run)",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = PROJECT_ROOT / "runs" / f"ptbxl_conv1d_{timestamp}_seed{config['seed']}"
    elif not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    run_dir = run_baseline(
        config=config,
        config_path=config_path,
        project_root=PROJECT_ROOT,
        output_dir=output_dir.resolve(),
        epochs_override=args.epochs,
        cache_directory=args.cache_dir,
    )
    print(f"Training completed. Run artifacts: {run_dir}")


if __name__ == "__main__":
    main()
