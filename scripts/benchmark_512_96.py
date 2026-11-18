"""Five datasets excluding weather. Seeds: 2021, 2022, 2023. Dry-run unless --execute."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.benchmark_launcher import main

if __name__ == '__main__':
    main(weather=False)
