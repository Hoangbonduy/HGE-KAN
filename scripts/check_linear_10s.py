"""Run the actual stage-4 shell script for ten seconds and audit its log."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
log_path = ROOT/'logs'/'hge_linear_10s.log'
log_path.parent.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
start = time.monotonic()
with log_path.open('w') as log:
    result = subprocess.run(
        ['timeout', '--signal=TERM', '10s', 'bash', 'scripts/Etth1/etth1_96_linear.sh'],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=25)
elapsed = time.monotonic() - start
text = log_path.read_text()
assert result.returncode == 124, f'Expected deliberate timeout 124, got {result.returncode}; see {log_path}'
assert 'Use CPU' in text and 'Lazy Loading: HGE_KAN_2' in text
assert 'train 8033' in text and 'Source losses:' in text
assert 'Traceback' not in text and 'RuntimeError' not in text
losses = re.findall(r'loss: ([0-9.eE+\-]+)', text)
assert losses and all(math.isfinite(float(value)) for value in losses)
report = dict(script='scripts/Etth1/etth1_96_linear.sh', source_stage=4,
              device='cpu', elapsed_seconds=elapsed, raw_exit_code=result.returncode,
              termination='Expected timeout after 10 seconds',
              training_progress_observed=True, logged_losses=[float(v) for v in losses],
              model_error_found=False, log=str(log_path))
(ROOT/'logs'/'hge_linear_10s_result.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
