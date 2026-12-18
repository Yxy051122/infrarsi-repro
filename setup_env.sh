#!/usr/bin/env bash
# On the GPU machine. Versions are the ones the InfraRSI authors recorded: torch 2.6.0 / transformers 5.13 / fla 0.5.1.
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ is needed"'
python3 -m venv venv-gpu
./venv-gpu/bin/pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
./venv-gpu/bin/pip install -q 'transformers[torch]==5.13.1' accelerate==1.16.0 datasets 'flash-linear-attention==0.5.1' \
  'liger-kernel==0.8.6' pyyaml
[ -d upstream ] || git clone https://github.com/TokenRhythm/InfraRSI.git upstream
git -C upstream checkout -q 512f8ea784054f4ca3331d03cc6589267a4cbdf5
./venv-gpu/bin/pip install -q -e ./upstream
./venv-gpu/bin/python - <<'PY'
import torch, transformers, triton, fla
print('torch', torch.__version__, 'transformers', transformers.__version__, 'triton', triton.__version__, 'fla', fla.__version__)
assert torch.cuda.is_available(), 'no GPU visible'
print(torch.cuda.device_count(), 'x', torch.cuda.get_device_name(0))
PY
(cd job && ../venv-gpu/bin/python train_patches_convfix.py)
