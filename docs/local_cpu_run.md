# OpenMythos Local CPU Run

OpenMythos runs locally on CPU. CUDA is optional and only works on machines with an NVIDIA GPU and CUDA-enabled PyTorch.

## Install

```bash
cd ~/OpenMythos-0ai
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

In each new shell, run `cd ~/OpenMythos-0ai && source .venv/bin/activate` again.

For development and testing, you can also run `python -m pip install -r requirements.txt`, which installs the same runtime dependencies plus `pytest` and `fastmcp`. See [Installation](../README.md#installation) for details. Flash Attention is optional; leave it uninstalled for CPU use.

## Run

```bash
openmythos doctor
openmythos smoke --device cpu --seed 0
```
