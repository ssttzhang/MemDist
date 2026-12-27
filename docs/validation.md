# Testing a checkout

Use Python 3.12 from the source root. The standard development dependencies
include the real tokenizer used in the AutomationBench token-count test.

```bash
python3.12 -m venv .venv-dev
source .venv-dev/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pip check
python -m pytest -ra
```

For the MoE optimizer and distributed state tests, add CPU Torch in this
development environment. The distributed tests need local loopback sockets.
On Linux, the following keeps them on the loopback interface.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
CUDA_VISIBLE_DEVICES="" GLOO_SOCKET_IFNAME=lo python -m pytest -ra
```

The optional WebShop parity test compares the included simulator with an
external reference. Set `MEMDIST_WEBSHOP_ASSET_ROOT` and
`MEMDIST_WEBSHOP_LEGACY_ROOT` in an environment with the reference checkout,
Java 11 and a prepared WebShop index. This external checkout is only used
by that test.

## Build and inspect the package

```bash
python -m build
```

Install the resulting wheel in a fresh environment and run the following
from outside the checkout.

```bash
for benchmark in alfworld webshop scienceworld automationbench; do
  for size in 9b moe 27b; do
    memdist plan --benchmark "$benchmark" --size "$size" >/dev/null || exit 1
  done
done
```

The CPU tests exercise selection, memory access, task identity, configuration
and training command construction. The command tests inspect the initial
and resumed SFT blocks without launching a policy server. The GPU and
simulator checks in the [installation guide](environment.md) cover the
remaining steps.
