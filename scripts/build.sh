#!/bin/sh
set -eu
unset CONDA_PREFIX
if [ "$(uname -s)" = Darwin ]; then
    maturin develop --release --locked --skip-install -- -C link-arg=-Wl,-fixup_chains
else
    maturin develop --release --locked --skip-install
fi
python -c 'import guandan._engine'
