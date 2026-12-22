# Qwen4 on one Intel Arc A770

This Linux profile uses the 16 GiB Arc A770 for both prefill and decode.
It runs Qwen4-35B-A3B UD-IQ4_XS with oneMKL, a 65,536-token INT8 KV cache,
4,096-token prefill chunks and local Q4_0 DFlash2 (`--spec 8 --draft-conf 0.35`).
The source is Strata 0.2.37 with engine 0.1.89 and the oneAPI 2025 compatibility fixes.

## Build

Use an Intel Level Zero driver, oneAPI DPC++ and the oneMKL development files
including SYCL BLAS. The original build used oneAPI 2025.3. Run from the repository root.

```bash
(
  source /opt/intel/oneapi/setvars.sh || exit 1
  cmake -S engine/sycl -B build-a770 -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=icpx -DCMAKE_C_COMPILER=icx -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_SYCL_NO_ONEMKL=OFF -DSTRATA_SYCL_PARITY=OFF \
    -DSTRATA_Q4S=OFF -DSTRATA_SYCL_IQ_DECODE_FAST=ON || exit 1
  cmake --build build-a770 --target strata
)
```

## Run

The example assumes a prepared model under `/opt/strata`. Check the pack, native
trunk, GGUF shard, expert profile, tokenizer and DFlash2 paths in [a770.json](a770.json).
The launcher uses an existing Python environment at `/opt/strata/venv` with the
[Terminal dependencies](../../terminal/requirements.txt). It prefers NUMA node 1
via `numactl` and disables transparent huge pages for this process tree.
Adjust the NUMA preference and the seven CPU workers for your host.

For a fresh service directory, run these commands from the repository root.
The account running the server needs write access to the log directory.

```bash
service_dir=/opt/strata/a770-service
mkdir -p "$service_dir/sycl" /opt/strata/logs
install -m 755 build-a770/strata "$service_dir/sycl/strata"
cp -r terminal "$service_dir/"
cp examples/a770-single/{a770.json,server.sh,without-thp.py} "$service_dir/"
cd "$service_dir" || exit 1
bash server.sh
```

Check `curl -fsS http://127.0.0.1:18080/health` for `"loaded": true`.
The engine log at `/opt/strata/logs/a770.log` identifies the A770 and the
local DFlash2 drafter. The Responses endpoint is `/v1/responses` with model
`qwen4-35b-a3b-ud-iq4_xs`.
