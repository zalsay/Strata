#!/bin/bash
source /opt/intel/oneapi/setvars.sh >/dev/null || exit 1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
service_root=$PWD
entry=(-c 'from serve.server import main; raise SystemExit(main())')
cd "$service_root/terminal" || exit 1
exec /usr/bin/numactl --preferred=1 /usr/bin/python3 "$service_root/without-thp.py" \
    /opt/strata/venv/bin/python "${entry[@]}" --engine strata --config "$service_root/a770.json" \
    --host 127.0.0.1 --port 18080 --offline --strict-model
