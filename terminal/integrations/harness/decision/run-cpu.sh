#!/bin/sh
set -eu

# Start the optional Chinese Decision 0.8B excerpt scorer on CPU.
exec nice -n 8 llama-server \
    --model "${1:?Pass the path to the Chinese Decision 0.8B GGUF}" --alias dsh-decision-0.8b \
    --host 127.0.0.1 --port 18197 --no-webui --no-slots --no-mmproj \
    --device none -ngl 0 -np 1 -c 2048 -t 4 -tb 4 --cache-ram 0 --verbosity 1
