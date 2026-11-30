#!/usr/bin/env bash
# End-to-end smoke test: fetch a 19 MB q4_0 model and generate a few tokens.
# Manual test; not part of CTest because it downloads a model.

set -euo pipefail

LLAMA_CLI=${LLAMA_CLI:-./build/bin/llama-cli}
THREADS=${THREADS:-16}
MODEL=${LLAMA_TINY_MODEL:-${TMPDIR:-/tmp}/llama-tiny-model/stories15M-q4_0.gguf}
URL=https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q4_0.gguf

if [[ ! -x "$LLAMA_CLI" ]]; then
    echo "error: llama-cli not found at $LLAMA_CLI" >&2
    exit 1
fi

if [[ ! -f "$MODEL" ]]; then
    mkdir -p "$(dirname "$MODEL")"
    echo "downloading $URL"
    curl -L --fail --silent --show-error -o "$MODEL" "$URL"
fi

out=$("$LLAMA_CLI" -m "$MODEL" -p "Once upon a time" -n 32 -t "$THREADS" --temp 0 -st 2>&1)
printf '%s\n' "$out"

if ! grep -q "Generation:" <<<"$out"; then
    echo "error: generation timing line not found" >&2
    exit 1
fi

echo "tiny model smoke test passed"
