#!/bin/bash

VLLM_BIN="${VLLM_BIN:-vllm}"
: "${VLLM_MODEL_PATH:?Set VLLM_MODEL_PATH to the model directory}"
VLLM_LOG_PATH="${VLLM_LOG_PATH:-./vllm.log}"

nohup setsid "$VLLM_BIN" serve "$VLLM_MODEL_PATH" \
    --host 0.0.0.0 \
    --port 8019 \
    --trust-remote-code \
    --dtype bfloat16 \
    --max-model-len 131072 \
    --served-model-name qwen3.6-27b \
    --reasoning-parser qwen3 \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.9 \
    --kv-cache-dtype fp8 \
    --enable-prefix-caching \
    --language-model-only \
    --max-num-batched-tokens 16384 \
    --enable-chunked-prefill \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    > "$VLLM_LOG_PATH" 2>&1 &

echo "vLLM started, PID: $!"
echo "Log: $VLLM_LOG_PATH"
