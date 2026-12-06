#!/usr/bin/env bash
# Smoke-test every REST endpoint exposed by the spring-proxy Spring Boot app.
#
# Usage:
#   ./test-endpoints.sh                       # defaults: http://localhost:8080, tinyllama
#   BASE_URL=http://host:8080 ./test-endpoints.sh
#   MODEL=mistral-7b.Q4_K_M.gguf ./test-endpoints.sh
#   PROMPT='Explain JVM threads.' ./test-endpoints.sh
#
# Exit code: 0 if every test passed, 1 otherwise.

set -u

BASE_URL="${BASE_URL:-http://localhost:8080}"
# If MODEL is unset/empty, the script auto-discovers the first loaded model
# from GET /v1/models so the smoke test works against any juno upstream.
MODEL="${MODEL:-}"
PROMPT="${PROMPT:-What is Java?}"
SSE_TIMEOUT="${SSE_TIMEOUT:-15}"   # seconds to read an SSE stream before giving up
CONNECT_TIMEOUT="${CONNECT_TIMEOUT:-5}"

if [[ -t 1 ]]; then
    GREEN=$'\033[32m'; RED=$'\033[31m'; YELLOW=$'\033[33m'; BOLD=$'\033[1m'; DIM=$'\033[2m'; OFF=$'\033[0m'
else
    GREEN=""; RED=""; YELLOW=""; BOLD=""; DIM=""; OFF=""
fi

PASS=0
FAIL=0
FAILED_NAMES=()

require() {
    command -v "$1" >/dev/null 2>&1 || { echo "missing required tool: $1" >&2; exit 2; }
}
require curl

# Match the response status against an expected pattern (egrep regex), record
# pass/fail, and print a one-line summary plus a body snippet.
#
# Args: <name> <expected_status_regex> <status> <body_path> [body_match_regex]
record() {
    local name="$1" expected="$2" status="$3" body_file="$4" body_match="${5:-}"

    local snippet=""
    if [[ -s "$body_file" ]]; then
        snippet="$(head -c 200 "$body_file" | tr '\n' ' ' | sed -E 's/[[:space:]]+/ /g')"
        local total
        total=$(wc -c < "$body_file" | tr -d ' ')
        if (( total > 200 )); then snippet="${snippet}..."; fi
    fi

    local ok=1
    [[ "$status" =~ $expected ]] || ok=0
    if [[ -n "$body_match" ]] && [[ $ok -eq 1 ]]; then
        grep -E -q "$body_match" "$body_file" || ok=0
    fi

    if (( ok )); then
        PASS=$((PASS + 1))
        printf "%b[PASS]%b %-44s status=%s\n" "$GREEN" "$OFF" "$name" "$status"
    else
        FAIL=$((FAIL + 1))
        FAILED_NAMES+=("$name")
        printf "%b[FAIL]%b %-44s status=%s (expected %s)\n" "$RED" "$OFF" "$name" "$status" "$expected"
    fi
    if [[ -n "$snippet" ]]; then
        printf "       %b%s%b\n" "$DIM" "$snippet" "$OFF"
    fi
}

run_blocking() {
    local name="$1" method="$2" path="$3" expected="$4" body_match="${5:-}"; shift 5 || true
    local body_file
    body_file=$(mktemp)
    local status
    status=$(curl -sS -o "$body_file" -w "%{http_code}" \
        --connect-timeout "$CONNECT_TIMEOUT" --max-time 30 \
        -X "$method" "${BASE_URL}${path}" "$@" || echo "000")
    record "$name" "$expected" "$status" "$body_file" "$body_match"
    rm -f "$body_file"
}

run_sse() {
    local name="$1" method="$2" path="$3" body_match="$4"; shift 4
    local body_file
    body_file=$(mktemp)
    local status="000"
    # --no-buffer keeps SSE chunks flowing; --max-time bounds the read.
    if curl -sS -o "$body_file" -w "%{http_code}" --no-buffer \
        --connect-timeout "$CONNECT_TIMEOUT" --max-time "$SSE_TIMEOUT" \
        -X "$method" "${BASE_URL}${path}" "$@" >"$body_file.code" 2>/dev/null; then
        status=$(cat "$body_file.code")
    else
        # exit 28 = timeout reached, expected for SSE without an explicit terminal close
        status=$(cat "$body_file.code" 2>/dev/null || echo "000")
    fi
    record "$name" '^(200|2[0-9][0-9])$' "$status" "$body_file" "$body_match"
    rm -f "$body_file" "$body_file.code"
}

echo "${BOLD}spring-proxy endpoint smoke test${OFF}"
echo "  base url : ${BASE_URL}"
echo "  prompt   : ${PROMPT}"
echo

# ---- 1. local liveness ------------------------------------------------------
run_blocking "GET  /ping" GET "/ping" \
    '^200$' '^OK$'

# ---- 2. forwarded model list ------------------------------------------------
run_blocking "GET  /v1/models" GET "/v1/models" \
    '^200$' '"data"|"object"'

# Auto-discover MODEL from /v1/models if the caller did not pin one.
if [[ -z "$MODEL" ]]; then
    DISCOVERED=$(curl -fsS --connect-timeout "$CONNECT_TIMEOUT" --max-time 10 \
        "${BASE_URL}/v1/models" 2>/dev/null \
        | grep -oE '"id"[[:space:]]*:[[:space:]]*"[^"]+"' \
        | head -1 \
        | sed -E 's/.*"id"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/')
    if [[ -n "$DISCOVERED" ]]; then
        MODEL="$DISCOVERED"
        echo "  model    : ${MODEL} ${DIM}(auto-discovered)${OFF}"
    else
        MODEL="tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
        echo "  model    : ${MODEL} ${YELLOW}(fallback -- /v1/models unreachable)${OFF}"
    fi
else
    echo "  model    : ${MODEL}"
fi
echo

# ---- 3. forwarded single-model lookup ---------------------------------------
run_blocking "GET  /v1/models/{model}" GET "/v1/models/${MODEL}" \
    '^(200|404)$' ''

# ---- 4. blocking OpenAI chat completion -------------------------------------
read -r -d '' CHAT_BODY <<JSON || true
{
  "model": "${MODEL}",
  "messages": [{"role": "user", "content": "${PROMPT}"}],
  "max_completion_tokens": 32,
  "temperature": 0.0
}
JSON
run_blocking "POST /v1/chat/completions" POST "/v1/chat/completions" \
    '^200$' '"choices"' \
    -H "Content-Type: application/json" \
    -d "$CHAT_BODY"

# ---- 5. streaming OpenAI chat completion ------------------------------------
read -r -d '' CHAT_STREAM_BODY <<JSON || true
{
  "model": "${MODEL}",
  "messages": [{"role": "user", "content": "${PROMPT}"}],
  "max_completion_tokens": 32,
  "temperature": 0.0,
  "stream": true
}
JSON
run_sse "POST /v1/chat/completions (SSE)" POST "/v1/chat/completions" \
    'data: ' \
    -H "Content-Type: application/json" \
    -H "Accept: text/event-stream" \
    -d "$CHAT_STREAM_BODY"

# ---- 6. native blocking inference -------------------------------------------
# Native shape (cab.ml.juno.coordinator.InferenceApiServer.ApiInferenceRequest):
#   { requestId?, modelId, messages: [{role, content}], sampling?: {...} }
read -r -d '' INFER_BODY <<JSON || true
{
  "modelId": "${MODEL}",
  "messages": [{"role": "user", "content": "${PROMPT}"}],
  "sampling": {"maxTokens": 32, "temperature": 0.0}
}
JSON
run_blocking "POST /v1/inference" POST "/v1/inference" \
    '^200$' '' \
    -H "Content-Type: application/json" \
    -d "$INFER_BODY"

# ---- 7. native SSE inference ------------------------------------------------
run_sse "POST /v1/inference/stream" POST "/v1/inference/stream" \
    'data: ' \
    -H "Content-Type: application/json" \
    -H "Accept: text/event-stream" \
    -d "$INFER_BODY"

# ---- 8. typed convenience endpoint backed by JunoHttpClient -----------------
read -r -d '' QUICK_BODY <<JSON || true
{
  "model": "${MODEL}",
  "prompt": "${PROMPT}",
  "maxTokens": 32,
  "temperature": 0.0
}
JSON
run_blocking "POST /v1/chat (JunoHttpClient)" POST "/v1/chat" \
    '^200$' '"text"' \
    -H "Content-Type: application/json" \
    -d "$QUICK_BODY"

# ---- summary ----------------------------------------------------------------
echo
TOTAL=$((PASS + FAIL))
if (( FAIL == 0 )); then
    printf "%b%d/%d passed%b\n" "$GREEN" "$PASS" "$TOTAL" "$OFF"
    exit 0
else
    printf "%b%d/%d passed, %d failed%b\n" "$YELLOW" "$PASS" "$TOTAL" "$FAIL" "$OFF"
    for n in "${FAILED_NAMES[@]}"; do
        printf "  %b- %s%b\n" "$RED" "$n" "$OFF"
    done
    exit 1
fi
