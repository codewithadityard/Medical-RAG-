#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

FRONTEND_PORT="${FRONTEND_PORT:-8501}"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
if [[ -n "${WSLENV:-}" ]]; then
    export WSLENV="${WSLENV}:PYTHONUTF8:PYTHONIOENCODING"
else
    export WSLENV="PYTHONUTF8:PYTHONIOENCODING"
fi

find_python() {
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        if [[ -x "$VIRTUAL_ENV/bin/python" ]]; then
            echo "$VIRTUAL_ENV/bin/python"
            return 0
        elif [[ -x "$VIRTUAL_ENV/Scripts/python.exe" ]]; then
            echo "$VIRTUAL_ENV/Scripts/python.exe"
            return 0
        fi
    fi

    local venv_dirs=("medical_rag" ".venv" "venv" "env" "ENV")
    for dir in "${venv_dirs[@]}"; do
        if [[ -x "$SCRIPT_DIR/$dir/bin/python" ]]; then
            echo "$SCRIPT_DIR/$dir/bin/python"
            return 0
        elif [[ -x "$SCRIPT_DIR/$dir/Scripts/python.exe" ]]; then
            echo "$SCRIPT_DIR/$dir/Scripts/python.exe"
            return 0
        fi
    done

    for cmd in python3 python; do
        if command -v "$cmd" >/dev/null 2>&1 && "$cmd" --version >/dev/null 2>&1; then
            command -v "$cmd"
            return 0
        fi
    done

    return 1
}

if ! PYTHON_BIN="$(find_python)"; then
    echo "Error: Could not locate a working Python interpreter." >&2
    exit 1
fi

STATUS_DIR="$(mktemp -d)"
BACKEND_PID=""
FRONTEND_PID=""
CLEANING_UP=0

run_watched() {
    local name="$1"
    shift
    local child_pid=""

    trap - EXIT
    trap 'if [[ -n "$child_pid" ]]; then kill "$child_pid" 2>/dev/null || true; wait "$child_pid" 2>/dev/null || true; fi; exit 0' INT TERM

    "$@" &
    child_pid=$!

    local rc=0
    wait "$child_pid" || rc=$?
    echo "$rc" > "$STATUS_DIR/$name.exit"
    exit "$rc"
}

cleanup() {
    if [[ "$CLEANING_UP" -eq 1 ]]; then
        return
    fi
    CLEANING_UP=1

    echo ""
    echo "Stopping Medical-RAG backend and frontend..."

    if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
        kill "$FRONTEND_PID" 2>/dev/null || true
    fi
    if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
        kill "$BACKEND_PID" 2>/dev/null || true
    fi

    wait 2>/dev/null || true
    rm -rf "$STATUS_DIR"
    echo "All services stopped."
}

trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap 'cleanup' EXIT

echo "Using Python: $PYTHON_BIN"
echo "Starting FastAPI backend on http://localhost:8000 ..."
run_watched backend "$PYTHON_BIN" -u backend.py &
BACKEND_PID=$!

echo "Starting Streamlit frontend on http://localhost:$FRONTEND_PORT ..."
run_watched frontend "$PYTHON_BIN" -m streamlit run app.py --server.port "$FRONTEND_PORT" &
FRONTEND_PID=$!

echo "Both services started (Backend watcher PID: $BACKEND_PID, Frontend watcher PID: $FRONTEND_PID)."
echo "Press Ctrl+C to stop both services."

EXIT_CODE=0
while true; do
    if [[ -f "$STATUS_DIR/backend.exit" ]]; then
        EXIT_CODE="$(cat "$STATUS_DIR/backend.exit")"
        echo "Backend process exited (code: $EXIT_CODE)." >&2
        break
    fi
    if [[ -f "$STATUS_DIR/frontend.exit" ]]; then
        EXIT_CODE="$(cat "$STATUS_DIR/frontend.exit")"
        echo "Frontend process exited (code: $EXIT_CODE)." >&2
        break
    fi
    sleep 1 &
    wait $! || true
done

exit "$EXIT_CODE"
