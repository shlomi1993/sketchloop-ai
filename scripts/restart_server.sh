#!/usr/bin/env bash
# Restart the SketchLoop page server: stop the one started with the same settings file, then start it again here.
# Usage: scripts/restart_server.sh [settings file], configs/debug.toml by default. On Windows, stop the server with Ctrl+C instead.
set -euo pipefail

repository="$(cd "$(dirname "$0")/.." && pwd)"
config="${1:-configs/debug.toml}"
pattern="bin/sketchloop start --config $config$"  # The server itself, not a command that mentions it

# Ask a running server to stop as Ctrl+C would, so it deletes its temporary runs folder, and wait up to 60 s for it,
# since a server still loading its model stops only once loading ends.
if pkill -TERM -f "$pattern"; then
    echo "Stopping the server started with $config."
    for _ in $(seq 1 60); do
        pgrep -f "$pattern" > /dev/null || break
        sleep 1
    done

    if pgrep -f "$pattern" > /dev/null; then
        echo "The server did not stop within 60 s. Stop it by hand, then rerun this script." >&2
        exit 1
    fi
fi

# Start the server in the foreground from the repository, so its output shows here and Ctrl+C stops it.
cd "$repository"
exec "$repository/sketchloop-ai-venv/bin/sketchloop" start --config "$config"
