#!/bin/bash
# FS Text-based Editor for DaVinci Resolve - macOS installer. Double-click, or run: bash install_mac.command
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="$HOME/.resolve-text-edit"
DEST="/Library/Application Support/Blackmagic Design/DaVinci Resolve/Workflow Integration Plugins/TextEdit"
# The speech engine only has builds for Python 3.9 to 3.13, so look for one of those.
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for v in python3.12 python3.11 python3.13 python3.10 python3.9 python3; do
    if command -v "$v" >/dev/null 2>&1 && \
       "$v" -c 'import sys; sys.exit(0 if (3,9) <= sys.version_info[:2] <= (3,13) else 1)' 2>/dev/null; then
      PY="$v"; break
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "FS Text-based Editor needs Python 3.12 (3.9 to 3.13 also work)."
  echo "Install Python 3.12 from https://www.python.org/downloads/macos/ and run this again."; exit 1
fi
echo "Using $("$PY" --version)"

# Stop a FS Text-based Editor helper that's still running, so its files can be replaced.
lsof -ti tcp:47615 -sTCP:LISTEN 2>/dev/null | xargs kill 2>/dev/null || true

# The Python environment is kept between installs and only changed when it needs to be (see
# server/setup_env.py): an update with nothing new to install downloads nothing. To rebuild it from
# scratch anyway, run:  ./install_mac.command fresh
mkdir -p "$DATA"
"$PY" "$HERE/server/setup_env.py" "$DATA" "${1:-}" || { echo "Setup failed. See the messages above."; exit 1; }

echo "3/3  Copying the plugin into Resolve (your Mac password is needed)"
sudo mkdir -p "$DEST"
sudo rsync -a --delete --exclude tests --exclude '__pycache__' --exclude '*.command' --exclude '*.bat' "$HERE/" "$DEST/"

echo
echo "Done. Restart DaVinci Resolve, then open Workspace > Workflow Integrations > FS Text-based Editor."
echo "Also check Preferences > System > General > External scripting using = Local."
