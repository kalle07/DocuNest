#!/bin/sh
set -eu

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
HELPER="$PROJECT_ROOT/tools/invenlens_import.py"
PYTHON_COMMAND=${PYTHON:-python3}
PYTHON_BIN=$(command -v "$PYTHON_COMMAND" || true)
if [ -z "$PYTHON_BIN" ]; then
  echo "Python 3 was not found. Set PYTHON=/path/to/python3 and retry." >&2
  exit 1
fi
if [ ! -f "$HELPER" ]; then
  echo "InvenLens helper not found: $HELPER" >&2
  exit 1
fi

NAUTILUS_DIR="$HOME/.local/share/nautilus/scripts"
DOLPHIN_DIR="$HOME/.local/share/kio/servicemenus"
mkdir -p "$NAUTILUS_DIR" "$DOLPHIN_DIR"

# Nautilus passes selected local paths in NAUTILUS_SCRIPT_SELECTED_FILE_PATHS.
NAUTILUS_SCRIPT="$NAUTILUS_DIR/Send to InvenLens"
cat > "$NAUTILUS_SCRIPT" <<EOF
#!/bin/sh
exec "$PYTHON_BIN" "$HELPER" --nautilus-env
EOF
chmod +x "$NAUTILUS_SCRIPT"

# Generate a KDE service menu with desktop-entry-safe quoting.
"$PYTHON_BIN" - "$PYTHON_BIN" "$HELPER" "$DOLPHIN_DIR/invenlens-import.desktop" <<'PY'
from pathlib import Path
import sys

python = sys.argv[1].replace("\\", "\\\\").replace('"', '\\"')
helper = sys.argv[2].replace("\\", "\\\\").replace('"', '\\"')
target = Path(sys.argv[3])
content = f'''[Desktop Entry]
Type=Service
MimeType=application/pdf;application/x-pdf;text/plain;inode/directory;
X-KDE-ServiceTypes=KonqPopupMenu/Plugin
Actions=SendToInvenLens;
X-KDE-Priority=TopLevel

[Desktop Action SendToInvenLens]
Name=Send to InvenLens
Icon=folder-saved-search
Exec="{python}" "{helper}" -- %F
'''
target.write_text(content, encoding="utf-8")
PY

printf 'Installed Nautilus script: %s\n' "$NAUTILUS_SCRIPT"
printf 'Installed Dolphin service menu: %s\n' "$DOLPHIN_DIR/invenlens-import.desktop"
printf '%s\n' "Use right-click > Scripts > Send to InvenLens (Nautilus) or right-click > Actions > Send to InvenLens (Dolphin)."
printf '%s\n' "InvenLens must be running; duplicate decisions are completed in its browser interface."
