#!/bin/sh
set -eu
rm -f "$HOME/.local/share/nautilus/scripts/Send to InvenLens"
rm -f "$HOME/.local/share/kio/servicemenus/invenlens-import.desktop"
printf '%s\n' "Removed InvenLens Nautilus and Dolphin integrations."
