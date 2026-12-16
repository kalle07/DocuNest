#!/bin/sh
set -eu
rm -f "$HOME/.local/share/nautilus/scripts/Send to DocuNest"
rm -f "$HOME/.local/share/kio/servicemenus/docunest-import.desktop"
printf '%s\n' "Removed DocuNest Nautilus and Dolphin integrations."
