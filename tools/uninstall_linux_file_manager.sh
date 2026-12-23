#!/bin/sh
set -eu
rm -f "$HOME/.local/share/nautilus/scripts/Send to DocuVela"
rm -f "$HOME/.local/share/kio/servicemenus/docuvela-import.desktop"
printf '%s\n' "Removed DocuVela Nautilus and Dolphin integrations."
