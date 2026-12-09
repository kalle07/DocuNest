#!/bin/sh
set -eu
rm -f "$HOME/.local/share/nautilus/scripts/Send to ModelChat"
rm -f "$HOME/.local/share/kio/servicemenus/modelchat-import.desktop"
printf '%s\n' "Removed ModelChat Nautilus and Dolphin integrations."
