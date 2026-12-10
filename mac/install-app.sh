#!/bin/bash
# Install "GRAO Miner.app" in ~/Applications. Unofficial; MIT licence, see LICENSE.
# Clicking it asks light / medium / max, then opens a Terminal window that mines on the GPU;
# close that window (or Ctrl+C) to stop. The app runs a private copy of the miner files in
# ~/.grao-miner/app, so it keeps working if this folder moves.
#   install-app.sh [--desktop] [--dock] [--yes]
#     --desktop  also put an alias on the Desktop (an existing item of that name is left alone)
#     --dock     also add it to the Dock (this restarts the Dock)
#     --yes      do not ask before making the changes
# It always prints what it will change and asks first. Re-run after updating these files.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DESKTOP=0; DOCK=0; YES=0
for a in "$@"; do
  case "$a" in --desktop) DESKTOP=1 ;; --dock) DOCK=1 ;; --yes) YES=1 ;;
    *) echo "usage: install-app.sh [--desktop] [--dock] [--yes]"; exit 1 ;; esac
done
APPDIR=$HOME/.grao-miner/app
APP="$HOME/Applications/GRAO Miner.app"
ALIAS="$HOME/Desktop/GRAO Miner"
# these paths are written into an AppleScript and a shell command: refuse characters that would break out
case "$APPDIR$APP" in *[\'\"\\\`\$]*) echo "Your home folder path has a quote, backslash, \` or \$ in it - not installing."; exit 1 ;; esac

echo "This will:"
echo "  - copy the miner files to $APPDIR"
if [ -e "$APP" ]; then echo "  - REPLACE the existing $APP"; else echo "  - create $APP"; fi
if [ $DESKTOP = 1 ]; then
  if [ -e "$ALIAS" ] || [ -L "$ALIAS" ]; then echo "  - leave the existing Desktop item \"GRAO Miner\" as it is"
  else echo "  - add an alias \"GRAO Miner\" on the Desktop"; fi
fi
[ $DOCK = 1 ] && echo "  - add the app to the Dock (if not already there) and restart the Dock"
if [ $YES = 0 ]; then
  read -r -p "Go ahead? [y/N] " ok
  case "$ok" in y|Y|yes|YES) ;; *) echo "Nothing changed."; exit 0 ;; esac
fi

mkdir -p "$APPDIR/mac"; chmod 700 "$HOME/.grao-miner"
cp "$HERE/grao-mac.sh" "$HERE/graohash-metal.swift" "$APPDIR/mac/"
cp "$HERE/../make-fast.py" "$APPDIR/"
chmod 755 "$APPDIR/mac/grao-mac.sh"
mkdir -p "$HOME/Applications"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/grao.applescript" <<AS
set choice to choose from list {"light", "medium", "max"} with title "GRAO Miner" with prompt "How hard should the GPU work? (light keeps the Mac cool)" default items {"light"}
if choice is false then return
tell application "Terminal"
  activate
  do script "clear; '$APPDIR/mac/grao-mac.sh' " & (first item of choice) & "; echo; echo 'Stopped. You can close this window.'"
end tell
AS
osacompile -o "$TMP/GRAO Miner.app" "$TMP/grao.applescript"
rm -rf "$APP"
mv "$TMP/GRAO Miner.app" "$APP"
DONE="Installed: $APP"
if [ $DESKTOP = 1 ] && [ ! -e "$ALIAS" ] && [ ! -L "$ALIAS" ]; then
  osascript -e "tell application \"Finder\" to make alias file to (POSIX file \"$APP\") at (path to desktop folder)" \
    -e 'tell application "Finder" to set name of result to "GRAO Miner"' >/dev/null
  DONE="$DONE, Desktop alias"
fi
if [ $DOCK = 1 ]; then
  if ! defaults read com.apple.dock persistent-apps 2>/dev/null | grep -q "GRAO%20Miner.app"; then
    defaults write com.apple.dock persistent-apps -array-add \
      "<dict><key>tile-data</key><dict><key>file-data</key><dict><key>_CFURLString</key><string>file://${APP// /%20}/</string><key>_CFURLStringType</key><integer>15</integer></dict></dict></dict>"
    killall Dock
  fi
  DONE="$DONE, Dock"
fi
echo "$DONE"
