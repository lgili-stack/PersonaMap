#!/bin/bash
# Build (and install) Persona Map.app around web/index.html. Configure in app.conf.
# Page and data edits need no rebuild: the app reads web/ from this project on every launch.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/app.conf"
ROOT_ABS="$(cd "$HERE/$ROOT" && pwd)"
[ -f "$ROOT_ABS/index.html" ] || { echo "page not found: $ROOT_ABS/index.html"; exit 1; }
EXE="$(echo "$APP_NAME" | tr -cd '[:alnum:]')"
BUILD="$HERE/build"
APP="$HERE/dist/$APP_NAME.app"
mkdir -p "$BUILD" "$HERE/dist"

echo "→ icon"
ICON_KEY="$(printf '%s ' "${ICON[@]}")"
if [ ! -f "$BUILD/AppIcon.icns" ] || [ "$HERE/make_icon.m" -nt "$BUILD/AppIcon.icns" ] || [ "$(cat "$BUILD/.icon_key" 2>/dev/null)" != "$ICON_KEY" ]; then
  clang -O2 -fobjc-arc -framework Cocoa "$HERE/make_icon.m" -o "$BUILD/make_icon"
  "$BUILD/make_icon" "$BUILD/icon_1024.png" "${ICON[@]}"
  ICONSET="$BUILD/AppIcon.iconset"; rm -rf "$ICONSET"; mkdir "$ICONSET"
  for s in 16 32 128 256 512; do
    sips -z "$s" "$s" "$BUILD/icon_1024.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
    sips -z $((s * 2)) $((s * 2)) "$BUILD/icon_1024.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns "$ICONSET" -o "$BUILD/AppIcon.icns"
  echo "$ICON_KEY" > "$BUILD/.icon_key"
fi

echo "→ compile"
clang -O2 -fobjc-arc -Wall -mmacosx-version-min=13.0 -framework Cocoa -framework WebKit -framework UniformTypeIdentifiers \
  "$HERE/main.m" -o "$BUILD/$EXE"

echo "→ bundle"
rm -rf "$APP"; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BUILD/$EXE" "$APP/Contents/MacOS/$EXE"
cp "$BUILD/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
# fallback copy of the page and its data, used only if the project folder can't be read
rsync -a --exclude ".*" --exclude "*.tmp" "$ROOT_ABS/" "$APP/Contents/Resources/web/"
P="$APP/Contents/Info.plist"; cp "$HERE/Info.plist" "$P"
plutil -replace CFBundleName -string "$APP_NAME" "$P"
plutil -replace CFBundleDisplayName -string "$APP_NAME" "$P"
plutil -replace CFBundleIdentifier -string "$BUNDLE_ID" "$P"
plutil -replace CFBundleExecutable -string "$EXE" "$P"
plutil -replace ShellRoot -string "$ROOT_ABS" "$P"
plutil -replace ShellBG -string "$BG" "$P"
plutil -replace ShellBGDark -string "$BG_DARK" "$P"

echo "→ sign (App Sandbox + hardened runtime)"
# The sandbox lets the app read only web/ (and files picked in the Open panel), with no write access
# outside the app's own container. network.client is on only because WebKit needs it (entitlements.plist). The absolute path lives only in
# build/ and the built app, which are not committed.
ENT="$BUILD/entitlements.plist"
cp "$HERE/entitlements.plist" "$ENT"
plutil -insert "com\.apple\.security\.temporary-exception\.files\.absolute-path\.read-only" -array "$ENT"
plutil -insert "com\.apple\.security\.temporary-exception\.files\.absolute-path\.read-only.0" -string "$ROOT_ABS/" "$ENT"
codesign --force --options runtime --entitlements "$ENT" --sign - "$APP"
codesign --verify --strict "$APP"
touch "$APP"
echo "✓ $APP"

if [ "${INSTALL:-1}" = "1" ] && [ "${1:-}" != "--no-install" ]; then
  DEST="/Applications"; [ -w "$DEST" ] || DEST="$HOME/Applications"; mkdir -p "$DEST"
  rm -rf "$DEST/$APP_NAME.app"; cp -R "$APP" "$DEST/"; touch "$DEST/$APP_NAME.app"
  /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$DEST/$APP_NAME.app" >/dev/null 2>&1 || true
  echo "✓ installed: $DEST/$APP_NAME.app"
fi
