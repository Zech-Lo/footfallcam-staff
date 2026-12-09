#!/bin/bash
# Builds "Staff Finder.app" into app/build/ and copies it to ~/Applications.
# Needs only the Xcode Command Line Tools. The app uses this project's .venv, so keep the project folder where it is.
set -euo pipefail
cd "$(dirname "$0")"
PROJECT="$(cd .. && pwd)"
APP="build/Staff Finder.app"

mkdir -p build
if [ ! -f build/AppIcon.icns ]; then
  swift make_icon.swift build/icon.png
  mkdir -p build/AppIcon.iconset
  for s in 16 32 128 256 512; do
    sips -z $s $s build/icon.png --out "build/AppIcon.iconset/icon_${s}x${s}.png" >/dev/null
    sips -z $((s * 2)) $((s * 2)) build/icon.png --out "build/AppIcon.iconset/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns build/AppIcon.iconset -o build/AppIcon.icns
fi

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
swiftc -O -swift-version 5 -parse-as-library -target arm64-apple-macos14.0 StaffFinder.swift -o "$APP/Contents/MacOS/StaffFinder"
cp build/AppIcon.icns "$APP/Contents/Resources/"
sed "s|__PROJECT__|$PROJECT|" Info.plist > "$APP/Contents/Info.plist"
codesign --force --sign - "$APP"

mkdir -p ~/Applications
rm -rf ~/Applications/"Staff Finder.app"
cp -R "$APP" ~/Applications/
echo "Built ~/Applications/Staff Finder.app"
