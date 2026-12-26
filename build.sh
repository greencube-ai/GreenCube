#!/usr/bin/env bash
# Builds GreenCube on Linux with one command:  ./build.sh
# It looks for the tools it needs first and says what is missing.
#   --install-tools   installs the missing ones (Ubuntu 22.04 and 24.04)
#   --cpu             leaves out the graphics card (no Vulkan SDK needed)
#   --dev             opens the app while you edit the code, instead of making a package
set -euo pipefail
cd "$(dirname "$0")"

install=0 cpu=0 dev=0
for option in "$@"; do
  case "$option" in
    --install-tools) install=1 ;;
    --cpu) cpu=1 ;;
    --dev) dev=1 ;;
    *) echo "Unknown option: $option (use --install-tools, --cpu or --dev)"; exit 2 ;;
  esac
done

if [ "$install" = 1 ]; then
  command -v apt-get >/dev/null || { echo "--install-tools works on Ubuntu. On other systems, install the tools listed in README.md."; exit 1; }
  sudo apt-get update
  sudo apt-get install -y wget gnupg ca-certificates curl
  packages=(libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libxdo-dev patchelf file
            cmake ninja-build pkg-config libssl-dev libclang-dev clang build-essential)
  if [ "$cpu" = 0 ]; then
    release="$(. /etc/os-release && echo "$VERSION_CODENAME")"
    wget -qO- https://packages.lunarg.com/lunarg-signing-key-pub.asc | sudo tee /etc/apt/trusted.gpg.d/lunarg.asc >/dev/null
    sudo wget -qO "/etc/apt/sources.list.d/lunarg-vulkan-$release.list" "https://packages.lunarg.com/vulkan/lunarg-vulkan-$release.list"
    sudo apt-get update
    packages+=(vulkan-sdk spirv-headers)
  fi
  sudo apt-get install -y "${packages[@]}"
  if ! command -v cargo >/dev/null && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  fi
fi
[ -d "$HOME/.cargo/bin" ] && export PATH="$HOME/.cargo/bin:$PATH"

missing=()
node_version="$(node --version 2>/dev/null | sed 's/^v\([0-9]*\).*/\1/' || true)"
[ "${node_version:-0}" -ge 20 ] || missing+=("Node.js 20 or newer: https://nodejs.org/en/download")
for tool in cargo cmake ninja clang pkg-config patchelf; do
  command -v "$tool" >/dev/null || missing+=("$tool")
done
if command -v pkg-config >/dev/null; then
  for library in webkit2gtk-4.1 gtk+-3.0 librsvg-2.0 openssl; do
    pkg-config --exists "$library" || missing+=("$library (development files)")
  done
fi
[ "$cpu" = 1 ] || command -v glslc >/dev/null || missing+=("Vulkan SDK (or build with --cpu)")
if [ "${#missing[@]}" -gt 0 ]; then
  printf '\nStill needed before GreenCube can be built:\n\n'
  printf '  - %s\n' "${missing[@]}"
  printf '\nOn Ubuntu, install everything except Node.js with:  ./build.sh --install-tools\n'
  exit 1
fi

export CMAKE_GENERATOR=Ninja APPIMAGE_EXTRACT_AND_RUN=1
features=()
[ "$cpu" = 1 ] || features=(--features vulkan)

echo; echo "== Getting the parts of the interface"
npm ci --no-audit --no-fund
if [ "$dev" = 1 ]; then exec npx tauri dev "${features[@]}"; fi
echo; echo "== Building GreenCube (the first time takes a while)"
npx tauri build "${features[@]}" --bundles appimage,deb --config .github/tauri.ci-unsigned.json
echo; echo "Done. Your packages:"
ls -1 "${CARGO_TARGET_DIR:-src-tauri/target}"/release/bundle/{appimage/*.AppImage,deb/*.deb}
