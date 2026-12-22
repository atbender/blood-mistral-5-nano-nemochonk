#!/usr/bin/env bash
# Install the pinned Linux ARM64 Blood distribution under this checkout only.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || {
    echo "This installer targets a Linux ARM64 Spark." >&2
    exit 1
}
mkdir -p .local
exec 8>.local/toolchain.lock
flock -n 8
archive=.local/blood.tar.gz
sha=248d179c4d42c238a05ab8508b5de2c9ee32782290532274e8056393e46d1e90
if [[ ! -f $archive ]]; then
    tmp=$(mktemp .local/blood.XXXXXX)
    trap 'rm -f "$tmp"' EXIT
    curl --fail --location --retry 3 --output "$tmp" \
        https://github.com/anomalyco/blood/releases/download/v0.0.19/blood-0.0.19-linux-arm64.tar.gz
    printf '%s  %s\n' "$sha" "$tmp" | sha256sum -c -
    mv "$tmp" "$archive"
fi
printf '%s  %s\n' "$sha" "$archive" | sha256sum -c -
if [[ ! -d .local/toolchain ]]; then
    staging=$(mktemp -d .local/extract.XXXXXX)
    tar -xzf "$archive" --no-same-owner -C "$staging"
    [[ -x $staging/blood ]]
    mv "$staging" .local/toolchain
fi
.local/toolchain/blood --version | grep -F 'blood 0.0.19 '
if [[ ${1:-} == --local-clang && ! -x .local/clang/usr/bin/clang-18 ]]; then
    mkdir -p .local/clang
    (
        cd .local/clang
        apt-get download clang-18 libclang-cpp18 libclang-common-18-dev libllvm18
        for deb in *.deb; do dpkg-deb -x "$deb" .; done
    )
fi
if [[ -x .local/clang/usr/bin/clang-18 ]]; then
    LD_LIBRARY_PATH="$PWD/.local/clang/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}" \
        .local/clang/usr/bin/clang-18 --version | head -n1
fi
