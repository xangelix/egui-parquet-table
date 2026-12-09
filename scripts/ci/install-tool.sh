#!/usr/bin/env bash
# Install a pinned release binary of a CI tool, verified against the SHA-256
# recorded below before anything is unpacked.
#
#   scripts/ci/install-tool.sh <tool> [<tool>...]
#   scripts/ci/install-tool.sh --list
#
# Tools: cargo-deny.
#
# The binaries land in $CI_TOOLS_DIR (default: $RUNNER_TEMP/ci-tools on
# GitHub Actions, target/tools elsewhere). On GitHub Actions the directory is
# appended to $GITHUB_PATH, so later steps find the tools by name. A tool
# already there is kept only when its own SHA-256 is the pinned binary's, and
# a freshly unpacked one must match that pin too.
#
# Why not `cargo install` or a third-party installer action: a release binary
# whose digest is pinned in this file is the same bytes on every run, needs
# no compiler, and trusts nothing beyond the tool's own published release.
#
# Bumping a tool: change its version, URLs and digests together. Take each
# archive digest from the release's published checksum (the `.sha256` file
# beside the archive, or the asset digest GitHub shows on the release page),
# download the asset, and check that `sha256sum` agrees; then pin the SHA-256
# of the binary inside it (sha256sum of the unpacked member).
#
# Exit status: 0 = installed, 1 = download or verification failure,
# 2 = usage error or unsupported platform.
set -euo pipefail

die() { echo "install-tool: $1" >&2; exit "${2:-1}"; }

# ---- pins ------------------------------------------------------------------
# One line per tool and platform:
#   <tool> <platform> <version> <archive sha256> <url> <path of the binary inside the archive> <binary sha256>

PINS="
cargo-deny x86_64-linux 0.22.3 f035cdae94653ba549241b4ef9e442b35649e9f7f5c1ee462381571763a9ff8c https://github.com/EmbarkStudios/cargo-deny/releases/download/0.22.3/cargo-deny-0.22.3-x86_64-unknown-linux-musl.tar.gz cargo-deny-0.22.3-x86_64-unknown-linux-musl/cargo-deny 5e7b8eeebfd444dad8e949ca7ba2148091fd56e5a7e6464dc59c76a2225f81ad
cargo-deny aarch64-linux 0.22.3 7058ed596d0c395c793f8b9da2a5f9c1701bcf80988bead0e3774b30fc15b68d https://github.com/EmbarkStudios/cargo-deny/releases/download/0.22.3/cargo-deny-0.22.3-aarch64-unknown-linux-musl.tar.gz cargo-deny-0.22.3-aarch64-unknown-linux-musl/cargo-deny 58d00aa424861c45d4e772bf885ec44e6ce751230406eb92d1c40a9bd9192942
"

# ---- helpers ---------------------------------------------------------------

platform() {
    local os arch
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$arch" in
        x86_64 | amd64) arch=x86_64 ;;
        aarch64 | arm64) arch=aarch64 ;;
    esac
    case "$os" in
        Linux) echo "$arch-linux" ;;
        *) echo "$arch-$os" ;;
    esac
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

install_one() {
    local tool="$1" plat line version sha url member binary dest tmp archive got
    plat="$(platform)"
    line="$(printf '%s\n' "$PINS" | awk -v t="$tool" -v p="$plat" '$1 == t && $2 == p')"
    if [ -z "$line" ]; then
        if printf '%s\n' "$PINS" | awk -v t="$tool" '$1 == t { found = 1 } END { exit !found }'; then
            die "no pinned $tool build for $plat; install it with your package manager" 2
        fi
        die "unknown tool '$tool' (scripts/ci/install-tool.sh --list)" 2
    fi
    read -r _ _ version sha url member binary <<<"$line"
    [[ "$binary" =~ ^[0-9a-f]{64}$ ]] || die "$tool: no binary SHA-256 pinned" 2
    dest="$TOOLS_DIR/$tool"

    if [ -x "$dest" ] && [ ! -L "$dest" ] && [ "$(sha256_of "$dest")" = "$binary" ]; then
        echo "install-tool: $tool $version already in $TOOLS_DIR (sha256 verified)" >&2
        return 0
    fi

    tmp="$SCRATCH/$tool"
    mkdir "$tmp"
    archive="$tmp/archive.tar.gz"
    echo "install-tool: downloading $tool $version" >&2
    # https only (redirects too), bounded in time and size; the pin decides.
    curl --proto '=https' --tlsv1.2 --fail --silent --show-error --location \
        --retry 3 --retry-delay 2 --connect-timeout 30 --max-time 600 \
        --max-filesize $((64 * 1024 * 1024)) --output "$archive" "$url" \
        || die "download failed: $url"
    got="$(sha256_of "$archive")"
    if [ "$got" != "$sha" ]; then
        die "$tool $version: SHA-256 mismatch (expected $sha, got $got); refusing to install"
    fi
    mkdir "$tmp/unpacked"
    tar -xzf "$archive" -C "$tmp/unpacked" "$member" || die "$tool: '$member' not found in the archive"
    got="$(sha256_of "$tmp/unpacked/$member")"
    if [ "$got" != "$binary" ]; then
        die "$tool $version: the unpacked binary's SHA-256 is $got, not the pinned $binary; refusing to install"
    fi
    mkdir -p "$TOOLS_DIR"
    rm -f "$dest"
    install -m 0755 "$tmp/unpacked/$member" "$dest"
    echo "install-tool: $tool $version -> $dest (sha256 verified)" >&2
}

# ---- main ------------------------------------------------------------------

[ "$#" -gt 0 ] || die "usage: scripts/ci/install-tool.sh <tool>... | --list" 2

if [ "$1" = "--list" ]; then
    printf '%s\n' "$PINS" | awk 'NF { print $1, $3, $2 }'
    exit 0
fi

if [ -n "${CI_TOOLS_DIR:-}" ]; then
    TOOLS_DIR="$CI_TOOLS_DIR"
elif [ -n "${RUNNER_TEMP:-}" ]; then
    TOOLS_DIR="$RUNNER_TEMP/ci-tools"
else
    TOOLS_DIR="$(git rev-parse --show-toplevel)/target/tools"
fi

SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

for tool in "$@"; do
    install_one "$tool"
done

if [ -n "${GITHUB_PATH:-}" ]; then
    echo "$TOOLS_DIR" >>"$GITHUB_PATH"
fi
