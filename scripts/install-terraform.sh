#!/usr/bin/env bash
# Downloads HashiCorp's official Terraform release, verifies its SHA-256 against
# HashiCorp's published checksums, and unpacks it into ./.bin (gitignored).
# No sudo, no system paths, no Homebrew.
set -euo pipefail

VERSION="${TERRAFORM_VERSION:-1.17.2}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="https://releases.hashicorp.com/terraform/${VERSION}"
ZIP="terraform_${VERSION}_darwin_arm64.zip"
SUMS="terraform_${VERSION}_SHA256SUMS"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

curl -fsSL -o "$WORK/$ZIP" "$BASE/$ZIP"
curl -fsSL -o "$WORK/$SUMS" "$BASE/$SUMS"

EXPECTED="$(grep " $ZIP\$" "$WORK/$SUMS" | cut -d' ' -f1)"
ACTUAL="$(shasum -a 256 "$WORK/$ZIP" | cut -d' ' -f1)"
echo "expected: $EXPECTED"
echo "actual:   $ACTUAL"

if [ -z "$EXPECTED" ] || [ "$EXPECTED" != "$ACTUAL" ]; then
  echo "CHECKSUM MISMATCH - not installing" >&2
  exit 1
fi

mkdir -p "$ROOT/.bin"
unzip -o -q "$WORK/$ZIP" terraform -d "$ROOT/.bin"
chmod +x "$ROOT/.bin/terraform"
"$ROOT/.bin/terraform" version
