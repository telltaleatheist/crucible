#!/usr/bin/env bash
set -euo pipefail

RELEASE_BRANCH="main"
REPO_SLUG="telltaleatheist/crucible"

branch_override=""
dry_run=0

usage() {
  cat <<'USAGE'
Cut one release under a single tag v<version>: the sdist, the wheel and its
.sha256, the client and bootstrap tarballs, install.sh, install.ps1 and the Windows
setup crucible-setup-<version>.exe (built by scripts/build-installer.sh; run it on
the Windows PC in Git Bash).

  ./scripts/release.sh                 release main
  ./scripts/release.sh --dry-run       build and check, create nothing
  ./scripts/release.sh --branch <name> release a branch about to merge
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) dry_run=1; shift ;;
    --branch)
      [ $# -ge 2 ] || { echo "release: --branch needs a branch name" >&2; exit 2; }
      branch_override="$2"; shift 2 ;;
    -h|--help)
      usage
      exit 0 ;;
    *) echo "release: unknown argument $1" >&2; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

fail() { echo "release: $*" >&2; exit 1; }

for tool in git gh node npm python; do
  command -v "$tool" >/dev/null || fail "no $tool on PATH"
done
NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
[ "$NODE_MAJOR" -ge 20 ] || fail "node $NODE_MAJOR is too old; the SDK needs 20+"
python -c 'import build' 2>/dev/null || fail "python has no \`build\` module (pip install build)"
gh auth status >/dev/null 2>&1 || fail "gh is not logged in (gh auth login)"

WANTED_BRANCH="${branch_override:-$RELEASE_BRANCH}"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
[ "$BRANCH" = "$WANTED_BRANCH" ] \
  || fail "on branch $BRANCH, not $WANTED_BRANCH (releases come from $RELEASE_BRANCH; pass --branch to release another)"

[ -z "$(git status --porcelain)" ] \
  || fail "the working tree is dirty; a release must be reproducible from the tag"

HEAD_SHA="$(git rev-parse HEAD)"
git fetch --quiet origin "$BRANCH"
REMOTE_SHA="$(git rev-parse "origin/$BRANCH")"
[ "$HEAD_SHA" = "$REMOTE_SHA" ] \
  || fail "HEAD ($(git rev-parse --short HEAD)) is not origin/$BRANCH ($(git rev-parse --short "origin/$BRANCH")); push first"

VERSION="$(python scripts/bump.py --check)" \
  || fail "the version places are not one version (bump.py said why, above); if they disagree, run 'python scripts/bump.py --align', commit, push, and cut again"
TAG="v$VERSION"
echo "release: $TAG from $BRANCH ($(git rev-parse --short HEAD))"

echo "release: every generated file is current"
./scripts/check-generated.sh >/dev/null \
  || fail "a generated file is stale (named above); run './scripts/check-generated.sh --fix', commit, push, and cut again"

if git rev-parse -q --verify "refs/tags/$TAG" >/dev/null; then
  fail "tag $TAG already exists locally; a version is cut once"
fi
if git ls-remote --exit-code --tags origin "refs/tags/$TAG" >/dev/null 2>&1; then
  fail "tag $TAG already exists on origin; a version is cut once"
fi
if gh release view "$TAG" --repo "$REPO_SLUG" >/dev/null 2>&1; then
  fail "release $TAG already exists; a version is cut once"
fi

OUT="$REPO/dist"
rm -rf "$OUT"
mkdir -p "$OUT"

echo "release: building the python sdist and wheel"
python -m build --outdir "$OUT" >"$OUT/python-build.log" 2>&1 \
  || { cat "$OUT/python-build.log" >&2; fail "python -m build failed"; }
# setuptools stages the sdist in ./crucible-<version>/ and removes it, but on Windows a file
# held open by a scanner can survive the removal (tests/test_host_app_split.py, after 3.3.2
# and 3.5.3), and the next cut then refuses a dirty tree (CRU-46). Remove what is left.
if [ -d "$REPO/crucible-$VERSION" ]; then
  rm -rf "$REPO/crucible-$VERSION" \
    || echo "release: could not remove the sdist's staging folder crucible-$VERSION/; git ignores it" >&2
fi

echo "release: building the sdk"
( cd sdk/ts && npm ci --no-audit --no-fund >/dev/null && npm run build >/dev/null )
( cd sdk/ts && npm pack --silent --pack-destination "$OUT" >/dev/null )

echo "release: building the bootstrap"
( cd sdk/bootstrap && npm ci --no-audit --no-fund >/dev/null && npm run build >/dev/null )
( cd sdk/bootstrap && npm pack --silent --pack-destination "$OUT" >/dev/null )

echo "release: the generated installers match bootstrap's step list"
( cd sdk/bootstrap && npm run gen:install -- --check >/dev/null ) \
  || fail "sdk/bootstrap/scripts/install.sh|.ps1 are stale; run 'npm run gen:install' in sdk/bootstrap and commit them"
INSTALL_SH="$REPO/sdk/bootstrap/scripts/install.sh"
INSTALL_PS1="$REPO/sdk/bootstrap/scripts/install.ps1"
for asset in "$INSTALL_SH" "$INSTALL_PS1"; do
  [ -f "$asset" ] || fail "expected asset $asset was not generated"
done

SDIST="$OUT/crucible-$VERSION.tar.gz"
WHEEL="$OUT/crucible-$VERSION-py3-none-any.whl"
TGZ="$OUT/crucible-client-$VERSION.tgz"
BOOT="$OUT/crucible-bootstrap-$VERSION.tgz"
for asset in "$SDIST" "$WHEEL" "$TGZ" "$BOOT"; do
  [ -f "$asset" ] || fail "expected asset $asset was not built"
done

WHEEL_SHA="$WHEEL.sha256"
if command -v sha256sum >/dev/null 2>&1; then
  ( cd "$OUT" && sha256sum "$(basename "$WHEEL")" > "$(basename "$WHEEL_SHA")" )
else
  ( cd "$OUT" && shasum -a 256 "$(basename "$WHEEL")" > "$(basename "$WHEEL_SHA")" )
fi
[ -s "$WHEEL_SHA" ] || fail "could not write $WHEEL_SHA"

echo "release: building the Windows setup"
SETUP_EXE="$OUT/crucible-setup-$VERSION.exe"
./scripts/build-installer.sh --version "$VERSION" --wheel "$WHEEL" --out "$OUT" >"$OUT/installer-build.log" 2>&1 \
  || { cat "$OUT/installer-build.log" >&2; fail "the Windows setup did not build (why is above)"; }
[ -s "$SETUP_EXE" ] || fail "expected asset $SETUP_EXE was not built"

ASSETS=("$SDIST" "$WHEEL" "$WHEEL_SHA" "$TGZ" "$BOOT" "$INSTALL_SH" "$INSTALL_PS1" "$SETUP_EXE")
# SHA256SUMS (CRU-40): every other asset's digest, the release format updatekit and
# BookForge's updater share. An update checks its download against it before running it.
# Integrity only, not a signature (Owen, 2026-12-07: unsigned).
SUMS="$OUT/SHA256SUMS"
for asset in "${ASSETS[@]}"; do
  if command -v sha256sum >/dev/null 2>&1; then digest="$(sha256sum < "$asset")"
  else digest="$(shasum -a 256 < "$asset")"; fi
  printf '%s  %s\n' "${digest%% *}" "$(basename "$asset")"
done > "$SUMS" || fail "could not write $SUMS"
[ "$(wc -l < "$SUMS")" -eq "${#ASSETS[@]}" ] || fail "$SUMS does not list every asset"
ASSETS+=("$SUMS")
ASSET_LIST="$OUT/$(python scripts/promote_release.py --write-asset-list "$OUT" "${ASSETS[@]}")" \
  || fail "could not write the asset list into $OUT"

echo "release: built"
for asset in "${ASSETS[@]}" "$ASSET_LIST"; do
  echo "  $(basename "$asset")"
done

if [ "$dry_run" = "1" ]; then
  echo "release: --dry-run, so $TAG was not created"
  exit 0
fi

NOTES_HEADER="Server \`crucible\` $VERSION, TypeScript client \`@crucible/client\` $VERSION, and app-side bootstrapper \`@crucible/bootstrap\` $VERSION."
CHANGES="$(python scripts/changelog.py notes "$VERSION")" \
  || fail "docs/CHANGELOG.md has no section for $VERSION; ship.sh writes it when it cuts (python scripts/changelog.py cut $VERSION)"
NOTES_HEADER="$NOTES_HEADER

## What changed

$CHANGES"
if [ -n "$branch_override" ]; then
  NOTES_HEADER="$NOTES_HEADER

Cut from branch \`$branch_override\` at \`$(git rev-parse --short HEAD)\`, before it was merged to \`$RELEASE_BRANCH\`."
fi
NOTES_HEADER="$NOTES_HEADER

Install the client, and the bootstrapper beside it (it peer-depends on the client at this exact version):

\`\`\`
npm install https://github.com/$REPO_SLUG/releases/download/$TAG/crucible-client-$VERSION.tgz
npm install https://github.com/$REPO_SLUG/releases/download/$TAG/crucible-bootstrap-$VERSION.tgz
\`\`\`"

NOTES_HEADER="$NOTES_HEADER

### Windows setup

\`crucible-setup-$VERSION.exe\` installs Crucible for the signed-in user with a normal
wizard. It is not signed yet, so Windows SmartScreen says it protected the PC: click
**More info**, then **Run anyway**.

### Environments

This release carries CODE. \`crucible install <type>\` builds a job env from its
recipe (\`crucible/envs/<type>/<recipe>.txt\`) with pip, from PyPI and the
pinned indexes; \`install.sh\` and \`install.ps1\` download the pinned CPython from
python-build-standalone and pip this release's wheel into it; the Windows host
imports Ubuntu's own WSL image from cloud-images.ubuntu.com. None of those bytes
are ours, so none of them are here."

gh release create "$TAG" \
  --repo "$REPO_SLUG" \
  --target "$HEAD_SHA" \
  --title "$TAG" \
  --prerelease --latest=false \
  --generate-notes \
  --notes "$NOTES_HEADER" \
  "${ASSETS[@]}" "$ASSET_LIST"

echo "release: $TAG candidate created (prerelease, not latest)"
echo "release: put it on every machine and test it there: ./scripts/deploy.sh --release $VERSION"
echo "release: then promote it:"
echo "  $(python scripts/promote_release.py --tag "$TAG" --print-command)"
gh release view "$TAG" --repo "$REPO_SLUG" --json tagName,url,assets \
  --jq '.tagName + "  " + .url, (.assets[] | "  asset: " + .name + " (" + (.size|tostring) + " bytes)")'
