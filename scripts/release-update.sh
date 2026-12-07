#!/usr/bin/env bash
# One command from "the code is finished" to "every machine's Update now button offers it".
#
#   ./scripts/release-update.sh                  cut the version git history computes, install it
#                                                on this machine, promote it
#   ./scripts/release-update.sh --release 3.0.0  a version already cut: install (if needed) and promote
#   ./scripts/release-update.sh --dry-run        say what it would do, change nothing
#
# Steps:
#   1. ship.sh cuts the release: a GitHub prerelease, which no updater takes yet.
#   2. deploy.sh installs it on THIS machine only, to prove it installs and serves.
#   3. promote_release.py clears the prerelease flag, so releases/latest names it. It runs from
#      a temporary checkout at the tag, and the other machines are --allow-behind.
#   4. It checks that releases/latest really names it.
# Then every other machine shows the pulsing Update now button. Apps that use Crucible need
# nothing: they talk to whatever server is running.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

FLEET="pc mac"
fail() { echo "release-update: $*" >&2; exit 1; }
say() { echo; echo "=== $* ==="; }

version=""
dry_run=0
here=""
case "$(uname -s)" in
  Darwin) here="mac" ;;
  *) here="pc" ;;
esac

while [ $# -gt 0 ]; do
  case "$1" in
    --release) [ $# -ge 2 ] || fail "--release needs a version"; version="${2#v}"; shift 2 ;;
    --on) [ $# -ge 2 ] || fail "--on needs a machine ($FLEET)"; here="$2"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) fail "unknown argument $1 (see --help)" ;;
  esac
done
case " $FLEET " in *" $here "*) ;; *) fail "--on $here is not a machine of the fleet ($FLEET)" ;; esac
others="$(for m in $FLEET; do [ "$m" = "$here" ] || printf '%s ' "$m"; done)"

if [ "$dry_run" = "1" ]; then
  if [ -z "$version" ]; then version="$(python scripts/bump.py --from-commits)"; fi
  echo "release-update: would cut v$version (unless it is cut already), install it on $here,"
  echo "release-update: promote it with the others behind ($others), and check releases/latest."
  exit 0
fi

if [ -z "$version" ]; then
  say "1. the cut"
  ./scripts/ship.sh
  version="$(python scripts/bump.py --check)"
else
  say "1. the cut: v$version is cut already"
  gh release view "v$version" >/dev/null 2>&1 || fail "there is no release v$version on GitHub"
fi

say "2. install v$version on $here"
./scripts/deploy.sh --release "$version" --only "$here" --yes

say "3. promote v$version"
git fetch -q --tags origin
checkout="$(mktemp -d)"
cleanup() { git worktree remove --force "$checkout" >/dev/null 2>&1 || rm -rf "$checkout"; }
trap cleanup EXIT
git worktree add -q --detach "$checkout" "v$version"
behind=()
for m in $others; do behind+=(--allow-behind "$m"); done
said="$(mktemp)"
(cd "$checkout" && python scripts/promote_release.py --tag "v$version" --publish \
  --confirmed-install-smoke "${behind[@]}") | tee "$said"
# promote names each machine it waived and the release it runs: "waived: mac (runs 3.8.3; ...)".
behind_now="$(grep -o 'waived: [a-z]* (runs [0-9.]*' "$said" | sed 's/waived: \([a-z]*\) (runs \(.*\)/\1 (on \2)/' | paste -sd, - || true)"
unreached="$(grep -o 'waived: [a-z]* (unreachable' "$said" | sed 's/waived: \([a-z]*\).*/\1/' | paste -sd, - || true)"
rm -f "$said"

say "4. check"
latest="$(gh api repos/telltaleatheist/crucible/releases/latest -q .tag_name)"
[ "$latest" = "v$version" ] || fail "releases/latest names $latest, not v$version: the promote did not take"
echo "release-update: v$version is the latest release."
if [ -n "$behind_now" ]; then
  echo "release-update: $here runs it. Now offering Update now: $behind_now."
elif [ -n "$unreached" ]; then
  echo "release-update: $here runs it. Not reached, so not known: $unreached; it offers Update now once it checks."
else
  echo "release-update: $here runs it, and so does every other machine that answered; none has an update to offer."
fi
