#!/bin/sh
# Crucible's update helper on a Mac (CRU-46). Run by updatekit's detached runner in place of
# install.sh itself: it says the update has started and how it ended in a notification (never
# a window that takes focus), and while it runs, <home>/update/update-lock.json says so, so a
# Crucible window opened meanwhile says "Crucible is updating" instead of starting. The
# notifications are a courtesy: when osascript cannot show them, the install runs all the same.
#
#   update-notify.sh <install.sh> <version> <lock file>
installer="$1"
release="$2"
lock="$3"

notify() {
  command -v osascript >/dev/null 2>&1 || return 0
  osascript -e "display notification \"$1\" with title \"Crucible\"" >/dev/null 2>&1 || true
}

mkdir -p "$(dirname "$lock")" 2>/dev/null
printf '{"release": "%s", "started": %s, "pid": %s}\n' "$release" "$(date +%s)" "$$" > "$lock" 2>/dev/null
notify "Updating Crucible to $release. It reopens by itself."
sh "$installer" --release "$release"
code=$?
rm -f "$lock"
if [ "$code" -eq 0 ]; then
  notify "Crucible is updated to $release."
else
  notify "Crucible could not update to $release (the installer stopped with code $code)."
fi
exit "$code"
