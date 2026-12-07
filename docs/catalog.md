# The apps catalog: adding an app

`catalog/apps.json` says where every app's releases are. Crucible's updater (`updatekit/`) and
BookForge's (`@owen/app-updater`) both read it. It is published at
`https://owenmorgan.com/apps/catalog.json`. The raw GitHub copy on main is the fallback, so
keep the file's name and place. Owen, 2026-12-07: "i have lots of other apps that ill
eventually add to this as well, so make sure its easy to add to".

## Add an app: one entry

Add an object to `"apps"`:

```json
{"key": "briefcase", "name": "Briefcase", "repo": "briefcase-releases",
 "files": {"windows": "Briefcase-Setup-v{version}.exe", "mac-arm64": "Briefcase-v{version}-mac-arm64.dmg"}}
```

- `key`: lower case, unique. The app asks for its own entry by this key.
- `repo`: the GitHub repo its releases are in. A private app publishes to a public
  `<app>-releases` repo.
- `tag_prefix`: what its tags start with; leave it out for `v`.
- `files`: the file an update downloads, per platform. The key is `windows`, `mac` or
  `linux`, optionally `-x64` or `-arm64`; `<os>-<arch>` is tried first, then `<os>`. A name may
  hold `{version}` (X.Y.Z) and `{tag}` (the whole tag).

No code changes anywhere. Then publish it (below).

## What a release must look like

- Tag: the prefix, then X.Y.Z (`v1.4.2`); nothing after it.
- Assets: each platform's file named in the entry, plus `SHA256SUMS`, which lists every other
  asset as `<sha256>  <name>`. An updater checks its download against it and refuses one that
  does not match. That is integrity, not a signature.
- A prerelease is never offered. Publish as a prerelease, test, then clear the flag (Crucible's
  `promote_release.py` does this).

## Check and publish

```
python -m updatekit catalog check catalog/apps.json            # the shape
python -m updatekit catalog check catalog/apps.json --online   # and each app's newest release
python catalog/publish.py                                      # check, bump revision, commit, push, copy
```

(Run the checker from the repo root, where `updatekit/` is importable, or with Crucible installed: its wheel carries updatekit.)
`publish.py` refuses a catalog with any problem. It copies only `apps/catalog.json` into
owenmorgan.com's web root on triton, then reads it back.
