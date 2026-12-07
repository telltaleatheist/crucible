# updatekit

One update library for Owen's Python apps. Crucible is the first app to use it. Standard library
only, and it names no app.

```python
import updatekit

catalog, source = updatekit.fetch(sources, cache=state / "catalog.json")
found = updatekit.check(catalog, "crucible", current_version)
if found.available:                       # a person clicked "Update now"
    updatekit.Updater(state, updatekit.Hooks(
        can_update=lambda: (True, ""),         # or (False, "a job is running")
        before_install=take_the_hold,          # in the app, before anything runs
        installer_command=lambda release, file: [...],
        after_install=lambda release: None,    # commands run after a good install
        restart=lambda release: None,
    )).install(found)
```

- **The catalog** (`catalog.py`) lists the release homes and one entry per app. Fetching it
  tries each source in order and keeps the last good copy. See the crucible repo's
  docs/catalog.md.
- **The check** (`releases.py`) asks the homes in order. It takes the newest release that is
  not a draft or a prerelease, whose tag is the prefix plus X.Y.Z, and that carries this
  platform's file and `SHA256SUMS`. A token in `UPDATEKIT_GITHUB_TOKEN` or `GITHUB_TOKEN` reaches
  private repos.
- **The install** (`install.py`, `runner.py`) downloads the file and refuses it unless it
  matches `SHA256SUMS`. It runs the app's hooks, then the install command in a detached process
  that outlives the app, logging `started`, `finished` or `failed` (with why) to
  `update-log.jsonl` (`Updater.status()`).
- **The checker**: `python -m updatekit catalog check <file> [--online]`.

Tests: `python -m pytest updatekit/tests`.
