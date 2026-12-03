# Maintaining THALIA release notes

Follow the [documentation contract](../AGENTS.md) and
[repository instructions](../../AGENTS.md) when editing this folder.

- Keep each note tied to its own version. Check the release tag, manifest,
  and named downloads before changing historical artifact or checksum references.
- For proposals on the current checkout, check version, citation, and manuscript
  metadata together. Prepare the
  [locked development environment](../quickstart.md#install--verify) first,
  then run this check from the repository root.

  ```sh
  uv run --project . --no-sync python -m pytest tests/test_release_metadata.py
  ```

- Follow the [release evidence contract](../release_artifacts.md) for package
  and consumer receipts. Preserve each version's archive and the original
  benchmark observation when describing later software changes.
