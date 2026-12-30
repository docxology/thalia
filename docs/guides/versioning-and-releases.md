# Versioning and releases

Development uses calendar versions. The planned `2026.12.30` edition
has no release date or assigned DOI. Cite the exact source commit.
Keep package metadata, runtime versions, citation, manuscript configuration,
CodeMeta, Zenodo metadata and the planned changelog heading aligned.

The [v0.4.0 release](https://github.com/docxology/thalia/releases/tag/v0.4.0)
was published on 2026-11-09. Its [citation](../releases/v0.4.0/CITATION.cff),
[Zenodo metadata](../releases/v0.4.0/.zenodo.json) and
[manuscript configuration](../releases/v0.4.0/config.yaml) are preserved from
[tag commit 0eb4a2ef](https://github.com/docxology/thalia/tree/0eb4a2efe6389f52f33e829a46c5519f1c06cbd0).
The [later configuration](../releases/v0.4.0/pre-calver-config.yaml) comes from
[the last checkout before CalVer](https://github.com/docxology/thalia/tree/a74f991a574b4e9bf7037dfe26df7b22c21e4994).
The [archive DOI](https://doi.org/10.5281/zenodo.21763245) identifies v0.1.0.

Before publication, run the [verification checks](../verification.md), record
the actual release date and URL, refresh the release metadata tests and
manuscript variables, and write release notes. Tag only with maintainer
authorization. Keep published tags and assigned DOIs immutable.
