# THALIA release notes

Use this index to find the notes for a specific distribution and the
evidence that belongs to that release.

| Version | Notes |
| --- | --- |
| [v0.4.0](v0.4.0.md) | Runtime composition, offline experiment planning, and publication evidence |
| [v0.3.1](v0.3.1.md) | Supplement repair and qualification |
| [v0.3.0](v0.3.0.md) | Methods, backend study evidence, and artifact migration |
| [v0.2.0](v0.2.0.md) | Earlier software and archive evidence |

## Verify a tagged download

For [the published v0.4.0 release](https://github.com/docxology/thalia/releases/tag/v0.4.0),
download `SHA256SUMS` and the assets it names into the same directory.
Run the check from that directory.

```sh
shasum -a 256 -c SHA256SUMS
```

Use the [release artifact guide](../release_artifacts.md#download-verification-and-inspection)
to inspect the verified downloads. The [release readiness guide](../release_readiness.md)
tracks the current checkout's release identity, archive history, and qualification.
