# Versioning and deprecation policy

Meta-Reasoning follows [semantic versioning](https://semver.org/).

## Public API

The public API is everything listed in `meta_reasoning.__all__`, with the documented
behavior of those names. Modules, functions and attributes whose names start with an
underscore are internal and can change in any release.

## While the version is 0.x

- Patch releases (0.x.y) contain only fixes and do not change the public API.
- Minor releases (0.x.0) can change the public API. A name or behavior that is going away
  first emits a `DeprecationWarning` for at least one minor release, and the changelog
  says what to use instead.
- Every change that affects users is listed in `CHANGELOG.md`.

## From 1.0

Breaking changes happen only in major releases, after at least one minor release with a
`DeprecationWarning`.

## Errors

Failures while a run is in progress are raised as subclasses of
`meta_reasoning.MetaReasoningError`. Failures of the language model backend are raised as
`BackendError`, with the original exception as its cause. Invalid arguments raise
`ValueError` or `TypeError`, as usual in Python.
