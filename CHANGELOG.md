# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Changed
- `openai` is no longer installed with the package, because the library itself never imports it. The OpenAI example needs the new extra: `pip install "meta-reasoning[openai]"`.

### Added
- `py.typed` marker, so type checkers use the package annotations.
- `meta_reasoning.__version__`.
