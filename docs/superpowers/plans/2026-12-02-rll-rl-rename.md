# RLL-RL Rename and Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename the library and repository identity to `rll_rl`, document the algorithm inventory, and prepare version `0.1.0` on `main` for a public GitHub release.

**Architecture:** Keep the current algorithm implementation on `develop`, since the useful DAgger, AMP, FastSAC/TD-MPC2, and RGMT changes are already integrated there. Rename the Python package and project-owned references without a compatibility shim, update package metadata and docs, then promote the reviewed state to `main` and publish it to a new public repository.

**Tech Stack:** Python package (`setuptools`/`pyproject.toml`), uv lockfile, Sphinx docs, Git/GitHub.

**Spec:** `docs/superpowers/specs/2026-12-02-rll-rl-rename-design.md`

## Global Constraints

- The Python import package, distribution name, and repository name are `rll_rl`.
- Set the initial version to `0.1.0`.
- Do not retain a compatibility package under the previous import name.
- Do not integrate the `origin/feat/supermimic` branch; the user will provide an official reference for a later adaptation.
- Preserve algorithm logic during the rename and do not merge stale branch snapshots wholesale.
- Count six classes under `algorithms`; identify DAgger as a separate training method, and explain its overlap with Distillation.
- Preserve upstream attribution, license, and external links that specifically refer to the original project.
- Existing public GitHub repository target is `soulde/rll_rl`; replace its `main` code tree while preserving history; leave the source repository unchanged.
- Do not publish to PyPI in this work.
- Do not add or run tests unless requested; use read-only consistency checks for names, packaging, and Git state.

## Review Focus

- Any remaining first-party reference to the previous package or distribution name — scan all tracked files while distinguishing upstream citations.
- Package discovery and imports after moving the existing package directory to `rll_rl/` — inspect `pyproject.toml` and package-level imports.
- User-facing install and repository links — inspect README, docs configuration, citation metadata, and project URLs.
- Algorithm inventory accuracy — confirm six exported algorithm classes and separately describe DAgger and Distillation.
- Release identity — confirm project version and tag both read `0.1.0` before promoting `develop` to `main`.

---

### Task 1: Reconcile algorithm branches and document the inventory

**Files:**
- Modify: `docs/guide/configuration.rst`
- Modify: `docs/guide/overview.rst`
- Modify: `docs/api/algorithms.rst`
- Modify: `docs/api/runners.rst`
- Modify: `README.md`
- Reference: `rll_rl/algorithms/__init__.py`
- Reference: `rll_rl/runners/dagger_runner.py`
- Reference: `rll_rl/algorithms/distillation.py`

- [x] Confirm `develop` exports PPO, AMP, Distillation, DistillationPPO, FastSAC, and TD-MPC2.
- [x] Confirm DAgger is implemented as a runner/storage training method, not an `algorithms` class.
- [x] Normalize `rll_rl.algorithms.__all__` to expose the six imported classes exactly once; keep algorithm math unchanged.
- [x] Update algorithm overview docs to list the six classes, mark AMP and DistillationPPO as PPO variants, and distinguish DAgger from Distillation while explaining their teacher-student overlap.
- [x] Compare remote branch tips to `develop`; retain the current integration without wholesale merging stale snapshots. Exclude SuperMimic and the WIP non-finite diagnostics branch.
- [x] Use `rg` and `git diff --check` to inspect the docs and export-list change; do not run tests.

### Task 2: Rename the Python package and imports

**Files:**
- Rename: existing package directory to `rll_rl/`
- Modify: all tracked Python sources, tests, and docs that use the project import name
- Modify: `pyproject.toml`

- [x] Rename the package directory to `rll_rl/` and update first-party imports, module references, autodoc paths, and code examples from the previous module prefix to `rll_rl`.
- [x] Update setuptools package discovery to include `rll_rl*` and `rll_rl`.
- [x] Do not create a compatibility alias or leave old-name imports.
- [x] Search tracked files for old package references and inspect each remaining hit; retain only references that explicitly identify upstream code or historical provenance.

### Task 3: Rename project identity, resources, and packaging metadata

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Modify: `README.md`, `CITATION.cff`, `CONTRIBUTING.md`, and documentation pages
- Rename: `docs/_static/rll_rl_*` assets to `rll_rl_*`
- Modify: `.github/workflows/**` and docs settings when they contain project-owned old-name references

- [x] Set distribution metadata to `rll_rl`, version to `0.1.0`, and project URLs to `https://github.com/soulde/rll_rl`.
- [x] Update install instructions, clone commands, docs links, citation repository URL, branding, and asset references to the new repository/package identity.
- [x] Preserve attribution URLs to the upstream project where they remain citations or describe upstream integrations.
- [x] Synchronize `uv.lock` with the updated project metadata without changing dependency versions.
- [x] Check case-insensitive old-name occurrences across tracked files and review each one.

### Task 4: Promote and publish version 0.1.0

**Files / Git state:**
- Branch: `develop`
- Branch: `main`
- Existing remote repository: `soulde/rll_rl` (public, current `main` `4854d062`)
- Release tag: `v0.1.0`

- [x] Review the full diff and consistency scans on `develop`; record skipped runtime verification (tests and rendered docs were not run).
- [x] Promote the completed `develop` tree to `main` as requested, with the existing remote `main` commit retained as an ancestor.
- [ ] Push local `develop` and replace remote `main` with the renamed fork's tree, preserving the existing remote `main` commit as an ancestor.
- [ ] Create GitHub Release `v0.1.0` with release notes listing six algorithm classes and the separate DAgger method.
- [ ] If no authenticated GitHub write path succeeds, leave the local `develop`/`main` state ready and report the exact push or release operation that remains pending.

## Execution Notes

- The current checkout is already on `develop`, clean aside from the design and plan documents created for this work.
- The connected GitHub integration can read and administer the target repository; check direct Git push before choosing an API-based fallback.
