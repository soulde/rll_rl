# RLL-RL Rename and Algorithm Consolidation Design

## Intent

Move this fork to a clearly distinct public project named `rll_rl` (`robot_learning_lib_rl`) so future projects can depend on one maintained training library without confusing it with its upstream source.

## Goals

- Rename the Python import package from its original upstream module name to `rll_rl` and update all project-owned references without changing algorithm behavior as part of the rename.
- Consolidate algorithm work on `develop`, then promote the completed state to `main` and create a versioned GitHub release.
- Publish the renamed fork to the existing public repository `soulde/rll_rl` under the current GitHub owner.
- Keep project metadata, documentation, CI, and package discovery consistent with the new name.

## Non-goals

- Maintain an import compatibility package under the previous module name.
- Rewrite, tune, or otherwise change algorithm behavior during the rename.
- Publish to PyPI as part of the GitHub release unless requested separately.

## Current State

- The local checkout is clean on `develop`, tracking `origin/develop`; `main` and `develop` currently point to the same commit.
- Before this work, the project package directory and imports used the upstream module name; distribution metadata used the previous package name at version `5.5.1`.
- `develop` includes PPO, AMP, Distillation, DistillationPPO, FastSAC, and TD-MPC2 algorithm classes, plus standalone and PHP DAgger training support, AMP heading-frame/motion-source support, and transformer policy components.
- The current `rll_rl.algorithms.__all__` has duplicate entries and omits `DistillationPPO`, although that class is imported into the package namespace. Consolidation will normalize the export list to all six classes without changing their implementations.
- `origin/feat/supermimic` adds the `SuperMimic` algorithm and changes shared components. It is explicitly excluded from this consolidation; a later task will adapt it from an official reference supplied by the user.
- Other remote feature refs are older or divergent snapshots; merging their full trees can remove code already on `develop`. Their unique useful changes must be checked individually.
- The target public repository already exists and has a separate `src/rll_rl` implementation on `main` at `4854d062`. The user explicitly chose to replace that branch's code tree with this fork's renamed code.
- The GitHub connector has admin/push permission for the target. The local `gh` CLI token is invalid, so direct Git push may still require another authenticated path.

## Approaches

1. **Full package and project rename (selected).** Rename the import package, source references, docs, assets, package metadata, and repository to `rll_rl`; do not keep old import compatibility. This follows the request to replace the old name consistently and gives downstream projects a single new import path, with a breaking import change.
2. **Keep the original Python import path.** Rename only repository and display branding while leaving package imports under the upstream module name. This offers compatibility but leaves the main source of confusion in place.
3. **Add a compatibility bridge.** Rename the primary package and leave a forwarding package under the upstream module name. This eases migration but does not fully remove the old name and creates an additional surface to maintain.

## Design

- Use `rll_rl` for the Python package, distribution, and repository name, matching the target repository's metadata.
- Replace project-owned references to the original package throughout code, tests, docs, CI, packaging, and resource filenames. Keep third-party/upstream attribution and external historical URLs where they identify the original project rather than this fork.
- Review each remote branch against `develop`; bring forward only non-duplicated, still-relevant changes. Do not merge stale branch snapshots wholesale, and do not integrate SuperMimic in this work.
- Count algorithm classes separately from training methods: the current `algorithms` package has six public classes (PPO, AMP, Distillation, DistillationPPO, FastSAC, and TD-MPC2), with AMP and DistillationPPO as PPO variants. Record DAgger as a separate teacher-student training method implemented by its runner and storage, not as a class in `algorithms`.
- Explain the DAgger/Distillation relationship in documentation: both use teacher actions to train a student, but DAgger's distinguishing mechanism is iterative aggregation of teacher labels on learner-visited states, while Distillation is the teacher-output matching objective/workflow. The current Distillation runner also samples student rollouts, so note the practical overlap.
- Set the new package version to `0.1.0`. Promote `develop` to `main` and create a GitHub Release tagged `v0.1.0` after review.
- Replace the existing `soulde/rll_rl` `main` tree with the renamed fork and publish `develop`, `main`, and `v0.1.0`. Preserve the target's existing commit as a parent so the ref advances without erasing its history. Leave the source repository untouched.

## Constraints

- Keep algorithm changes limited to branch integration; the rename itself must not alter algorithm logic.
- Preserve the current license and upstream attribution.
- Do not merge a branch solely because its name suggests it contains an algorithm; verify its unique content against `develop` first.
- Do not publish a PyPI package in this work.
- The replacement commit must preserve the existing target `main` commit in its ancestry while using the renamed fork's tree.

## Open Implementation Calls

- File-level comparison shows the current algorithm feature work from DAgger, AMP heading-frame, FastSAC/TD-MPC2, and RGMT policy branches is already present on `develop`; the stale branch snapshots must not be merged wholesale. The non-finite-reward diagnostics stash remains a WIP and is outside the algorithm consolidation unless its status warrants inclusion.
- The implementation will preserve current project authorship, license, and external upstream citations; only fork-owned project identity is renamed.
