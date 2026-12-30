# Experiment source archive

The user stopped experiments on 30 December 2026. Start with ../guide.md for current results and ../log.md for the decision history.

This directory preserves the experiment launchers, analysis, training, diagnostics and tests developed during the challenge. File paths remain stable for imports and source manifests. Do not run a historical launcher as a setup step. Check the fixed plans, time guards, allowed observations and current GPU budget before any explicitly requested new experiment.

The deployed release is the immutable r08 package. The latest source also contains optional, unproven experiments. In particular, opening_damping defaults to false and has no demonstrated autonomous score gain. Native GR00T, hybrid, assisted and restored-state results must remain distinct.

Source syntax and credential-pattern scans passed during consolidation. The compliance suite reached FINISHED_ALL before handoff. This is not a claim that every historical launcher was rerun or that all model artifacts are in Git. Checkpoints, recordings, datasets, local environments and generated outputs are intentionally excluded by .gitignore.

## Useful entry points

- hybrid_launch.py and hybrid_budget.py for guarded development scheduling.
- feedback_pack_panel.py and feedback_package_report.py for package evaluation.
- hybrid_install.py for replacement and release feedback.
- feedback_unload_test.py for the experimental opening-load checks.
- generalist_report.py for saved-run reporting.
- HYBRID.md and G1.md for earlier design notes.
