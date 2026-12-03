# Vivi VDML Training Lab v0.3 — Clean-start release candidate

## What this release is

A v0.3.0 Colab runtime-repair and clean-start release that retains the v0.2 Vivi-proportion simulator and recurrent-PPO workflow, adds a fail-closed seven-step notebook controller and verifies a coherent Python 3.13/NumPy 2 runtime before training.

**This ZIP is a source/training starter pack, not a completed training RunBundle.** No v0.3 Colab dependency gate or training has been executed by creating this release. `DEPENDENCY_TEST_REPORT_NOT_RUN.json` is an explicit placeholder, not a passing report. The two latest dependency attempts are recorded as user-reported failures; neither is represented as a successful run.

## Historical and clean-start boundaries

- `Vivi_VDML_TrainingLab_v0.2_RunBundle.zip` remains a separate historical reference and is not modified or included as a v0.3 checkpoint.
- v0.3 starts a fresh recurrent-PPO policy. It does not load v0.2 weights, optimizer state, curriculum state or fingerprint.
- A future warm-start comparison must be a separate, explicitly named experiment with its own architecture/observation/action compatibility proof. No warm-start is silently performed here.
- The two recent failed attempts are represented in `PRIOR_FAILURE_PROVENANCE.json`. Their raw per-attempt logs were not supplied with this build, so the file does not guess which signature occurred in which attempt. The v0.3 clean-start run, control-state and auto-checkpoint paths are separate (`clean_start` namespace); pre-existing `/content` artefacts are never removed or overwritten by default.

## Runbook: seven notebook pipeline steps

0. **Colab runtime selection** — choose Runtime Version 2026.10 (Python 3.13.18 reference) and a GPU accelerator; Step 1 records the actual Python patch version and device.
1. **Runtime baseline and provenance** — record actual Python version, current installed package metadata, pre-import state and the two reported failed attempts. Upload and extract this matching starter pack.
2. **Install** — install pinned VDML requirements before importing affected packages. PyTorch is not reinstalled; its installed version is checked against SB3's minimum.
3. **Restart gate** — explicitly restart Colab after package installation and prove the new Python kernel identity differs from the installer kernel.
4. **Post-restart dependency proof** — run imports, NumPy/Torch C-extension interoperability, MuJoCo, Gymnasium, SB3-Contrib, TensorBoard writer/event-reader tests, optional SciPy tests if present, and full `pip check`. `tensorboard.compat.notf` is an optional internal marker; its absence alone is not a failure. A failed actual compatibility or writer/reader test blocks Steps 5–7.
5. **Source and simulator gates** — validate the actual Vivi VRM, test source modules, compile the provisional MJCF, check the 12 joints/actuators, verify commands cause real MuJoCo joint motion, and instantiate/predict once with RecurrentPPO without performing training.
6. **Clean-start training** — run the adaptive curriculum with a new policy. The developmental skills are separate from notebook steps: S0 → S1 → S2 → S3 → S4 → S5 → S6. Every skill depends on the immediately preceding mastered skill. A blocked skill stops later skills.
7. **Evidence sealing** — archive the dependency report, failure provenance, configuration/fingerprint, simulator reports, checkpoints, per-stage evaluations, holdout and ESM records, pipeline status and SHA-256 manifest. Step 7 cannot run unless Steps 1–5 passed and Step 6 was attempted.

Step 7 is the evidence-sealing step, not a permission to start more training. If Step 6 completes with a blocked developmental skill, the RunBundle records that truthful blocked state. If Step 6 raises, Step 7 may seal whatever partial evidence exists. If Step 3 or another preflight step fails, Step 7 is blocked.

## Dependency choices

See `DEPENDENCY_DECISION_v0.3.md` and `requirements-colab-v0.3.txt`. In brief: Colab Runtime Version 2026.10 (Python 3.13.18 reference) with NumPy 2.1.3, MuJoCo 3.3.7, Gymnasium 1.2.0, SB3/SB3-Contrib 2.9.2 and TensorBoard 2.21.0. The installed Colab Torch build is preserved and must be >=2.8. JAX, OpenCV and SciPy are not installed as VDML dependencies.

## Body and learning limits retained from v0.2

The simulator is a provisional Vivi-proportion upper body (fixed torso, 2-DoF neck, two 5-DoF arms). Arm segment lengths are measured from the supplied original VRM; masses, inertias, joint axes, limits, damping and actuator settings remain engineering assumptions. The current policy uses egocentric geometric/proprioceptive values, not rendered pixel vision. It does not validate legs, walking, whole-body balance, Quest 3, hardware transfer, sim-to-real or subjective consciousness.

## Output

The executed notebook creates `Vivi_VDML_TrainingLab_v0.3_CleanStart_RunBundle.zip`. That is the actual run evidence artifact and should be uploaded for independent verification. A successful install or import test alone does not count as a trained milestone.
