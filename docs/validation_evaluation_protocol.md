# Validation-Only Trustworthiness Evaluation

## Scope and separation

This protocol evaluates only PTB-XL 1.0.3 official fold 9 with the frozen
Conv1D baseline selected using folds 1-8 for fitting and fold 9 for model
selection. The evaluation CLI accepts only `--partition validation`; it has no
test-partition execution mode. No fold-10 predictions or metrics are generated
by this workflow.

The test fold is not strictly untouched historically: prior all-fold dataset
inspection calculated label prevalence, recorded test-fold ECG IDs in a split
manifest, and checksum-validated waveform files. The audit report
`runs/trustworthiness_eval_20261123T131000Z/baseline_audit.json` documents that
prior metadata/file-integrity access and records that no model score or test
performance artifact was found. New analyses must not read fold-10 targets,
waveforms, or model outputs.

## Fixed model and input

- Checkpoint: baseline `checkpoint_best.pt`; SHA-256 is recorded in the audit
  and evaluation metadata.
- Input: official PTB-XL v1.0.3 `filename_lr`, 100 Hz, 12 leads, 1,000 samples,
  mV, in the release lead order.
- Labels: NORM, MI, STTC, CD, HYP; 50% SCP-likelihood threshold.
- Normalization: frozen per-lead statistics fit on training folds 1-8 only.
- Predictions: sigmoid scores from the frozen baseline; no retraining.

## Validation analyses

1. Reproduce fold-9 predictions and compare them to the baseline's saved
   validation predictions.
2. Compare uncalibrated scores, shared temperature scaling, per-label
   temperature scaling, and per-label regularized Platt scaling using
   five-fold `GroupKFold` cross-validation grouped by `patient_id` within fold
   9. Select by the lowest unweighted macro binary log loss; exact ties prefer
   uncalibrated scores, then shared temperature, per-label temperature, and
   Platt scaling. Report the out-of-fold estimates. Refit the selected method
   on all fold-9 records only to save candidate parameters for a future,
   separately approved test evaluation. Do not describe the refit metrics as
   independent. The same OOF results are used to choose the reported winner,
   so the winning score is subject to method-selection optimism. The frozen
   checkpoint/epoch was selected using fold-9 AUROC, making this calibration
   CV conditional on a model already selected using the same fold. It is not
   an independent, selection-adjusted calibration estimate. The original OOF
   CSV has no fold column; reconstruct membership from deterministic
   patient-grouped splitting and saved fold parameters, or rerun with the
   evaluator version that emits `calibration_cv_fold`.
3. Report per-label and macro AUROC, average precision, Brier score, threshold
   metrics, calibration metrics, confusion counts, and 15-bin equal-width ECE.
4. Select per-label F1 thresholds on fold 9, breaking ties with the highest
   threshold. These are exploratory resubstitution estimates, not clinical
   thresholds. Keep the fixed 0.50 results as reference.
5. Rank records by the mean normalized binary entropy across five sigmoid
   outputs and report Hamming/exact-match error risk at 25%, 50%, 75%, and
   100% coverage. This is output ambiguity, not epistemic uncertainty or
   out-of-distribution detection.
6. Evaluate prespecified synthetic perturbations on raw mV signals before
   training-only normalization:
   - baseline wander: 0.33 Hz, 0.05 and 0.10 mV;
   - zero-mean Gaussian noise: sigma 0.01 and 0.05 mV;
   - 50 Hz cosine interference at 0.01 and 0.03 mV, phase zero (noting 50 Hz
     is the 100 Hz sampling Nyquist frequency);
   - amplitude gains 0.9 and 1.1.
   Record paired patient-cluster bootstrap differences. These controlled
   signals are not evidence of real-device or external-site robustness.
   The existing Gaussian conditions use one seeded noise realization each;
   patient bootstrap intervals condition on those realizations and do not
   include variation across noise seeds. Baseline wander and the Nyquist tone
   are applied identically and in phase across all leads and recordings; these
   simple transformations are not realistic channel-specific acquisition
   models.
7. Describe age groups using ages 0-120 years; treat age 300 as a sentinel.
   Report sex codes as supplied without interpreting their meanings. Flag
   groups with fewer than 50 patients. Subgroup comparisons are exploratory
   and do not support fairness claims.
8. Export per-label false positives/negatives, high-confidence errors,
   frequent multilabel combinations, and largest score shifts. Use ECG IDs,
   not patient identifiers, in record-level output.
9. Report 95% percentile intervals from 2,000 patient-cluster bootstrap
   replicates, with paired 500-replicate comparisons for perturbations and
   deterministic seeds. Resample all recordings of a sampled patient together;
   report undefined-label occurrences and valid replicate counts.

The current evaluation does not report calibration intercept/slope,
sample-averaged AP, micro-Brier, selective AUROC/Brier, or area-under-risk-
coverage. These are prespecified or candidate endpoints in the broader study
protocol but are not computed by this validation workflow; do not imply they
were measured. Exploratory analyses are descriptive; no FDR-adjusted
confirmatory inference is reported.

## Future test-evaluation gate

Fold 10 must not be used by this workflow. A future test evaluation requires
explicit user approval and a written, frozen plan that identifies:

- checkpoint and configuration SHA-256 values;
- the full-fold-9 calibration method and fitted parameters saved in
  `calibration_parameters.json`;
- per-label fold-9 F1 thresholds and fixed 0.50 reference;
- metrics, perturbation definitions, subgroup/error summaries, bootstrap
  method, seeds, and software versions;
- the code revision and worktree state.

After test outcomes are observed, do not tune the model, calibration, threshold,
perturbation definitions, or reporting criteria on fold 10. Any further
development requires a new independent evaluation dataset.
