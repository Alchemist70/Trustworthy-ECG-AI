# Acceptance Gate

No genuine baseline experiment may begin until all of the following pass:

1. PTB-XL 1.0.3 metadata and the complete 100 Hz waveform directory required by
   the configured baseline are present. The 500 Hz directory is optional for
   this 100 Hz-only experiment and was intentionally not acquired.
2. Dataset and metadata validation return no errors.
3. All 10 official folds are present.
4. Training, calibration, and test partitions contain disjoint `patient_id`
   values.
5. A saved split manifest has been independently rechecked.
6. The 12-lead names and order match I, II, III, AVR, AVL, AVF, V1-V6.
7. 100 Hz recordings have shape `(1000, 12)` and reported frequency 100 Hz.
8. If a separate 500 Hz experiment is approved, its recordings must have shape
   `(5000, 12)` and reported frequency 500 Hz.
9. No waveform contains NaN or infinite values.
10. Training-only lead standardization parameters are computed and saved.
11. The synthetic smoke test passes and creates an independent output record.
12. Unit tests pass.

The test fold remains sealed until these checks pass and the protocol is frozen.
