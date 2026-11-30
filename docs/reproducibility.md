# Reproducibility

Use Python 3.10 and the `.venv` environment. Set `PYTHONHASHSEED` and seed NumPy,
PyTorch, and Python random generators through `seed_everything`. Deterministic
mode should be enabled for each run and CUDA settings recorded. Test-fold 10
must not be inspected until the analysis plan is frozen.
