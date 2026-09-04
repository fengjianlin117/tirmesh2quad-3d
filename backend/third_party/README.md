# Third-party dependencies

The backend requires libigl, CoMISo, libQEx, Eigen, OpenMesh, BLAS and LAPACK. These dependencies are not copied into this repository.

Set the dependency root and build both native executables:

```bash
export MIQ_BACKEND_ROOT=/path/to/backend_validation_linux
bash scripts/build_miq_qex_backend.sh
```

The build produces:

- `src/backend/full_miq/run_miq_from_field_full`
- `src/backend/full_miq/run_qex_from_miq`

Use the single public wrapper documented in [`../README.md`](../README.md):

```bash
bash scripts/run_backend.sh \
  --mesh input.obj --pd1 PD1.txt --pd2 PD2.txt \
  --out output --gsize <model-adaptive-gsize> \
  [--edges selected_structural_edges.txt]
```
