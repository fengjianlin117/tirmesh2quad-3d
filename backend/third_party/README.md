# Third Party Tools

The following tools are required but not included in this repository:

1. run_miq_from_field_full - compiled C++ binary in /mnt/d/trimesh2quad_backend_validation_linux/tools/
2. run_qex_from_miq - compiled C++ binary in same location
3. libigl - header-only library
4. libQEx - quad extraction library
5. CoMISo - solver library

Source code for the tools is at:
/mnt/d/trimesh2quad_backend_validation_linux/tools/

## Backend (direction field -> quad mesh)

The MIQ/QEx backend turns a per-face direction field (`PD1.txt` / `PD2.txt`,
one `face_id x y z` line per triangle) into a quad mesh.

Build the backend from source:

```bash
bash scripts/build_miq_qex_backend.sh
```

Run it in one shot:

```bash
bash scripts/run_miq_qex_backend.sh input.obj PD1.txt PD2.txt out_dir gsize \
    [mode=3] [feature_angle_deg=41] [miq_iter=0] [direct_round=0] \
    [planarize=0] [planarize_threshold=0.02] [planarize_iter=50]
```

默认 `mode=3` 会把尖锐特征边作为 MIQ hard feature，适合 3D 折痕网格。
3D 质量报告使用：

```bash
python3 src/eval/evaluate_3d.py input.obj out_dir/quad.obj report.json
```

The generated executables are:

- `src/backend/full_miq/run_miq_from_field_full`
- `src/backend/full_miq/run_qex_from_miq`
