# Generic Manifold & Topology Workflow Configs

These JSON files drive `versorc_math.workflows.run_study` and the standalone CLI `examples/run_manifold_study.py`.

| Config File | Workflow Name | Status | Expected Input |
| :--- | :--- | :--- | :--- |
| `preconditioning_dirac.json` | `distribution_preconditioning` | Runnable out of the box | Built-in synthetic Dirac vectors (`dim=768`) |
| `series_regime_example.json` | `series_regime_analysis` | Template | CSV file with numeric column (`"column": "value"`) |
| `field_topology_example.json` | `field_topology_analysis` | Template | NPZ with `fields_mrc (M, R, C)` float64 stack and optional baseline/reference/mask arrays |
| `representation_geometry_example.json` | `representation_geometry` | Template | NPZ with `embeddings_lnd (L, N, D)` float32 tensor and optional `labels_n (N,)` int64 labels |

Inspect the exact required schema for any workflow without preparing input files:

```bash
python examples/run_manifold_study.py --dump-schema field_topology_analysis
python examples/run_manifold_study.py examples/study_configs/preconditioning_dirac.json --out report.json
```

For the three template configs, copy the JSON file, point `"input.path"` to your local CSV or NPZ dataset, and adjust keys or `"options.backend"` (`"cpu"`, `"auto"`, `"vulkan"`, or `"cuda"`).
