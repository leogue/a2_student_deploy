# A2 LiDAR student — final model `a2_student_ft6_6700`

One recurrent policy (2× Hesai JT128 → voxel grids → 2D CNN + LSTM 2×256, 2.46 M params) that replaces the
five experts (walk, crawl, climb, rubble, gap) using only proprioception and the two LiDARs.
Design, training history and sim-to-real notes: `docs/student.md`; deployment risks and day-1 checklist:
the sim2real audit section there.

- `a2_student_ft6_6700.pt`: weights only (`model`, `num_proprio`=49, `num_aux`, `groups`, `log_std`, `iter`).
  Load with `romulus_adopt_ai.student.policy.StudentPolicy(num_proprio, num_aux=num_aux)`.
- `a2_student_ft6_6700.onnx`: inputs `proprio` [1, 49] f32, `voxels` [1, 6880] uint8 (bit-packed grid from
  `romulus_adopt_ai.student.deploy`), `h`, `c` [2, 1, 256]; outputs `actions` [1, 12], `h_out`, `c_out`.
  Matches torch to 1.7e-6 over 3 LSTM steps (onnxruntime). ~1 ms per step on one CPU core.

## Training lineage
DAgger distillation v2 → v3 → PPO fine-tunes ft1 … ft6 (`scripts/student/finetune.py`). ft6 = ft5/5400 +
`--bc-nll --bc-floor crawl=0.05`, with mixed / variety / nature / stair-runs / trench-runs courses, doors,
walls, shallow pits, crawl gates, rubble platforms, crouch reward, dynamics randomization and JT128 scan
pattern randomization (10/20 Hz, product-page vs manual channel table).

## Evaluation (GPU, 2026-12-02; success %, L3 / L6)
Held-out suite (`scripts/student/eval_holdout.py`, terrains never used in training, n = 24–96 per cell):

| family | ft3s/3800 | ft6/6700 (final) |
|---|---|---|
| stairs | 81 / 84 | 97 / 78 |
| curbs | 100 / 91 | 94 / 78 |
| ramp_step | 96 / 83 | 92 / 79 |
| pipes | 88 / 67 | 88 / 62 |
| pallets | 81 / 56 | 60 / 62 |
| cobbles_roots | 100 / 100 | 100 / 98 |
| room | 97 / 97 | 100 / 100 |
| under_furniture | 82 / 71 | 84 / 90 |
| ditch | 78 / 17 | 94 / 88 |
| dock (3 skills) | 54 / 75 | 42 / 67 |
| construction (3 skills) | 42 / 12 | 71 / 17 |
| **mean** | **75.1** | **79.1** |

Own training terrains (`scripts/student/eval_student.py`, 128 robots): walk 98 / 94, crawl 100 / 100,
climb 94 / 83, rubble 97 / 91, gap 92 / 91 (mean 93.9). Weakest points: climb L6 (ft3s/3800: 93),
pallets, pipes, multi-skill courses.
