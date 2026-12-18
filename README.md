# zalign-unseen-eval

Independent unseen-scroll evaluation and competing-second-peak confidence damping (`v2_damp` / `spatial_both_v2` / `D6_v2`) for [`zuhairhalawa/zalign`](https://github.com/zuhairhalawa/zalign) on `scrollprize/ink_9um` checkpoints.

> **Note:** Contains Python scripts and pure-numeric JSON metric tables only — zero CT volumes, scroll images, or model weights.

---

## Competing Second-Peak Damping (`second_peak_damping.py`)

In multi-wrap regions where a neighbouring papyrus sheet sits close in Z, `zalign`'s peak tracker can jump between adjacent wraps. [`second_peak_damping.py`](./second_peak_damping.py) leaves `zalign`'s two-pass peak positions (`f1`, `f2`, `local_shift`, `conf`) **100% unchanged**, and inspects pass-2 smoothed block profiles `sprof` around the chosen integer peak `k_best`:

1. Compute local window prominence (`±6` raw `2.4 µm` layers) for every strict local maximum in `sprof`.
2. Search within `±14` raw layers (`±33.6 µm`) of `k_best`, **excluding `|z - k_best| < 5` (`< 12 µm`)** so shoulders/sub-peaks of the *same* papyrus sheet are ignored.
3. Take the strongest remaining peak prominence `prom_2nd`, compute wrap-ambiguity `ambig = clip(prom_2nd / max(prom_1st, 1e-3), 0, 1)`, and damp single-sheet confidence:
   ```python
   sconf = conf * (1.0 - 0.85 * ambig)
   ```
4. Apply either at input preparation (`v2_damp`: `shift_damped = local_shift * sconf`) or at prediction blending (`spatial_both_blend`: `(1 - alpha) * pred_official + alpha * pred_damped` with `alpha = 0.5 * sconf * clip(|local_shift| / 3.0, 0, 1)`).

---

## 1. Unseen 2.4 µm Segments (`6.68M` px across 3 Unseen Scrolls)

Evaluated on 5 unseen segments (`PHerc. 0009B` `ag487`, `PHerc. 0500P2` `seg -1`, `PHerc. 0841` `ag144`, `ag174`, `w00`) across `seed42`/`seed43` `50k` & `75k` checkpoints (`20` pairs total, `results/results_new_segments.json`):

| Arm | Mean ΔAUC vs `official` | Wins | Worst ΔAUC | Notes |
| --- | ---: | ---: | ---: | --- |
| `zalign` (solo) | `+0.0021` | `13/20` | `-0.0229` | `0009B s42·75k` hurts solo |
| `both` (`0.5*(official+zalign)`) | `+0.0052` | `18/20` | `-0.0083` | Safe default blend |
| `D6` (on `75k`, `10` pairs) | `+0.0118` | `9/10` | — | Beats `D3o` control on `9/10` (`+0.0042`) |

**Direction-locking rule:** `zalign` preserves layer order, so pick depth direction (`forward` vs `reverse`) once on `official` using PR #1867's separation score and reuse that same direction for `zalign`.

---

## 2. Strict Tuning vs. Frozen Test Split (`zalign v2` Study)

Constants (`min_sep=5`, `neighbor_win=14`, `0.85`) were locked on a 3-segment **Tuning Split** (`0814-46527`, `0139-w016`, `0841-ag144`; `32` pairs) before a single run on the 5-segment **Frozen Test Split** (`1667-w029`, `0009B-ag487`, `0500P2-seg1`, `0841-ag174`, `0841-w00`; `30` pairs; `results/results_stage_b_v2.json`, `results/v2_preregistered_choice.json`):

- **Single-pass input (`v2_damp` vs `zalign v1` on Frozen Test):** cuts worst-case single-pass loss roughly in half (`-0.0325` → `-0.0175`).
- **Prediction blend (`spatial_both_v2` vs `both_v1` on Frozen Test):** `23/30` wins, `+0.0015` mean ΔAUC (vs `+0.0031` for `both_v1`), cutting worst-case loss by `3×` (`-0.0119` → `-0.0039`).
- **6-input depth ensemble (`D6_v2` vs `D6_v1` on Frozen Test `75k`, `10` pairs):** `10/10` wins (`+0.0079` mean, min `+0.0003`) vs `8/10` (min `-0.0048`) for `D6_v1`.

---

## 3. Native `8.64 µm` `PHerc. 1447` (`w058` & `w060`, `7.09M` px)

Tested `ink_9um` checkpoints (`~0.756` AUC on `w058`, `~0.646` on `w060` vs `v8-in` 2D reference at `0.8623` / `0.8100`; `results/results_stage_c_1447.json`):
- `both` in `reverse` improved `7/8` pairs, and Catmull-Rom `cubic` resampling beat `linear` on `5/8` (`4/4` on `w060`).
- Running PR #1867's `sep()` direction selector independently *after* resampling caused a direction flip on `w060 seed42`, confirming direction must be locked on `official`.

---

## Repository Layout

- [`second_peak_damping.py`](./second_peak_damping.py) — standalone NumPy/SciPy implementation of `_all_peaks_prom`, `estimate_damped_field`, and `spatial_both_blend`.
- [`scripts/`](./scripts/) — evaluation, resampling, scoring, and native-9µm scripts (reads workspace paths from `ZALIGN_LAB_ROOT`, defaulting to `./lab_workspace`).
- [`results/`](./results/) — JSON outputs from all runs above.
- [`LICENSE`](./LICENSE) — MIT License.
