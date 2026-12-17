# GuardianGap-Simulation

Zero-dependency Python simulation benchmark for **GuardianGap**: evaluating the **Intervention Safety Margin (ISM)** and **Supervision Continuity Graph ($G_t$)** for pre-drowning risk detection in a residential pool digital twin.

Accompanying code for:
> Shriyan Vemuri, *"GuardianGap – Relational-based Pre-drowning Risk Detection and Caregiver Intervention Time Prediction"* (submitted to the *American Journal of Student Research*).

## Overview
- **Environment:** 2D metric digital-twin pool deck (10.0 m × 8.0 m deck; 6.0 m × 4.0 m water region) tracked at 10 Hz with synthetic localization, head-pose, distraction, and low-visibility noise.
- **Dataset:** $N = 1,000$ independent 15.0 s episodes across 10 standardized scenarios (`S1`–`S10`), split into calibration (600), validation (200), and held-out test (200; 0.833 hours monitored).
- **Models Evaluated:** `B0` (static geofence), `B1` (child trajectory), `B2` (+proximity), `B3` (+attention), `B4` (Intervention Safety Margin), and `B5` (full GuardianGap with Supervision Continuity Graph).

## Key Held-Out Test Results (`n = 200` episodes)
| Metric | B0 | B1 | B2 | B3 | B4 (ISM) | B5 (Full Graph) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Recall (%) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Precision (%) | 57.5 | 63.9 | 83.9 | 83.9 | 66.1 | 59.3 |
| F1 Score | 0.730 | 0.780 | 0.913 | 0.913 | 0.796 | 0.744 |
| False Alarms / Hour | 102.0 | 78.0 | 26.4 | 26.4 | 70.8 | 94.8 |
| Median Pre-Entry Lead Time (s) | 0.50 | 1.10 | 0.00 | 0.90 | 1.00 | 1.00 |

- Multi-helper handover gap detection (`S5` vs. `S6`): `F1 = 0.703` (vs. `0.000` for an adult-present baseline).
- Low-visibility `MONITORING DEGRADED` gate (`S10`): triggered on `72.3%` of degraded frames.

## Requirements & Usage
Requires Python 3.x (zero external dependencies).

```bash
git clone [https://github.com/shriyanvemuri/GuardianGap-Simulation.git](https://github.com/shriyanvemuri/GuardianGap-Simulation.git)
cd GuardianGap-Simulation
python run_simulation.py  # replace with your actual entry-point script
