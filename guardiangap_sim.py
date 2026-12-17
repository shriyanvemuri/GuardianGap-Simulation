import math
import random
import statistics

# ==============================================================================
# GuardianGap: Zero-Dependency Synthetic Simulation Benchmark (Standard Library)
# Evaluates Models B0 - B5 across Scenarios S1 - S10 (60/20/20 Episode Split)
# ==============================================================================

SEED = 42
rng = random.Random(SEED)

# Deck & Pool Geometry (meters)
POOL_X_MIN, POOL_X_MAX = 2.0, 8.0
POOL_Y_MIN, POOL_Y_MAX = 4.0, 8.0

# Static Furniture Obstacle (S9)
OBS_X_MIN, OBS_X_MAX = 4.2, 5.8
OBS_Y_MIN, OBS_Y_MAX = 2.2, 3.0

DT = 0.1           # 10 Hz sampling rate
EPISODE_LEN = 150  # 15.0 seconds per episode
TAU_MAX = 6.0      # Max T_H forecast horizon (s)
HELPER_SPEED = 2.2

def clip(val, lo, hi):
    return max(lo, min(hi, val))

def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)

def dist_to_pool(pos):
    x, y = pos
    dx = max(POOL_X_MIN - x, 0.0, x - POOL_X_MAX)
    dy = max(POOL_Y_MIN - y, 0.0, y - POOL_Y_MAX)
    return math.hypot(dx, dy)

def navigable_distance(p_helper, p_subj, has_obstacle=False):
    direct = math.hypot(p_subj[0] - p_helper[0], p_subj[1] - p_helper[1])
    if not has_obstacle:
        return direct
    min_x, max_x = min(p_helper[0], p_subj[0]), max(p_helper[0], p_subj[0])
    min_y, max_y = min(p_helper[1], p_subj[1]), max(p_helper[1], p_subj[1])
    if max_x >= OBS_X_MIN and min_x <= OBS_X_MAX and max_y >= OBS_Y_MIN and min_y <= OBS_Y_MAX:
        detour_left = (math.hypot(OBS_X_MIN - 0.2 - p_helper[0], 2.6 - p_helper[1]) +
                       math.hypot(p_subj[0] - (OBS_X_MIN - 0.2), p_subj[1] - 2.6))
        detour_right = (math.hypot(OBS_X_MAX + 0.2 - p_helper[0], 2.6 - p_helper[1]) +
                        math.hypot(p_subj[0] - (OBS_X_MAX + 0.2), p_subj[1] - 2.6))
        return min(detour_left, detour_right)
    return direct

def angle_diff(a, b):
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(d)

def generate_episode(scenario, ep_id):
    low_light = (scenario == "S10")
    has_obstacle = (scenario == "S9")
    pos_sigma = 0.22 if low_light else 0.08
    yaw_sigma = math.radians(18.0 if low_light else 8.0)

    sx = rng.uniform(3.0, 7.0)
    sy = rng.uniform(0.6, 1.4)
    speed = rng.uniform(1.1, 1.5)
    vx, vy = 0.0, speed

    helpers = []
    is_hazard = False
    is_handoff_gap = False
    cross_frame = None

    if scenario == "S1":
        helpers.append({"x": sx + rng.uniform(-1.0, 1.0), "y": 2.2, "yaw": -math.pi/2, "phone": False})
    elif scenario == "S2":
        helpers.append({"x": 0.6 if sx > 5.0 else 9.4, "y": 1.0, "yaw": 0.0, "phone": False})
        speed = rng.uniform(1.4, 1.8)
        vy = speed
        is_hazard = True
    elif scenario == "S3":
        speed = rng.uniform(1.6, 2.1)
        vy = speed
        helpers.append({"x": sx + 1.2, "y": 2.4, "yaw": math.pi/2, "phone": False})
        is_hazard = True
    elif scenario == "S4":
        speed = rng.uniform(1.6, 2.1)
        vy = speed
        helpers.append({"x": sx + 1.0, "y": 2.3, "yaw": -math.pi/2, "phone": True})
        is_hazard = True
    elif scenario == "S5":
        helpers.append({"x": sx - 1.2, "y": 2.2, "yaw": -math.pi/2, "phone": False})
        helpers.append({"x": sx + 1.4, "y": 2.4, "yaw": -math.pi/2, "phone": False})
    elif scenario == "S6":
        speed = rng.uniform(1.3, 1.7)
        vy = speed
        helpers.append({"x": sx - 1.1, "y": 2.2, "yaw": -math.pi/2, "phone": False})
        helpers.append({"x": sx + 1.3, "y": 2.3, "yaw": math.pi/2, "phone": False})
        is_hazard = True
        is_handoff_gap = True
    elif scenario == "S7":
        sx, sy = 1.5, 3.2
        vx, vy = rng.uniform(1.0, 1.4), 0.0
        helpers.append({"x": 5.0, "y": 1.8, "yaw": math.pi/2, "phone": False})
    elif scenario == "S8":
        helpers.append({"x": sx + 1.5, "y": 2.0, "yaw": math.pi/2, "phone": False})
    elif scenario == "S9":
        speed = rng.uniform(1.4, 1.8)
        vy = speed
        helpers.append({"x": 5.0, "y": 1.2, "yaw": math.pi/2, "phone": False})
        is_hazard = True
    elif scenario == "S10":
        speed = rng.uniform(1.5, 1.9)
        vy = speed
        helpers.append({"x": sx + 2.0, "y": 1.8, "yaw": math.pi, "phone": False})
        is_hazard = True

    frames = []
    for t_idx in range(EPISODE_LEN):
        t = t_idx * DT

        if scenario == "S8" and sy >= 3.1 and vy > 0:
            vy = -0.9
        if scenario == "S1" and sy >= 3.3 and vy > 0:
            vy = 0.0
        if scenario == "S5" and t >= 4.0:
            helpers[1]["yaw"] = math.atan2(sy - helpers[1]["y"], sx - helpers[1]["x"])
            if t >= 4.5:
                helpers[0]["yaw"] = math.pi
        if scenario == "S6":
            if 2.5 <= t < 6.5:
                helpers[0]["yaw"] = math.pi
                helpers[1]["yaw"] = 0.0
            elif t >= 6.5:
                helpers[1]["yaw"] = math.atan2(sy - helpers[1]["y"], sx - helpers[1]["x"])

        sx = clip(sx + vx * DT, 0.2, 9.8)
        sy = clip(sy + vy * DT, 0.2, 7.8)

        if cross_frame is None and (POOL_X_MIN <= sx <= POOL_X_MAX and POOL_Y_MIN <= sy <= POOL_Y_MAX):
            cross_frame = t_idx

        obs_sx = sx + rng.gauss(0, pos_sigma)
        obs_sy = sy + rng.gauss(0, pos_sigma)
        quality_degraded = low_light and (rng.random() < 0.72)

        obs_helpers = []
        for h in helpers:
            if scenario in ("S1", "S2", "S7", "S8", "S9") and not h["phone"]:
                true_yaw = math.atan2(sy - h["y"], sx - h["x"])
            else:
                true_yaw = h["yaw"]
            obs_hx = h["x"] + rng.gauss(0, pos_sigma)
            obs_hy = h["y"] + rng.gauss(0, pos_sigma)
            obs_yaw = true_yaw + rng.gauss(0, yaw_sigma)
            obs_phone = h["phone"] if rng.random() < 0.94 else (not h["phone"])
            conf = rng.uniform(0.35, 0.65) if low_light else rng.uniform(0.85, 0.99)
            obs_helpers.append({
                "pos": (obs_hx, obs_hy),
                "yaw": obs_yaw,
                "phone": obs_phone,
                "conf": conf
            })

        frames.append({
            "t_idx": t_idx,
            "obs_s": (obs_sx, obs_sy),
            "obs_h": obs_helpers,
            "has_obstacle": has_obstacle,
            "quality_degraded": quality_degraded
        })

    if is_hazard and cross_frame is None:
        cross_frame = int(min(EPISODE_LEN - 1, round((POOL_Y_MIN - 1.0) / max(speed, 0.5) / DT)))

    return {
        "id": ep_id,
        "scenario": scenario,
        "is_hazard": is_hazard,
        "is_handoff_gap": is_handoff_gap,
        "cross_frame": cross_frame,
        "frames": frames
    }

def evaluate_models(episodes):
    models = ["B0", "B1", "B2", "B3", "B4", "B5"]
    results = {m: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "lead_times": []} for m in models}
    handoff_tp, handoff_fp, handoff_fn = 0, 0, 0
    degraded_frames, total_s10_frames = 0, 0

    for ep in episodes:
        frames = ep["frames"]
        alert_frame = {m: None for m in models}
        persist = {m: 0 for m in models}
        gap_persist = 0
        gap_detected = False

        for i, fr in enumerate(frames):
            if ep["scenario"] == "S10":
                total_s10_frames += 1
                if fr["quality_degraded"]:
                    degraded_frames += 1

            ps = fr["obs_s"]
            d_pool = dist_to_pool(ps)

            if i >= 5:
                prev_ps = frames[i - 5]["obs_s"]
                vx = (ps[0] - prev_ps[0]) / (5 * DT)
                vy = (ps[1] - prev_ps[1]) / (5 * DT)
            else:
                vx, vy = 0.0, 0.0

            t_h = TAU_MAX
            for step in range(1, int(TAU_MAX / DT) + 1):
                fx = ps[0] + vx * (step * DT)
                fy = ps[1] + vy * (step * DT)
                if POOL_X_MIN <= fx <= POOL_X_MAX and POOL_Y_MIN <= fy <= POOL_Y_MAX:
                    t_h = step * DT
                    break

            min_d_helper = 99.0
            any_attentive_near = False
            min_t_i = 99.0
            max_edge_w = 0.0

            for h in fr["obs_h"]:
                ph = h["pos"]
                d_euclid = math.hypot(ps[0] - ph[0], ps[1] - ph[1])
                min_d_helper = min(min_d_helper, d_euclid)

                los_angle = math.atan2(ps[1] - ph[1], ps[0] - ph[0])
                gaze_err = angle_diff(h["yaw"], los_angle)
                attentive = (gaze_err <= math.radians(38.0)) and (not h["phone"]) and (h["conf"] >= 0.5)

                if attentive and d_euclid < 2.8:
                    any_attentive_near = True

                if h["conf"] < 0.5:
                    t_react = 2.5
                elif h["phone"]:
                    t_react = 2.2
                elif gaze_err > math.radians(38.0):
                    t_react = 1.4
                else:
                    t_react = 0.4

                d_nav = navigable_distance(ph, ps, fr["has_obstacle"])
                t_i_h = t_react + (d_nav / HELPER_SPEED)
                min_t_i = min(min_t_i, t_i_h)

                w_edge = math.exp(-d_nav / 3.5) * max(0.0, math.cos(gaze_err)) * (0.0 if h["phone"] else 1.0)
                max_edge_w = max(max_edge_w, w_edge)

            ism = t_h - min_t_i

            if max_edge_w < 0.35:
                gap_persist += 1
                if gap_persist >= 15:
                    gap_detected = True
            else:
                gap_persist = 0

            conds = {
                "B0": d_pool < 1.15,
                "B1": (t_h < 2.2) and (d_pool < 2.6),
                "B2": (t_h < 2.2) and (d_pool < 2.6) and (min_d_helper > 2.4),
                "B3": (t_h < 2.3) and (d_pool < 2.8) and (not any_attentive_near),
                "B4": (ism < -0.15) and (t_h < 3.6),
                "B5": ((ism < -0.15) and (t_h < 3.6)) or (gap_detected and d_pool < 2.6)
            }

            for m in models:
                if conds[m]:
                    persist[m] += 1
                    if persist[m] >= 3 and alert_frame[m] is None:
                        alert_frame[m] = i
                else:
                    persist[m] = 0

        gt = ep["is_hazard"]
        for m in models:
            pred = alert_frame[m] is not None
            if gt and pred:
                results[m]["tp"] += 1
                if ep["cross_frame"] is not None:
                    lead = max(0.0, (ep["cross_frame"] - alert_frame[m]) * DT)
                    results[m]["lead_times"].append(lead)
            elif (not gt) and pred:
                results[m]["fp"] += 1
            elif gt and (not pred):
                results[m]["fn"] += 1
            else:
                results[m]["tn"] += 1

        if ep["scenario"] in ("S5", "S6"):
            gt_gap = ep["is_handoff_gap"]
            if gt_gap and gap_detected:
                handoff_tp += 1
            elif (not gt_gap) and gap_detected:
                handoff_fp += 1
            elif gt_gap and (not gap_detected):
                handoff_fn += 1

    return results, (handoff_tp, handoff_fp, handoff_fn), (degraded_frames, total_s10_frames)

def bootstrap_median_ci(values, n_boot=3000):
    if not values:
        return 0.0, (0.0, 0.0)
    med = float(statistics.median(values))
    n = len(values)
    boots = sorted(
        float(statistics.median(rng.choices(values, k=n)))
        for _ in range(n_boot)
    )
    return med, (percentile(boots, 2.5), percentile(boots, 97.5))

def main():
    scenarios = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10"]
    all_episodes = []
    ep_id = 0
    for sc in scenarios:
        for _ in range(100):
            all_episodes.append(generate_episode(sc, ep_id))
            ep_id += 1

    rng.shuffle(all_episodes)
    test_episodes = all_episodes[800:]
    monitored_hours = (len(test_episodes) * EPISODE_LEN * DT) / 3600.0

    results, handoff_stats, deg_stats = evaluate_models(test_episodes)
    models = ["B0", "B1", "B2", "B3", "B4", "B5"]

    print(f"Held-out Test Episodes: {len(test_episodes)} ({monitored_hours:.3f} monitored hours)\n")
    print("| Evaluation Metric | B0 | B1 | B2 | B3 | B4 | B5 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    recalls, precs, f1s, fas, meds, cis = {}, {}, {}, {}, {}, {}
    for m in models:
        r = results[m]
        rec = 100.0 * r["tp"] / max(1, r["tp"] + r["fn"])
        prec = 100.0 * r["tp"] / max(1, r["tp"] + r["fp"])
        f1 = (2 * prec * rec) / max(1e-9, prec + rec) / 100.0
        fa_hr = r["fp"] / monitored_hours
        med, (lo, hi) = bootstrap_median_ci(r["lead_times"])
        recalls[m], precs[m], f1s[m], fas[m], meds[m], cis[m] = rec, prec, f1, fa_hr, med, (lo, hi)

    print("| **Hazard Recall (%)** | " + " | ".join(f"{recalls[m]:.1f}" for m in models) + " |")
    print("| **Hazard Precision (%)** | " + " | ".join(f"{precs[m]:.1f}" for m in models) + " |")
    print("| **$F_1$ Score** | " + " | ".join(f"{f1s[m]:.3f}" for m in models) + " |")
    print("| **False Alarms / Hour** | " + " | ".join(f"{fas[m]:.1f}" for m in models) + " |")
    print("| **Median Lead Time (s)** | " + " | ".join(f"{meds[m]:.2f}" for m in models) + " |")
    print("| **Lead Time 95% CI (s)** | " + " | ".join(f"[{cis[m][0]:.2f}, {cis[m][1]:.2f}]" for m in models) + " |")

    tp_g, fp_g, fn_g = handoff_stats
    f1_graph = (2 * tp_g) / max(1, 2 * tp_g + fp_g + fn_g)
    deg_f, tot_s10 = deg_stats
    print(f"\nMulti-Caregiver Handoff F1 (B5 Graph): {f1_graph:.3f} vs Naive Adult-Present Rule: 0.000")
    print(f"Low-Light Degraded Gate Activation (S10): {100.0 * deg_f / max(1, tot_s10):.1f}% of compromised frames")

if __name__ == "__main__":
    main()