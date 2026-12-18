"""
Kick detector
-------------
Trains a machine-learning model to spot a well kick from surface sensors only
(flow in, flow out, pit volume, ROP, standpipe pressure), the same signals a
driller sees. Bottomhole and pore pressure are NOT given to the model.

How it works
1. Simulate many different wells (scenarios): different kick sizes, kick times,
   sensor noise, and some wells with NO kick at all (including harmless
   drilling breaks, so a jump in ROP alone isn't enough to raise an alarm).
2. Turn the raw sensors into trend features that only look at the past
   (e.g. "how much did the pit gain in the last 60 seconds?").
3. Train on some wells, test on wells the model has never seen.
4. Compare against a standard rig alarm: pit gain over 1 m3 (about 6 bbl).

Run from the project folder:
    python SRC/kick_detector.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report

G = 9.81
MUD_DENSITY = 1200.0
INFLUX_DENSITY = 300.0
ANNULUS_AREA = 0.0300
ANNULAR_FRICTION = 0.6e6
BASE_SPP = 18.0e6
DURATION = 3600            # seconds per well
PIT_ALARM_M3 = 1.0         # conventional pit-gain alarm threshold
ALARM_HOLD_S = 20          # model must agree for this many seconds in a row
N_WELLS = 300
TEST_FRACTION = 0.3
SEED = 7

SENSORS = ["rop_m_per_h", "flow_in_m3_per_min", "flow_out_m3_per_min",
           "pit_gain_m3", "standpipe_pressure_MPa"]


# ---------------------------------------------------------------------------
# 1. Simulate one well
# ---------------------------------------------------------------------------
def simulate_well(rng: np.random.Generator, has_kick: bool) -> pd.DataFrame:
    onset = rng.uniform(15, 45) * 60                 # when the bit enters the zone, s
    underbalance = rng.uniform(0.3, 2.0) * 1e6       # how strong the kick is, Pa
    pi = rng.uniform(0.8, 3.0) * 1e-9                # how easily the rock flows
    flow_in = rng.uniform(0.030, 0.045)              # pump rate, m3/s
    rop_normal = rng.uniform(10, 20) / 3600
    drilling_break = rng.random() < (0.7 if has_kick else 0.5)
    rop_zone = rop_normal * (rng.uniform(2.0, 3.0) if drilling_break else 1.0)
    noise = rng.uniform(0.7, 1.5)                    # sensor quality varies by rig

    depth = 2900.0
    influx_volume = 0.0
    pore_zone = None
    rows = []

    for t in range(DURATION):
        in_zone = t >= onset
        depth += (rop_zone if in_zone else rop_normal)

        influx_height = influx_volume / ANNULUS_AREA
        lighten = (MUD_DENSITY - INFLUX_DENSITY) * G * influx_height
        bhp = MUD_DENSITY * G * depth - lighten + ANNULAR_FRICTION

        if in_zone and has_kick and pore_zone is None:
            pore_zone = bhp + underbalance
        influx_rate = 0.0
        if pore_zone is not None and pore_zone > bhp:
            influx_rate = pi * (pore_zone - bhp)
        influx_volume += influx_rate

        rows.append((t, (rop_zone if in_zone else rop_normal) * 3600,
                     flow_in * 60, (flow_in + influx_rate) * 60,
                     influx_volume, (BASE_SPP - lighten) / 1e6, influx_volume))

    df = pd.DataFrame(rows, columns=["time_s"] + SENSORS + ["true_influx_m3"])
    influx_rate = np.diff(df["true_influx_m3"].values, prepend=0.0)   # m3/s

    # --- Real-rig nuisances that cause false alarms ---
    # Pump rate changes: flow out follows flow in with a lag, and the
    # mismatch moves mud into or out of the pits for a while.
    pump = np.full(DURATION, flow_in)
    for _ in range(rng.integers(0, 3)):
        t0 = int(rng.uniform(5, 55) * 60)
        pump[t0:] *= rng.uniform(0.75, 1.25)
    tau = rng.uniform(20, 60)
    returns = np.empty(DURATION)
    returns[0] = pump[0]
    for t in range(1, DURATION):
        returns[t] = returns[t - 1] + (pump[t] - returns[t - 1]) / tau
    flow_out = returns + influx_rate
    pit = np.cumsum(flow_out - pump)
    # Mud transfers: the derrickman adds or removes mud from the active pit
    if rng.random() < 0.35:
        t0 = int(rng.uniform(5, 50) * 60)
        dur = int(rng.uniform(120, 300))
        vol = rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)
        ramp = np.clip((np.arange(DURATION) - t0) / dur, 0, 1)
        pit = pit + vol * ramp

    df["flow_in_m3_per_min"] = pump * 60
    df["flow_out_m3_per_min"] = flow_out * 60
    df["pit_gain_m3"] = pit

    sd = {"rop_m_per_h": 1.5, "flow_in_m3_per_min": 0.03,
          "flow_out_m3_per_min": 0.10, "pit_gain_m3": 0.02,
          "standpipe_pressure_MPa": 0.05}
    for col, s in sd.items():
        df[col] += rng.normal(0, s * noise, len(df))

    # Label: kick in progress once 20 litres or more have flowed in
    df["kick"] = (df["true_influx_m3"] > 0.02).astype(int)
    df["has_kick"] = int(has_kick)
    df["influx_start_s"] = onset if has_kick else np.nan
    return df


# ---------------------------------------------------------------------------
# 2. Features (past-only, so the model could run live on a rig)
# ---------------------------------------------------------------------------
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    delta_flow = df["flow_out_m3_per_min"] - df["flow_in_m3_per_min"]
    for w in (30, 60, 120):
        f[f"delta_flow_mean_{w}s"] = delta_flow.rolling(w, min_periods=1).mean()
    f["delta_flow_mean_300s"] = delta_flow.rolling(300, min_periods=1).mean()
    for w in (60, 120, 300):
        # Pump changes cause temporary flow and pit swings; tell the model about them
        f[f"pump_change_{w}s"] = (df["flow_in_m3_per_min"].rolling(30, min_periods=1).mean()
                                  .diff(w).fillna(0))
        f[f"pit_change_{w}s"] = df["pit_gain_m3"].diff(w).fillna(0)
        f[f"spp_change_{w}s"] = df["standpipe_pressure_MPa"].diff(w).fillna(0)
    rop_now = df["rop_m_per_h"].rolling(30, min_periods=1).mean()
    rop_before = df["rop_m_per_h"].rolling(600, min_periods=1).mean().shift(60).bfill()
    f["rop_ratio"] = rop_now / rop_before
    f["pit_gain_now"] = df["pit_gain_m3"].rolling(10, min_periods=1).mean()
    return f


# ---------------------------------------------------------------------------
# 3. Alarms
# ---------------------------------------------------------------------------
def first_alarm(flags: np.ndarray, hold: int = ALARM_HOLD_S) -> float:
    run = 0
    for i, v in enumerate(flags):
        run = run + 1 if v else 0
        if run >= hold:
            return float(i)
    return np.nan


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = next((p for p in (root / "Data", root / "data") if p.exists()), root / "data")
    data_dir.mkdir(exist_ok=True)

    rng = np.random.default_rng(SEED)
    print(f"Simulating {N_WELLS} wells...")
    wells = [simulate_well(rng, has_kick=rng.random() < 0.65) for _ in range(N_WELLS)]

    ids = rng.permutation(N_WELLS)
    n_test = int(N_WELLS * TEST_FRACTION)
    test_ids, train_ids = set(ids[:n_test]), set(ids[n_test:])

    X_train = pd.concat([make_features(wells[i]).iloc[::5] for i in train_ids])
    y_train = pd.concat([wells[i]["kick"].iloc[::5] for i in train_ids])

    print("Training model...")
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=SEED)
    model.fit(X_train, y_train)

    # ---- Evaluate on unseen wells ----
    results, all_true, all_pred = [], [], []
    for i in sorted(test_ids):
        w = wells[i]
        feats = make_features(w)
        prob = model.predict_proba(feats)[:, 1]
        w["model_prob"] = prob
        all_true.append(w["kick"].values)
        all_pred.append((prob > 0.5).astype(int))

        model_t = first_alarm(prob > 0.5)
        pit_t = first_alarm(w["pit_gain_m3"].values > PIT_ALARM_M3)
        start = w["influx_start_s"].iloc[0]

        def influx_at(t):
            return np.nan if np.isnan(t) else w["true_influx_m3"].iloc[int(t)]

        results.append({
            "well": i, "has_kick": w["has_kick"].iloc[0], "influx_start_s": start,
            "model_alarm_s": model_t, "pit_alarm_s": pit_t,
            "model_delay_s": model_t - start, "pit_delay_s": pit_t - start,
            "model_influx_m3": influx_at(model_t), "pit_influx_m3": influx_at(pit_t),
        })

    res = pd.DataFrame(results)
    res.to_csv(data_dir / "detection_results.csv", index=False)

    kicks = res[res["has_kick"] == 1]
    calm = res[res["has_kick"] == 0]
    # A model alarm before the influx started counts as a false alarm
    early = kicks["model_delay_s"] < 0
    caught_model = kicks["model_alarm_s"].notna() & ~early
    caught_pit = kicks["pit_alarm_s"].notna()

    print("\nPer-second classification on unseen wells:")
    print(classification_report(np.concatenate(all_true), np.concatenate(all_pred),
                                target_names=["normal", "kick"], digits=3))

    summary = {
        "Kicks in test set": len(kicks),
        "Caught by model": f"{caught_model.sum()} / {len(kicks)}",
        "Caught by pit alarm (1 m3)": f"{caught_pit.sum()} / {len(kicks)}",
        "Median model delay (s)": round(kicks.loc[caught_model, "model_delay_s"].median(), 0),
        "Median pit-alarm delay (s)": round(kicks.loc[caught_pit, "pit_delay_s"].median(), 0),
        "Median influx at model alarm (m3)": round(kicks.loc[caught_model, "model_influx_m3"].median(), 3),
        "Median influx at pit alarm (m3)": round(kicks.loc[caught_pit, "pit_influx_m3"].median(), 3),
        "Model false alarms, no-kick wells": f"{calm['model_alarm_s'].notna().sum()} / {len(calm)}",
        "Pit-alarm false alarms, no-kick wells": f"{calm['pit_alarm_s'].notna().sum()} / {len(calm)}",
        "Early (pre-kick) alarms on kick wells": int(early.sum()),
    }
    print("Detection summary:")
    for k, v in summary.items():
        print(f"  {k:<40}{v}")

    # ---- Plots ----
    both = kicks[caught_model & caught_pit]
    example = wells[int(both.sort_values("pit_delay_s").iloc[len(both) // 2]["well"])]
    ex = res[res["well"] == both.sort_values("pit_delay_s").iloc[len(both) // 2]["well"]].iloc[0]
    minutes = example["time_s"] / 60

    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    axes[0].plot(minutes, example["flow_out_m3_per_min"] - example["flow_in_m3_per_min"], lw=0.8)
    axes[0].set_ylabel("Flow out − in\n(m³/min)")
    axes[1].plot(minutes, example["pit_gain_m3"], lw=0.8)
    axes[1].axhline(PIT_ALARM_M3, color="grey", ls=":", lw=1)
    axes[1].set_ylabel("Pit gain (m³)")
    axes[2].plot(minutes, example["rop_m_per_h"], lw=0.8)
    axes[2].set_ylabel("ROP (m/h)")
    axes[3].plot(minutes, example["model_prob"], lw=1, color="purple")
    axes[3].axhline(0.5, color="grey", ls=":", lw=1)
    axes[3].set_ylabel("Model kick\nprobability")
    axes[3].set_ylim(-0.05, 1.05)
    for ax in axes:
        ax.axvline(ex["influx_start_s"] / 60, color="black", ls="--", lw=1)
        ax.axvline(ex["model_alarm_s"] / 60, color="purple", lw=1.5)
        ax.axvline(ex["pit_alarm_s"] / 60, color="red", lw=1.5)
        ax.grid(alpha=0.3)
    axes[0].set_title("Unseen test well: black = kick starts, purple = model alarm, "
                      "red = pit alarm (1 m³)", fontsize=10)
    axes[-1].set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(data_dir / "detector_example.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, max(kicks["pit_delay_s"].max(), 1) / 60, 30)
    ax.hist(kicks.loc[caught_model, "model_delay_s"] / 60, bins=bins, alpha=0.75,
            label="ML model", color="purple")
    ax.hist(kicks.loc[caught_pit, "pit_delay_s"] / 60, bins=bins, alpha=0.6,
            label="Pit-gain alarm (1 m³)", color="red")
    ax.set_xlabel("Minutes from kick start to alarm")
    ax.set_ylabel("Number of test wells")
    ax.set_title("How fast each method catches a kick (unseen wells)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(data_dir / "detection_times.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved results and plots to: {data_dir}")


if __name__ == "__main__":
    main()
