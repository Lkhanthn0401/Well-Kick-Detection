"""
Well kick simulation
--------------------
Simulates drilling through a high-pressure zone and shows how a kick develops:
bottomhole pressure (BHP) falls below pore pressure, formation fluid flows into
the well, and the classic warning signs appear (drilling break, flow out > flow in,
pit gain, falling standpipe pressure).

It saves the results to data/simulated_kick.csv (with a 'kick' label column for
the machine-learning step later) and a plot to data/kick_simulation.png.

Run from the project folder:
    python src/kick_simulation.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- Well and mud settings (SI units) ----------------
G = 9.81                      # gravity, m/s^2
DEPTH_START = 2975.0          # measured depth at start, m (vertical well)
MUD_DENSITY = 1200.0          # kg/m^3 (about 10 ppg)
INFLUX_DENSITY = 300.0        # gas-cut influx, kg/m^3
ANNULAR_FRICTION = 0.6e6      # extra BHP while pumping, Pa
ANNULUS_AREA = 0.0300         # annular cross-section, m^2
FLOW_IN = 0.040               # pump rate, m^3/s (about 630 gpm)
BASE_SPP = 18.0e6             # standpipe pressure, Pa

# ---------------- Formation settings ----------------
KICK_ZONE_TOP = 2985.0        # depth of the high-pressure zone, m
PORE_PRESSURE_NORMAL = 33.5e6 # Pa
PORE_PRESSURE_ZONE = 36.8e6   # Pa, higher than the mud can hold back
PRODUCTIVITY_INDEX = 2.0e-9   # influx rate per Pa of underbalance, m^3/s/Pa
ROP_NORMAL = 15.0 / 3600      # rate of penetration, m/s (15 m/h)
ROP_ZONE = 40.0 / 3600        # drilling break in the soft, porous zone

# ---------------- Simulation settings ----------------
DT = 1.0                      # time step, s
DURATION = 3600               # s
NOISE = True                  # add sensor noise so the data looks realistic
SEED = 42


def simulate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    steps = int(DURATION / DT)

    depth = DEPTH_START
    influx_volume = 0.0
    rows = []

    for i in range(steps):
        t = i * DT
        in_zone = depth >= KICK_ZONE_TOP

        rop = ROP_ZONE if in_zone else ROP_NORMAL
        depth += rop * DT

        # Influx sits at the bottom of the annulus and makes the column lighter
        influx_height = influx_volume / ANNULUS_AREA
        hydrostatic = MUD_DENSITY * G * depth - (MUD_DENSITY - INFLUX_DENSITY) * G * influx_height
        bhp = hydrostatic + ANNULAR_FRICTION

        pore_pressure = PORE_PRESSURE_ZONE if in_zone else PORE_PRESSURE_NORMAL
        underbalance = pore_pressure - bhp
        influx_rate = PRODUCTIVITY_INDEX * underbalance if underbalance > 0 else 0.0
        influx_volume += influx_rate * DT

        flow_out = FLOW_IN + influx_rate
        # Lighter annulus -> U-tube effect lowers standpipe pressure
        spp = BASE_SPP - (MUD_DENSITY - INFLUX_DENSITY) * G * influx_height

        rows.append({
            "time_s": t,
            "depth_m": depth,
            "rop_m_per_h": rop * 3600,
            "flow_in_m3_per_min": FLOW_IN * 60,
            "flow_out_m3_per_min": flow_out * 60,
            "pit_gain_m3": influx_volume,
            "standpipe_pressure_MPa": spp / 1e6,
            "bhp_MPa": bhp / 1e6,
            "pore_pressure_MPa": pore_pressure / 1e6,
            "kick": int(influx_volume > 0.05),   # label: 50 litres or more of influx
        })

    df = pd.DataFrame(rows)

    if NOISE:
        noisy = {
            "rop_m_per_h": 1.5,
            "flow_in_m3_per_min": 0.03,
            "flow_out_m3_per_min": 0.05,
            "pit_gain_m3": 0.02,
            "standpipe_pressure_MPa": 0.05,
        }
        for col, sd in noisy.items():
            df[col] += rng.normal(0, sd, len(df))

    return df


def plot(df: pd.DataFrame, out_path: Path) -> None:
    kick_start = df.loc[df["kick"] == 1, "time_s"].min()
    minutes = df["time_s"] / 60

    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
    panels = [
        (["bhp_MPa", "pore_pressure_MPa"], "Pressure (MPa)"),
        (["rop_m_per_h"], "ROP (m/h)"),
        (["flow_in_m3_per_min", "flow_out_m3_per_min"], "Flow (m³/min)"),
        (["pit_gain_m3"], "Pit gain (m³)"),
        (["standpipe_pressure_MPa"], "SPP (MPa)"),
    ]
    for ax, (cols, label) in zip(axes, panels):
        for col in cols:
            ax.plot(minutes, df[col], label=col, linewidth=1)
        if not np.isnan(kick_start):
            ax.axvline(kick_start / 60, color="red", linestyle="--", linewidth=1)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        if len(cols) > 1:
            ax.legend(loc="upper left", fontsize=8)

    axes[0].set_title("Simulated well kick (red line = kick detected by label)")
    axes[-1].set_xlabel("Time (min)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(exist_ok=True)

    df = simulate()
    df.to_csv(data_dir / "simulated_kick.csv", index=False)
    plot(df, data_dir / "kick_simulation.png")

    first_kick = df.loc[df["kick"] == 1, "time_s"].min()
    print(f"Rows simulated: {len(df)}")
    print(f"Kick starts at: {first_kick / 60:.1f} min")
    print(f"Final pit gain: {df['pit_gain_m3'].iloc[-1]:.2f} m3")
    print(f"Saved data and plot to: {data_dir}")


if __name__ == "__main__":
    main()
