# Well Kick Detection

Simulating a well kick and detecting it early with machine learning, using Python and MATLAB.

![Simulated well kick](Data/kick_simulation.png)

## Why this project

A **kick** is an unplanned flow of formation fluid (gas, oil or water) into the wellbore. It happens when the pressure at the bottom of the well drops below the pressure of the rock formation. If it isn't caught early, a kick can grow into a blowout.

Rig crews watch for a set of warning signs. This project simulates those signs from basic well physics, then uses the data to train a model that flags a kick as early as possible.

## What the simulation does

The script models one hour of drilling a vertical well. At about 40 minutes the bit enters a high-pressure zone, the well becomes **underbalanced** (pore pressure > bottomhole pressure), and fluid starts flowing in.

The plot shows the five classic kick indicators:

| Panel | What happens | Why |
|---|---|---|
| **Pressure** | Pore pressure jumps above bottomhole pressure (BHP), then BHP keeps falling | The well is underbalanced; lighter influx replaces mud in the annulus |
| **ROP** | Rate of penetration jumps from ~15 to ~40 m/h | **Drilling break**: the bit hits softer, more porous rock |
| **Flow** | Flow out rises above flow in | Formation fluid is pushing extra volume out of the well |
| **Pit gain** | Mud tank volume rises to ~3.5 m³ and speeds up | The influx displaces mud into the pits |
| **Standpipe pressure** | SPP drops from ~18 to ~17 MPa | U-tube effect: the lighter annulus pulls pressure down |

Sensor noise is added so the data looks like real rig data, not perfect lines.

## Kick detector (machine learning)

`SRC/kick_detector.py` trains a model to spot a kick using **only surface sensors** a driller can see: flow in, flow out, pit volume, ROP and standpipe pressure. Bottomhole and pore pressure are hidden from it.

**How it was tested**

- Simulated **300 different wells**: varied kick size, kick timing, pump rate and sensor noise. A third of them have **no kick**, so the model also has to stay quiet.
- Added real-rig nuisances that cause false alarms: **pump rate changes** (returns lag behind the pumps), **mud transfers** in the pits, and **harmless drilling breaks**.
- Features only look at the past (e.g. "pit change over the last 60 s"), so the model could run live.
- Trained on 70% of wells, tested on 30% **the model never saw**.
- Compared against a standard **pit-gain alarm at 1 m³ (~6 bbl)**.

**Results on unseen wells**

| | ML model | Pit-gain alarm (1 m³) |
|---|---|---|
| Kicks caught | **65 / 65** | 58 / 65 |
| Median time to alarm | **33 s** | 385 s (~6.5 min) |
| Median influx volume at alarm | **0.08 m³** (~0.5 bbl) | 1.08 m³ (~6.8 bbl) |
| False alarms on no-kick wells | 2 / 25 | 2 / 25 |

The model raises the alarm about **12× sooner**, with roughly **13× less influx** in the well. A smaller kick means lower shut-in pressures and a safer kill.

![Detector on an unseen well](Data/detector_example.png)

In this test well, two pump rate changes make the pit level *drop* before the kick. That delays the pit alarm by about 6 minutes, while the model catches the kick within seconds from the flow-out signal.

![Detection time comparison](Data/detection_times.png)

**Limitations:** all data is simulated, so real-world accuracy will be lower. The next step is testing on real drilling data.

## Output

Running the simulation script creates:

- `Data/simulated_kick.csv`: 3,600 rows (one per second) with depth, ROP, flow in/out, pit gain, SPP, BHP, pore pressure and a `kick` label (1 = 50 litres or more of influx)
- `Data/kick_simulation.png`: the plot above

The `kick` column is the label for the machine learning step.

## How to run

```bash
git clone https://github.com/Lkhanthn0401/Well-Kick-Detection.git
cd Well-Kick-Detection
pip install -r requirements.txt
python SRC/kick_simulation.py   # one-well simulation and plot
python SRC/kick_detector.py     # train and test the detector (~10 s)
```

Settings such as mud density, pore pressure, ROP and pump rate are at the top of `SRC/kick_simulation.py`, so you can try different scenarios.

## Project structure

```
Well-Kick-Detection/
├── Data/          # simulated data and plots
├── SRC/           # Python source code
├── README.md
├── requirements.txt
└── LICENSE
```

## Roadmap

- [x] Physics-based kick simulation with realistic sensor noise
- [x] Machine learning model that detects the kick from sensor data
- [x] Compare detection time: model vs. simple pit-gain alarm
- [ ] MATLAB Simulink version of the well model
- [ ] Test on real drilling data (Equinor Volve dataset)

## Background

Built by a mechanical engineering student with IWCF well control certification, combining well control knowledge with Python and machine learning.

## License

MIT
