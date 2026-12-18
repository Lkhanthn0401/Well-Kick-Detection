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

## Output

Running the script creates:

- `Data/simulated_kick.csv`: 3,600 rows (one per second) with depth, ROP, flow in/out, pit gain, SPP, BHP, pore pressure and a `kick` label (1 = 50 litres or more of influx)
- `Data/kick_simulation.png`: the plot above

The `kick` column is the label for the machine learning step.

## How to run

```bash
git clone https://github.com/Lkhanthn0401/Well-Kick-Detection.git
cd Well-Kick-Detection
pip install -r requirements.txt
python SRC/kick_simulation.py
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
- [ ] Machine learning model that detects the kick from sensor data
- [ ] Compare detection time: model vs. simple pit-gain alarm
- [ ] MATLAB Simulink version of the well model
- [ ] Test on real drilling data (Equinor Volve dataset)

## Background

Built by a mechanical engineering student with IWCF well control certification, combining well control knowledge with Python and machine learning.

## License

MIT
