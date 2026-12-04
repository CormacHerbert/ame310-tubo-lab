# Turbocharged Aircraft Engine Virtual Lab

AME 310 final project: an interactive thermodynamics laboratory built around the turbocharging loop of a
Lycoming TIO-540-AE2A aircraft engine. The compressor, intercooler and turbine are steady-flow devices coupled
by the turbocharger shaft and the exhaust they share; the wastegate and tailpipe mixer are supporting elements and
the piston engine is a boundary model calibrated to the manufacturer's published data.

## Run it

```
python -m streamlit run app.py
```

Python 3.12; install the dependencies with `pip install -r requirements.txt`.

## What is in the app

| Page | Purpose |
| --- | --- |
| Home | Main menu and the engine at take-off |
| Free Play Lab | Every control (equipment on/off, altitude, ISA deviation, rpm, mixture, wastegate, intercooler, efficiencies, property model), animated clickable diagram, equation inspector, gauges, T–s diagrams, energy flow, second law, altitude performance, state tables, feedback and live conservation checks |
| Missions | Climb to Cruise, Critical Altitude, Hot Day Departure, Troubleshooter, Economy Cruise; scored on engineering criteria |
| Compare | Two complete operating cases side by side, with presets |
| Investigations | Seven parameter studies with computed findings, plus a custom sweep builder |
| Theory & Validation | Governing equations, assumptions, numerical methods, conservation survey, benchmarks, calibration, sources |

## Code layout

```
app.py                      Streamlit entry point (navigation only)
turbolab/thermo/            ideal-gas properties (NASA polynomials), ISA atmosphere, units
turbolab/devices/           compressor, intercooler, turbine, wastegate, mixer, nozzle flow
turbolab/engine/            engine boundary model, fuel data, reference engine, calibration
turbolab/system/            coupled solver, wastegate controller, limits, sweeps, inputs
turbolab/validation/        conservation checks and benchmarks
turbolab/game/              missions and scoring
turbolab/investigations.py  the seven parameter studies
turbolab/viz/               theme, plots, interactive diagram component
turbolab/ui/                Streamlit pages, controls and state
tests/                      pytest suite
```

The thermodynamic model has no Streamlit dependency. Run the tests with `python -m pytest`.
