# Solar Powered Green Hydrogen in Saudi Arabia: Day Ahead Forecasting and MILP Scheduling

[![tests](https://github.com/Ahmed-Abudeeb/solar-green-hydrogen-ksa/actions/workflows/tests.yml/badge.svg)](https://github.com/Ahmed-Abudeeb/solar-green-hydrogen-ksa/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A PV-electrolyzer-storage plant in **Riyadh** and **NEOM (Oxagon)** has to deliver a constant
10 t/day of hydrogen at minimum cost. The project does three things:

1. **Forecasts** next-day PV output from 8 years of real hourly satellite-based data (PVGIS-SARAH3),
   comparing persistence baselines, LightGBM and an LSTM.
2. **Schedules** a PEM electrolyzer (non-linear efficiency curve, minimum load, standby, ramp limits,
   cold starts), a battery, an H₂ tank and grid backup with a **two-stage mixed-integer linear
   program** (Pyomo + HiGHS), solved for every day of the 2023 test year.
3. **Measures** what forecast error costs in levelised cost of hydrogen (LCOH) terms, and how PV,
   electrolyzer and storage sizes and a carbon-intensity cap move the LCOH.

**At a glance**

* **Cheapest hydrogen:** 4.77 $/kg in NEOM and 5.00 $/kg in Riyadh with grid backup.
* **Low carbon costs extra:** meeting the EU low carbon threshold raises that to 5.40 and 5.87 $/kg.
* **Better forecasts help:** LightGBM cuts day ahead forecast error by 23 to 27 % versus persistence,
  which keeps the plant within its carbon cap where simple forecasts break it.

![Dispatch week](results/figures/05_dispatch_week.png)
*One week of real operation in Riyadh. The plant plans the day using the LightGBM forecast (dashed
orange), then real sunshine (black) differs. The electrolyzer (violet) runs on solar (yellow) and grid
(blue). The bottom panel shows the extra grid power bought at a 1.5× price when the sun fell short.*

**Contents:** [Key results](#key-results-test-year-2023) ·
[How it works](#how-it-works) ·
[Assumptions](#techno-economic-assumptions) ·
[Quick start](#quick-start) ·
[Repository layout](#repository-layout) ·
[Limitations](#limitations-and-next-steps) ·
[Glossary](#glossary)

---

## Key results (test year 2023)

### Forecasting (daylight hours, issued at 00:00 for the next day)

| Model | Riyadh RMSE (kW/kWp) | Riyadh skill vs persistence | NEOM RMSE (kW/kWp) | NEOM skill vs persistence |
|---|---|---|---|---|
| Persistence | 0.159 | — | 0.119 | — |
| Smart persistence (clear-sky index) | 0.166 | −4.6 % | 0.117 | +1.1 % |
| LSTM (3-seed ensemble) | 0.130 | +18.2 % | 0.094 | +20.8 % |
| **LightGBM** | **0.123** | **+22.7 %** | **0.087** | **+26.6 %** |

### Cost-optimal designs (perfect foresight; battery 10 MW / 40 MWh, tank 8 t)

| Site | Grid regime | PV / PEM | LCOH ($/kg) | Grid share | CI (kgCO₂/kg H₂) | PEM capacity factor |
|---|---|---|---|---|---|---|
| Riyadh | grid-backed | 80 MWp / 35 MW | **5.00** | 36 % | 11.9 | 66 % |
| Riyadh | low-carbon (CI ≤ 3.38) | 120 MWp / 55 MW | **5.87** | 10 % | 3.1 | 42 % |
| NEOM | grid-backed | 80 MWp / 35 MW | **4.77** | 28 % | 9.3 | 66 % |
| NEOM | low-carbon (CI ≤ 3.38) | 120 MWp / 45 MW | **5.40** | 10 % | 3.3 | 52 % |

### Cost of forecast error: LCOH increase vs perfect foresight ($/kg), same design

| Site / regime | Persistence | Smart persistence | LSTM | LightGBM | Imbalance energy, persistence → LightGBM |
|---|---|---|---|---|---|
| Riyadh, grid-backed | +0.086 | +0.122 | +0.087 | **+0.082** | 14.6 → 12.8 GWh/yr (−13 %) |
| Riyadh, low-carbon | +0.117 | +0.130 | +0.109 | **+0.103** | 17.3 → 14.9 GWh/yr (−14 %) |
| NEOM, grid-backed | +0.049 | +0.069 | +0.045 | **+0.040** | 8.6 → 6.4 GWh/yr (−25 %) |
| NEOM, low-carbon | +0.055 | +0.079 | +0.052 | **+0.044** | 8.5 → 6.2 GWh/yr (−27 %) |

### What the numbers say

* **NEOM is the better site.** It yields 2,365 vs 2,061 kWh/kWp in 2023 (+15 %) and is about
  0.2–0.5 $/kg cheaper. It is also more predictable: forecast error costs about half as much as in
  Riyadh, where dust events are frequent.
* **On the cheap Saudi grid, "green" H₂ is not low-carbon.** At 48 $/MWh the cost-optimal
  grid-backed plant buys 28–36 % of its power from the grid. Its intensity of 9–12 kgCO₂/kg is in
  the range of unabated SMR (~9–12). Meeting the EU low-carbon threshold (3.38 kgCO₂/kg) costs
  **+0.63 $/kg in NEOM and +0.87 $/kg in Riyadh**. The money goes on more PV and electrolyzer,
  not on storage.
* **Forecast quality is worth about 1–2 % of LCOH.** Imperfect forecasts add 0.04–0.12 $/kg
  compared with knowing tomorrow's sunshine exactly. LightGBM makes that penalty 5–20 % smaller
  than persistence does, and cuts imbalance energy by 13–27 %. Under the carbon cap the effect
  matters more than the dollars suggest. With persistence or smart persistence forecasts, the extra
  grid purchases push the annual intensity to 3.383–3.482, just over the cap. With LightGBM
  (3.28 Riyadh, 3.37 NEOM) and the LSTM (3.31, 3.38) the plant stays compliant.
* **Storage:** an ~8 t tank (about 19 h of demand) is the sweet spot. Below 4 t, demand is missed
  or grid use explodes; above 16 t, the extra capex is not repaid. The 4-h battery does **not** pay
  for itself with a grid backup (Riyadh: 5.43 $/kg with no battery vs 5.73 with 40 MWh). It only
  becomes necessary under the carbon cap at fixed PV/PEM size, and even then resizing PV and the
  electrolyzer is cheaper.
* The modelled system is more efficient at part load (53.7 kWh/kg at 30–50 % load vs 56 at rated).
  Even so, the optimised plants reach a 42–66 % electrolyzer capacity factor and almost never
  cold-start (1 per year): hot standby is cheaper than restart degradation.

### Figures

| | |
|---|---|
| ![](results/figures/01_solar_resource.png) | ![](results/figures/02_electrolyzer_curve.png) |
| **Solar resource:** average monthly PV yield 2016–2023; the band spans the best and worst year. NEOM produces more, especially in spring. | **Electrolyzer model:** cell voltage vs current (left) and energy per kg of H₂ across the load range with the 3 segment approximation used in the optimiser (right). |
| ![](results/figures/03_forecast_examples.png) | ![](results/figures/04_forecast_rmse.png) |
| **Forecast examples:** the week with the largest persistence error at each site. The ML models follow the expected shape but cannot predict sudden dust or cloud dips. | **Forecast accuracy:** error of each model at each site on the 2023 test year. |
| ![](results/figures/06_forecast_value.png) | ![](results/figures/07_lcoh_breakdown.png) |
| **Cost of forecast error:** how much each forecast adds to the hydrogen cost. | **Cost breakdown:** where each dollar per kg goes, for the optimised designs. |

![PV x electrolyzer sensitivity](results/figures/08_sensitivity_pv_el.png)
*Hydrogen cost for every PV and electrolyzer size. The orange box is the cheapest design that meets
demand (and, in the low carbon panels, the carbon cap); * marks designs that fail.*

![Storage sensitivity](results/figures/09_sensitivity_storage.png)
*Hydrogen cost for every battery and tank size, Riyadh. An 8 t tank is best; the battery only pays
off under the carbon cap.*

### Streamlit app

`streamlit run app/streamlit_app.py` has three tabs. Tab 1 browses the forecasts. Tab 2 re-prices
all 130 simulated designs with sliders (PV and PEM capex, battery cost, tariff, WACC). Tab 3 runs
the two-stage MILP live for any plant size, forecast and date window.

![App](results/figures/10_app.png)

---

## How it works

```
PVGIS hourly PV (2016-2023)  ──►  Day-ahead forecasters  ──►  Two-stage MILP (each day of 2023)  ──►  LCOH & KPIs
 Riyadh, NEOM, 1-axis tracker      persistence / smart pers.     DA: commit on/standby/off + grid buy     sensitivity on
                                   LightGBM / LSTM               RT: re-dispatch with actual PV           PV, PEM, storage
```

### 1 · Data: real PVGIS satellite data, not synthetic
* EU JRC **PVGIS v5.3** `seriescalc` API (free, no key). Radiation database **PVGIS-SARAH3**
  (satellite), meteorology from ERA5. 1 kWp single-axis N-S tracker with 14 % system losses;
  results scale linearly to plant size.
* Timestamps are converted from UTC to local time (UTC+3) so each scheduling day is a local day.
* Raw data is **not committed**. `python scripts/download_data.py` fetches about 20 MB (see
  [data/README.md](data/README.md)).

### 2 · Forecasting: an honest day ahead set-up
* The forecast is issued at 00:00 for the next 24 h. It uses only data up to the end of the
  previous day, plus deterministic quantities (sun position, empirical clear-sky envelope,
  calendar).
* Split: train 2016–2021, validation 2022 (early stopping), **test 2023** (all reported numbers).
* Metrics cover daylight hours only; night hours are trivially 0 and would flatter the scores.
* Models
  * **Persistence**: tomorrow = today. **Smart persistence**: persist the clear-sky index.
  * **LightGBM**: 19 features. They are lagged PV and clear-sky index, 7-day clearness
    statistics, diffuse fraction (aerosol/dust proxy), wind (dust uplift), temperature, sun
    elevation and calendar.
  * **LSTM**: a 2-layer encoder over the previous 72 h (8 channels) and a dense decoder
    conditioned on tomorrow's clear-sky profile. It outputs the 24-h clear-sky index (bounded by a
    sigmoid), so the target is stationary across seasons. 3-seed ensemble, masked MSE on daylight
    hours.
* **Why LightGBM beats the LSTM here:** there are only ~2,200 training days, the useful signal is
  in a handful of engineered physical features, and boosted trees are data-efficient on tabular
  inputs. The LSTM would need NWP inputs or far more data to pull ahead.

### 3 · PEM electrolyzer model
* **Efficiency from electrochemistry:** `V(j) = E_rev + b·ln(j/j0) + R_ohm·j` (1.91 V at
  2 A/cm²), with Faraday's law for H₂ plus a fixed and a proportional balance-of-plant load. This
  gives 56 kWh/kg at rated load, a best point of 53.7 kWh/kg at 30–50 % load, and 66 kWh/kg at the
  10 % minimum load. The stack is more efficient at part load; the BoP is not.
* The concave H₂(P) curve enters the MILP as **3 chords** (`h ≤ a_k·p + b_k·P_rated·u`). Chords
  under a concave curve under-estimate production (conservative, max error 1.3 %) and need **no
  extra binaries**.
* Operating states:
  * **on**: 10–100 % load.
  * **hot standby**: 1 % power, no H₂, no restart cost.
  * **off**: a cold start costs 15 $/MW as a degradation proxy.

  Ramp limit is 50 %/h at plant level; the stack itself can ramp in seconds. Stack wear is
  charged per operating hour.
* Compression takes 2 kWh/kg (30 → 200 bar) into a compressed-gas tank. The tank feeds a
  **constant 10 t/day offtake**: an ammonia loop needs steady feed, and that is what makes storage
  necessary.

### 4 · Two-stage MILP (Pyomo + HiGHS)
Each day of 2023 is solved in two stages. State (tank, battery, electrolyzer status, carbon
budget) carries over between days.
1. **Day-ahead (DA)** with the PV *forecast*: decide on/standby/off for each hour and the grid
   purchase plan. 48 binaries, ~300 variables, 0.5 % MIP gap.
2. **Real-time (RT)** with *actual* PV: the commitment is fixed and power, battery and tank are
   re-dispatched. Extra grid energy costs **1.5×** the tariff; unused purchases are refunded at
   1/1.5×.

Terminal constraints stop the model from emptying storage at midnight. A terminal credit for
ending the day warm removes the 24-h horizon's myopic "shut down every night" artefact
(365 → 1 cold start per year). The model is built once and re-solved through a persistent HiGHS
interface (about 0.25 s per solve). The 160 full-year simulations (2 × 365 MILPs each) run on 4
cores.

**Grid regimes**
* *Grid-backed*: unlimited grid import at the industrial tariff.
* *Low-carbon*: annual scope-2 intensity ≤ **3.38 kgCO₂/kg H₂** (the EU low-carbon threshold).
  It is enforced causally: a daily allowance plus forward banking of unused allowance, with no
  borrowing. The year opens with 90 days of allowance carried over from the previous year.
  Without that, January (low sun, empty bank) forces demand cuts even in plants whose annual
  intensity is far below the cap. Compliance is checked on the reported annual intensity
  (≤ cap ⇔ the year-end bank ≥ the opening bank, i.e. steady state).

### 5 · Economics
`LCOH = (Σ CRF·CAPEX + fixed O&M + grid + stack replacement + starts + water) / H₂ delivered`.
Capital recovery factors use each component's lifetime at 7 % WACC.

Sizing is done with perfect foresight (`run_sensitivity.py`: 5 PV × 4 PEM sizes, and 5 battery ×
5 tank sizes). A design is **feasible** if it delivers ≥ 99.5 % of demand and, in the low-carbon
regime, meets the annual cap. The cheapest feasible design is then re-simulated with every
forecast (`run_scheduling.py`). This separates the design question from the forecasting question.

## Techno-economic assumptions

All values live in [`src/h2opt/config.py`](src/h2opt/config.py). 2023 USD, 1 USD = 3.75 SAR.

| Item | Value | Source / rationale |
|---|---|---|
| PV system | 1-axis tracker, 14 % losses | PVGIS default losses; trackers are standard for KSA utility PV |
| PV CAPEX / O&M / life | 600 $/kW_dc, 9 $/kW-yr, 25 yr | IRENA *Renewable Power Generation Costs in 2023* (global avg 758 $/kW; GCC among cheapest) |
| PEM CAPEX (installed) | 1,400 $/kW | IEA *Global Hydrogen Review 2023* (1,700–2,000 $/kW installed, 2022); IRENA *Green Hydrogen Cost Reduction* 2020 (700–1,400 $/kW system). An optimistic large-project value |
| PEM fixed O&M / life | 3 %/yr, 20 yr | IRENA 2020; IEA *Future of Hydrogen* 2019 |
| Stack replacement | 35 % of CAPEX per 70,000 h | IRENA 2020; IEA 2019 (50–80 kh) |
| Min load / standby / ramp | 10 % / 1 % / 50 %/h | IRENA 2020 (PEM 0–10 % min load); standby and ramp are plant-level assumptions |
| Cold start cost | 15 $/MW | assumption (degradation proxy) |
| Polarisation curve | E_rev 1.23 V, b 0.030 V, j0 1e-6 A/cm², R 0.12 Ω·cm², 70 °C | fitted to 1.8–2.2 V @ 2 A/cm² (Carmo et al. 2013, *IJHE* 38:4901; IRENA 2020) |
| BoP load | 3 % fixed + 5 % proportional | assumption, consistent with a 50–60 kWh/kg system SEC (IRENA 2020) |
| Compression | 2 kWh/kg (30 → 200 bar) | DOE HDSAM range 1.5–2.5 kWh/kg |
| Battery (LFP, 4 h) | 250 $/kWh + 150 $/kW, 2.5 %/yr, 90 % RTE, 15 yr | NREL ATB 2024 utility-scale battery (moderate) |
| H₂ tank (200 bar) | 500 $/kg incl. compressor share, 2 %/yr, 25 yr, 10 % cushion | DOE HFTO / HDSAM; IEA 2019 (400–700 $/kg) |
| Water | 15 L/kg at 1.5 $/m³ | IRENA 2020 (9 L/kg stoichiometric + purification); KSA desalination tariffs |
| Grid tariff | 48 $/MWh (0.18 SAR/kWh) | SEC industrial tariff (ECRA), since 2018 |
| Imbalance | 1.5× tariff for extra import, refund at 1/1.5× | assumption (no H₂-plant balancing market in KSA) |
| Grid emission factor | 560 kgCO₂/MWh | Ember / IEA, Saudi grid average 2023 |
| Low-carbon threshold | 3.38 kgCO₂/kg H₂ | 70 % below the 94 gCO₂e/MJ fossil comparator, Delegated Reg. (EU) 2023/1185 (scope 2 only here) |
| Carbon-budget carry-over | 90 days of allowance at 1 Jan | assumption (steady state; checked by the annual CI) |
| Unserved H₂ penalty | 20 $/kg | assumption (high enough that the MILP only sheds demand when it is infeasible) |
| WACC | 7 % real | typical for GCC project finance in IRENA/IEA studies |
| Demand | 10 t H₂/day, constant | design choice (~ a 55 t/day ammonia unit) |

## Quick start

Requires Python 3.10 or newer (developed on 3.13).

```bash
git clone https://github.com/Ahmed-Abudeeb/solar-green-hydrogen-ksa
cd solar-green-hydrogen-ksa
pip install -r requirements.txt      # CPU torch: --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .                     # installs the h2opt package from src/

python scripts/download_data.py      # PVGIS, ~2 min, ~20 MB (not committed)
cd scripts
python run_forecasting.py            # ~10 min  -> results/forecasts, results/tables/forecast_metrics.csv
python run_sensitivity.py            # ~1.5 h on 4 cores -> results/tables/sensitivity.csv
python run_scheduling.py             # ~40 min  -> scheduling_forecast_comparison.csv, designs.csv
python make_figures.py               # -> results/figures
cd ..
streamlit run app/streamlit_app.py
jupyter notebook notebooks/          # step-by-step walkthrough of the method
pytest -q                            # 9 tests: electrolyzer curve, MILP balances/ramps/banking, CRF
```

The forecasts and result tables are committed (about 1 MB), so the app works right after
`pip install` without re-running the pipeline. The notebooks also need the hourly PVGIS data; they
download it automatically on first run (internet access to `re.jrc.ec.europa.eu`). The dispatch
figure (`make_figures.py dispatch`) needs `run_scheduling.py` to have been run first, because the
hourly dispatch files are not committed.

## Repository layout

```
├── app/streamlit_app.py           interactive explorer + live MILP
├── data/                          raw/ and processed/ are git-ignored; README explains the source
├── notebooks/
│   ├── 01_data_and_forecasting.ipynb
│   └── 02_electrolyzer_milp_and_lcoh.ipynb
├── results/
│   ├── figures/                   all figures in this README
│   ├── forecasts/                 2023 day-ahead forecasts per site & model (CSV)
│   └── tables/                    forecast metrics, sensitivity, scheduling comparison, designs
├── scripts/                       pipeline entry points (download → forecast → size → schedule → figures)
├── src/h2opt/
│   ├── config.py                  all assumptions (dataclasses)
│   ├── data.py                    PVGIS download + parsing
│   ├── forecast.py                features, persistence, LightGBM, LSTM, metrics
│   ├── electrolyzer.py            polarisation curve → system efficiency → piecewise-linear chords
│   ├── milp.py                    Pyomo day model + persistent HiGHS two-stage solver
│   ├── simulate.py                rolling year simulation, parallel runner
│   └── economics.py               CRF, LCOH breakdown, KPIs
└── tests/
```

## Limitations and next steps

* **No NWP input.** PVGIS provides no weather forecasts, so the ML models learn the expected
  profile from recent history. They cannot anticipate an individual dust storm or cloud band. Adding
  ECMWF/GFS irradiance forecasts is the obvious next step and would widen the gap to persistence.
* **The real-time stage knows the whole day's actual PV** once it starts (no intraday forecast
  error), so the forecast penalties are a lower bound.
* **One test year** (2023) and **one weather realisation** for sizing. Inter-annual variability
  is not propagated.
* **Perfect-foresight sizing.** The grid-backed optimum sits at the smallest PV/PEM corner of the
  grid. With grid power this cheap, an even smaller (more grid-heavy) plant would be cheaper still,
  but it would only move further from a low-carbon product.
* **Carbon accounting is scope 2 only**, at a flat annual-average grid factor. EU RFNBO rules
  (additionality, temporal and geographic correlation) are stricter than the intensity cap used
  here.
* **Degradation** is a cost per operating hour and per cold start, not an efficiency drift over
  the stack life.

## Glossary

| Term | Meaning |
|---|---|
| PV | Photovoltaic (solar panels). MWp = peak megawatts of panels |
| PEM | Proton exchange membrane electrolyzer, which splits water into H₂ using electricity |
| LCOH | Levelised cost of hydrogen: all lifetime costs divided by all hydrogen produced, in $/kg |
| CI | Carbon intensity: kg of CO₂ emitted per kg of H₂ (here from grid electricity only) |
| SMR | Steam methane reforming, the usual way of making hydrogen from natural gas |
| MILP | Mixed integer linear program: an optimisation with on/off decisions and linear equations |
| Day ahead / real time | The plan made the evening before with a forecast, and the adjustment made on the day |
| Imbalance energy | Grid power bought or left unused because real sunshine differed from the forecast |
| Persistence | Baseline forecast: tomorrow will look like today |
| NWP | Numerical weather prediction, the physics based weather forecasts from ECMWF or GFS |
| CAPEX / O&M | Upfront investment / yearly operation and maintenance cost |
| WACC / CRF | Cost of capital / factor that turns an investment into an equal yearly payment |
| BoP | Balance of plant: pumps, cooling, power electronics around the electrolyzer stack |
| RFNBO | EU label for renewable fuels of non biological origin, such as green hydrogen |

## Author

**Ahmed Abudeeb**, chemical engineer (M.S.) with a background in renewable energy, hydrogen and
fuel cells. Questions and suggestions are welcome through
[GitHub issues](https://github.com/Ahmed-Abudeeb/solar-green-hydrogen-ksa/issues).

## License

MIT, see [LICENSE](LICENSE). PVGIS data © European Union, JRC.
