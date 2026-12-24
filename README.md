# MAIDA | MRO Predictive Intelligence

MAIDA is a Streamlit prototype for planning heavy aircraft maintenance checks. It estimates non-routine findings and lets planners compare staffing, turnaround time (TAT) and cost assumptions before a check begins.

**Synthetic demonstration only.** The repository includes 500 simulated checks and 3,000 ATA records. Results do not establish operational performance, verified savings or airworthiness.

## Try a planning scenario

1. Enter the aircraft model, age, cycles, flight hours, prior findings and planned labor hours in the sidebar. Select **RUN PREDICTION**.
2. Review the Control Tower summary. Open **Aircraft Explorer** to inspect the workload by ATA chapter. The aircraft schematic shows indicative system areas, not defect locations.
3. In **Scenario Comparison**, select **SAVE CURRENT AS BASELINE**. Adjust staffing or the planning horizon and compare the changes in uncovered hours, estimated duration and cost.
4. Use **Detailed Analysis** to export CSV tables. **Saved Scenarios** lets you save a snapshot, reuse it as a baseline or download JSON.

## Run locally

With Python 3.12, run these commands from a terminal on macOS or Linux.

```bash
git clone https://github.com/luismaida/MAIDA-MRO-Predictive-Intelligence.git
cd MAIDA-MRO-Predictive-Intelligence
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

## How to interpret the results

- Two trained models estimate total findings and the breakdown across ATA 21, 25, 27, 29, 32 and 53. The app evaluates total findings on the last 100 synthetic checks by induction date.
- Demand multipliers are user-defined stress tests. They do not represent statistical confidence bounds.
- The staffing comparison evaluates a shared labor pool. It minimizes worst-case extra days across the three demand scenarios subject to the budget, with worst-case readiness cost as the tie-breaker.
- Align the planning horizon and TAT assumptions before comparing alternatives. Material costs are allowances. The simulation does not verify inventory, technician qualifications or actual delivery dates.

## Scenario storage

Snapshots are stored in `local_state/scenario_history.sqlite3`, excluded from Git. Sessions sharing the same server can access the same history. Hosted storage may reset on redeployment. Use synthetic inputs and scenario names only. Export JSON to keep a copy.
