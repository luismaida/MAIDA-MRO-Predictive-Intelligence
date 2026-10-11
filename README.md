# MAIDA v1.8 — Risk-Aware Decision Intelligence

Streamlit demonstrator based entirely on **synthetic** aircraft maintenance records. This release adds demand stress testing (low, central, high), a robust staffing comparison, a switch to align the planning window with the TAT scenario, and CSV exports.

## Start on macOS

```bash
source ~/Documents/MAIDA/.venv/bin/activate
cd ~/Downloads/MAIDA_Simulator_v1_8
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Enter an aircraft scenario and click RUN PREDICTION. Scroll to Risk-Aware Decision Intelligence.

## Interpretation

- Low and high demand multipliers are **user-chosen stress tests**, not calibrated confidence bounds.
- Robust selection minimizes the **maximum illustrative extra days** across all three scenarios while meeting the budget in each, breaking ties by worst-case readiness cost.
- With 'Align planning horizon to TAT window' enabled, the risk module uses days × productive MH/day and the same baseline technicians for both planning and TAT. Earlier sections retain their own inputs.
- No real-world TAT prediction, material inventory, staffing feasibility, or verified financial savings.
- Both trained models are from synthetic data; never use for airworthiness or operational authorization.
