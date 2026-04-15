# CSTR Fault Detection using Machine Learning

**Author:** Anugu Varshith Reddy | B.Tech Chemical Engineering | IIT Patna  
**Model Accuracy: 99.44%** | 900 simulated data points | 3-class fault classification

---

## What This Project Does

Chemical plants run 24/7. A single undetected fault — a pump failing, cooling system breaking — can cause dangerous runaway reactions. This project builds an ML model that reads reactor sensor data every second and instantly classifies whether the reactor is running normally or experiencing one of two fault types.

No lab required. Built entirely from first-principles ChE equations.

---

## The Chemistry Behind It

**Reactor:** Continuous Stirred Tank Reactor (CSTR)  
**Reaction:** A → B (first order, liquid phase)

**CSTR Design Equation** (steady state):
```
Ca = Ca0 / (1 + k × τ)
```
where τ = V/F (residence time), k = A·exp(−Ea/RT) (Arrhenius)

**Two faults simulated:**

| Fault | Cause | Observable Effect |
|-------|-------|-------------------|
| Pump failure | Feed pump partially breaks | Flow rate F drops from ~1.0 to 0.1–0.3 L/min |
| Cooling failure | Cooling system fails | Temperature T spikes from ~320 K to 360–400 K |

---

## Files in This Repository

```
cstr_fault_detection.py         ← Main Python script (fully commented)
cstr_dataset.csv                ← Generated dataset (900 rows, 7 columns)
cstr_fault_detection_results.png ← All 6 result plots
README.md                       ← This file
```

---

## Results

| Condition | Samples | Precision | Recall | F1-Score |
|-----------|---------|-----------|--------|----------|
| Normal | 500 | 0.99 | 1.00 | 1.00 |
| Pump fault | 200 | 1.00 | 0.97 | 0.99 |
| Cooling fault | 200 | 1.00 | 1.00 | 1.00 |
| **Overall accuracy** | **900** | | | **99.44%** |

**Most important sensor for fault detection:** Exit concentration Ca (27.7%), followed by conversion X (24.9%), then temperature (19.5%).

---

## How to Run

**Step 1:** Install Python via Anaconda (anaconda.com) — free

**Step 2:** Install required libraries (one time only):
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

**Step 3:** Run the project:
```bash
python cstr_fault_detection.py
```

That's it. Output: dataset CSV + 6 plots + real-time prediction demo printed to terminal.

---

## ChE Concepts Used

- CSTR steady-state material balance
- Arrhenius equation for temperature-dependent rate constant
- First-order reaction kinetics
- Residence time analysis
- Process fault scenarios (pump failure, cooling failure)

## ML Concepts Used

- Random Forest Classifier (ensemble of 100 decision trees)
- Train/test split (80/20)
- StandardScaler for feature normalization
- Confusion matrix, precision, recall, F1-score
- Feature importance analysis

---

## Real-Time Prediction Demo

The model predicts condition from live sensor readings:
```
T=320K, F=1.0 L/min → Normal        (100% confidence)
T=318K, F=0.15 L/min → Pump Fault   (100% confidence)
T=385K, F=1.0 L/min → Cooling Fault (100% confidence)
```

This mimics what would run inside an industrial DCS (Distributed Control System).

---

## Motivation

This project was developed as part of preparation for IIT Delhi SRFP 2026, in the area of machine learning for process systems engineering — specifically fault detection, process monitoring, and data-driven process modelling.

---

*Built with Python · NumPy · scikit-learn · Matplotlib · Seaborn*
