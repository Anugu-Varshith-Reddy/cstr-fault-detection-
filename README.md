# 🏭 CSTR Fault Detection: Real-Time Machine Learning DCS

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-0.24%2B-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-1.2%2B-darkblue?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.20%2B-lightblue?logo=numpy&logoColor=white)
![Accuracy](https://img.shields.io/badge/Model_Accuracy-99.44%25-brightgreen)

> **Developer:** Anugu Varshith Reddy | B.Tech Chemical Engineering, IIT Patna
>
> **Mission:** Bridging core Chemical Engineering first-principles with modern Machine Learning to detect and prevent catastrophic reactor failures before they happen.

---

## Executive Summary
Chemical plants operate 24/7. A single undetected fault—such as a failing feed pump or a broken cooling system—can quickly lead to hazardous runaway reactions, equipment damage, or millions of dollars in downtime. 

This project functions as a simulated **Distributed Control System (DCS)**. It continuously monitors reactor sensor data, instantly classifying whether a Continuous Stirred Tank Reactor (CSTR) is operating normally or experiencing a critical, time-sensitive fault.

---

## 🧪 First-Principles Engineering Model

Instead of relying on static, pre-existing lab data, the foundational dataset for this model was built entirely from scratch using core Chemical Engineering equations. 

The system models a CSTR undergoing a first-order, liquid-phase reaction ($A \rightarrow B$).

**Steady-State Material Balance (Design Equation):**
$$C_a = \frac{C_{a0}}{1 + k \tau}$$

**Residence Time:**
$$\tau = \frac{V}{F}$$

**Arrhenius Kinetics (Temperature-Dependent Rate):**
$$k = A e^{\frac{-E_a}{RT}}$$

Using these governing equations, a **900-point dataset** was generated to simulate three distinct operational states:

| 🟢 State | ⚠️ Root Cause | 📊 Observable Sensor Effect |
| :--- | :--- | :--- |
| **Normal Operations** | Baseline conditions | Flow and temperature remain perfectly stable. |
| **Pump Failure** | Feed pump partially breaks | Flow rate ($F$) suddenly drops from ~1.0 to 0.1–0.3 L/min. |
| **Cooling Failure** | Cooling jacket system fails | Temperature ($T$) violently spikes from ~320 K to 360–400 K. |

---

## 🧠 Machine Learning Architecture

A **Random Forest Classifier** (an ensemble of 100 decision trees) was engineered to detect anomalies within the sensor data stream. The pipeline includes an 80/20 train/test split and utilizes `StandardScaler` for rigorous feature normalization.

### 📈 Performance Metrics
**Overall Model Accuracy: 99.44%**

| Condition | Samples | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Normal** | 500 | 0.99 | 1.00 | 1.00 |
| **Pump Fault** | 200 | 1.00 | 0.97 | 0.99 |
| **Cooling Fault** | 200 | 1.00 | 1.00 | 1.00 |

### 🔍 Feature Importance Analysis
By dissecting the model's decision pathways, I identified the most critical sensors for the plant control room to monitor:
1. **Exit Concentration ($C_a$):** 27.7%
2. **Conversion ($X$):** 24.9%
3. **Temperature ($T$):** 19.5%

---

## ⏱️ Real-Time DCS Prediction Demo

To ensure practical industry application, the model is programmed to process live, randomized sensor readings and output real-time condition predictions with confidence intervals—exactly how it would appear on a control room dashboard.

```text
[LIVE DCS FEED]
T = 320 K, F = 1.00 L/min  -->  ✅ NORMAL (100% confidence)
T = 318 K, F = 0.15 L/min  -->  ⚠️ PUMP FAULT DETECTED (100% confidence)
T = 385 K, F = 1.00 L/min  -->  🚨 COOLING FAULT DETECTED (100% confidence)
