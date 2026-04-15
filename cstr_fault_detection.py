# =============================================================
# CSTR FAULT DETECTION USING MACHINE LEARNING
# Author: Anugu Varshith Reddy | IIT Patna | B.Tech ChE
# =============================================================
# WHAT THIS PROJECT DOES:
# Simulates a Continuous Stirred Tank Reactor (CSTR)
# Generates data under normal and fault conditions
# Trains an ML model to detect faults from sensor readings
# Plots results like a real research paper
# =============================================================

# ---- STEP 0: INSTALL LIBRARIES (run this once in terminal) ----
# pip install numpy matplotlib scikit-learn pandas seaborn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  CSTR FAULT DETECTION PROJECT")
print("  IIT Delhi SRFP 2026 - Anugu Varshith Reddy")
print("=" * 60)


# =============================================================
# SECTION 1: CSTR PHYSICS (This is your CRE knowledge in code)
# =============================================================

# WHAT IS A CSTR?
# Imagine a tank with a stirrer inside. You pour reactant A
# into it continuously. Inside, A reacts to form product B.
# You take product out continuously. The stirrer keeps
# everything perfectly mixed inside. That's a CSTR.

# THE REACTION: A --> B  (first order, liquid phase)

# DESIGN EQUATION (from your CRE textbook):
# At steady state:  Ca = Ca0 / (1 + k * tau)
# where:
#   Ca  = exit concentration of A (mol/L)
#   Ca0 = inlet concentration of A (mol/L)
#   k   = rate constant (1/min) -- depends on temperature
#   tau = residence time = V/F (min)
#   V   = volume of reactor (L)
#   F   = volumetric flow rate (L/min)

# RATE CONSTANT from Arrhenius equation (from your Thermodynamics):
# k = A_freq * exp(-Ea / (R * T))
# where:
#   A_freq = pre-exponential factor
#   Ea     = activation energy (J/mol)
#   R      = 8.314 J/(mol.K)
#   T      = temperature in Kelvin

# FIXED REACTOR PARAMETERS
V      = 100.0    # Reactor volume in Litres
A_freq = 1e8      # Pre-exponential factor (1/min)
Ea     = 50000.0  # Activation energy (J/mol)
R      = 8.314    # Gas constant (J/mol.K)

def rate_constant(T):
    """
    Calculates rate constant k using Arrhenius equation.
    Input:  T = temperature in Kelvin
    Output: k = rate constant (1/min)
    """
    k = A_freq * np.exp(-Ea / (R * T))
    return k

def simulate_cstr(T, F, Ca0):
    """
    Simulates CSTR steady state.
    Inputs:
        T   = Temperature (K)
        F   = Flow rate (L/min)
        Ca0 = Inlet concentration (mol/L)
    Outputs:
        Ca         = Exit concentration (mol/L)
        conversion = Fractional conversion of A
        tau        = Residence time (min)
    """
    tau = V / F                      # Residence time
    k   = rate_constant(T)           # Rate constant at T
    Ca  = Ca0 / (1 + k * tau)       # CSTR design equation
    conversion = (Ca0 - Ca) / Ca0   # Conversion X
    return Ca, conversion, tau

# Quick test -- let's check our simulation works
print("\n[TEST] Normal CSTR at T=320K, F=1.0 L/min, Ca0=1.0 mol/L:")
Ca_test, X_test, tau_test = simulate_cstr(T=320, F=1.0, Ca0=1.0)
print(f"  Exit concentration Ca = {Ca_test:.4f} mol/L")
print(f"  Conversion X          = {X_test:.4f} ({X_test*100:.1f}%)")
print(f"  Residence time tau    = {tau_test:.1f} min")


# =============================================================
# SECTION 2: DATA GENERATION
# =============================================================
# We simulate 3 conditions:
#   Label 0 = Normal operation
#   Label 1 = Fault Type 1: Pump failure (low flow rate)
#   Label 2 = Fault Type 2: Cooling failure (high temperature)

np.random.seed(42)   # For reproducibility

# ------ NORMAL OPERATING CONDITIONS ------
# Temperature:  310 to 330 K  (normal range)
# Flow rate F:  0.8 to 1.2 L/min (normal)
# Ca0:          0.9 to 1.1 mol/L (normal)
n_normal = 500

T_normal   = np.random.uniform(310, 330, n_normal)
F_normal   = np.random.uniform(0.8, 1.2, n_normal)
Ca0_normal = np.random.uniform(0.9, 1.1, n_normal)

# Add sensor noise (real sensors always have noise)
noise_T   = np.random.normal(0, 0.5, n_normal)   # ±0.5 K noise
noise_F   = np.random.normal(0, 0.01, n_normal)  # ±0.01 L/min noise
noise_Ca0 = np.random.normal(0, 0.01, n_normal)

T_normal   += noise_T
F_normal   += noise_F
Ca0_normal += noise_Ca0

# Calculate CSTR output for each normal condition
Ca_normal   = np.zeros(n_normal)
X_normal    = np.zeros(n_normal)
tau_normal  = np.zeros(n_normal)
for i in range(n_normal):
    Ca_normal[i], X_normal[i], tau_normal[i] = simulate_cstr(
        T_normal[i], F_normal[i], Ca0_normal[i])

labels_normal = np.zeros(n_normal, dtype=int)   # label = 0

print(f"\n[DATA] Normal data: {n_normal} samples generated")
print(f"  Avg conversion = {X_normal.mean()*100:.1f}%")


# ------ FAULT TYPE 1: PUMP FAILURE ------
# Feed pump partially fails --> flow rate drops sharply
# F drops from normal 0.8-1.2 to very low 0.1-0.3 L/min
# This means residence time tau increases a lot
# Chemical effect: higher conversion (reactor fills up more)
# Process safety issue: reactor may overflow

n_fault1 = 200
T_f1     = np.random.uniform(310, 330, n_fault1)   # Temperature stays same
F_f1     = np.random.uniform(0.1, 0.3, n_fault1)   # FAULT: very low flow
Ca0_f1   = np.random.uniform(0.9, 1.1, n_fault1)

# Add sensor noise
T_f1   += np.random.normal(0, 0.5, n_fault1)
F_f1   += np.random.normal(0, 0.01, n_fault1)
Ca0_f1 += np.random.normal(0, 0.01, n_fault1)

Ca_f1  = np.zeros(n_fault1)
X_f1   = np.zeros(n_fault1)
tau_f1 = np.zeros(n_fault1)
for i in range(n_fault1):
    Ca_f1[i], X_f1[i], tau_f1[i] = simulate_cstr(T_f1[i], F_f1[i], Ca0_f1[i])

labels_f1 = np.ones(n_fault1, dtype=int)   # label = 1

print(f"\n[DATA] Fault 1 (Pump failure): {n_fault1} samples generated")
print(f"  Avg flow rate = {F_f1.mean():.2f} L/min (normal: ~1.0)")
print(f"  Avg conversion = {X_f1.mean()*100:.1f}% (higher due to low flow)")


# ------ FAULT TYPE 2: COOLING FAILURE ------
# Cooling system fails --> temperature spikes up
# T rises from normal 310-330 K to high 360-400 K
# Chemical effect: rate constant k increases exponentially
# This can cause runaway reaction -- very dangerous!

n_fault2 = 200
T_f2     = np.random.uniform(360, 400, n_fault2)   # FAULT: very high temp
F_f2     = np.random.uniform(0.8, 1.2, n_fault2)   # Flow stays normal
Ca0_f2   = np.random.uniform(0.9, 1.1, n_fault2)

T_f2   += np.random.normal(0, 0.5, n_fault2)
F_f2   += np.random.normal(0, 0.01, n_fault2)
Ca0_f2 += np.random.normal(0, 0.01, n_fault2)

Ca_f2  = np.zeros(n_fault2)
X_f2   = np.zeros(n_fault2)
tau_f2 = np.zeros(n_fault2)
for i in range(n_fault2):
    Ca_f2[i], X_f2[i], tau_f2[i] = simulate_cstr(T_f2[i], F_f2[i], Ca0_f2[i])

labels_f2 = np.full(n_fault2, 2, dtype=int)   # label = 2

print(f"\n[DATA] Fault 2 (Cooling failure): {n_fault2} samples generated")
print(f"  Avg temperature = {T_f2.mean():.1f} K (normal: ~320 K)")
print(f"  Avg conversion  = {X_f2.mean()*100:.1f}% (near complete due to high T)")


# =============================================================
# SECTION 3: BUILD THE DATASET
# =============================================================

# Stack all arrays together (combine normal + 2 faults)
T_all   = np.concatenate([T_normal,   T_f1,   T_f2])
F_all   = np.concatenate([F_normal,   F_f1,   F_f2])
Ca0_all = np.concatenate([Ca0_normal, Ca0_f1, Ca0_f2])
Ca_all  = np.concatenate([Ca_normal,  Ca_f1,  Ca_f2])
X_all   = np.concatenate([X_normal,   X_f1,   X_f2])
tau_all = np.concatenate([tau_normal, tau_f1, tau_f2])
labels  = np.concatenate([labels_normal, labels_f1, labels_f2])

# Create a DataFrame (like an Excel table in Python)
df = pd.DataFrame({
    'Temperature_K'   : T_all,
    'FlowRate_Lmin'   : F_all,
    'Ca0_molL'        : Ca0_all,
    'Ca_molL'         : Ca_all,
    'Conversion'      : X_all,
    'ResidenceTime_min': tau_all,
    'Label'           : labels   # 0=Normal, 1=Pump Fault, 2=Cooling Fault
})

# Shuffle the dataset randomly
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n[DATASET] Total samples: {len(df)}")
print(f"  Label 0 (Normal):         {(df.Label==0).sum()} samples")
print(f"  Label 1 (Pump failure):   {(df.Label==1).sum()} samples")
print(f"  Label 2 (Cooling failure):{(df.Label==2).sum()} samples")
print("\nFirst 5 rows of dataset:")
print(df.head().to_string())

# Save dataset as CSV
df.to_csv('cstr_dataset.csv', index=False)
print("\n[SAVED] Dataset saved to cstr_dataset.csv")


# =============================================================
# SECTION 4: TRAIN THE ML MODEL
# =============================================================

# Features (X) = what the model sees (sensor readings)
# Target (y)   = what we want to predict (normal or which fault)

features = ['Temperature_K', 'FlowRate_Lmin', 'Ca0_molL',
            'Ca_molL', 'Conversion', 'ResidenceTime_min']

X = df[features].values
y = df['Label'].values

# Split into training set (80%) and testing set (20%)
# Training set = model learns from this
# Testing set  = model is tested on data it has NEVER seen
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\n[ML] Training samples: {len(X_train)}")
print(f"[ML] Testing samples:  {len(X_test)}")

# Scale features (makes all variables same range, helps ML)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# RANDOM FOREST CLASSIFIER
# Think of it as: 100 decision trees each voting on the answer
# Majority vote wins. Very robust and accurate.
model = RandomForestClassifier(
    n_estimators=100,    # 100 decision trees
    max_depth=10,        # Each tree can be max 10 levels deep
    random_state=42
)

print("\n[ML] Training Random Forest model...")
model.fit(X_train_scaled, y_train)
print("[ML] Training complete!")

# Predict on test set
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n[RESULTS] Model Accuracy: {accuracy*100:.2f}%")
print("\n[RESULTS] Detailed Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=['Normal', 'Pump Fault', 'Cooling Fault']))

# Feature importance: which sensor matters most?
importance = model.feature_importances_
feat_imp = pd.DataFrame({
    'Feature': features,
    'Importance': importance
}).sort_values('Importance', ascending=False)
print("\n[RESULTS] Feature Importances:")
print(feat_imp.to_string(index=False))


# =============================================================
# SECTION 5: PLOTS (5 publication-quality plots)
# =============================================================

print("\n[PLOTS] Generating all plots...")

label_names  = {0: 'Normal', 1: 'Pump Fault', 2: 'Cooling Fault'}
colors       = {0: '#2196F3', 1: '#FF5722', 2: '#4CAF50'}
color_list   = [colors[l] for l in df['Label']]

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('CSTR Fault Detection — ML Analysis\nAnugu Varshith Reddy | IIT Patna | SRFP 2026',
             fontsize=14, fontweight='bold', y=1.01)


# --- PLOT 1: Temperature vs Flow Rate (scatter, colored by label) ---
ax1 = axes[0, 0]
for label, name in label_names.items():
    mask = df['Label'] == label
    ax1.scatter(df.loc[mask, 'Temperature_K'],
                df.loc[mask, 'FlowRate_Lmin'],
                c=colors[label], label=name, alpha=0.6, s=20)
ax1.set_xlabel('Temperature (K)', fontsize=11)
ax1.set_ylabel('Flow Rate (L/min)', fontsize=11)
ax1.set_title('Temperature vs Flow Rate\n(coloured by condition)', fontsize=11)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)


# --- PLOT 2: Conversion distribution for each condition ---
ax2 = axes[0, 1]
for label, name in label_names.items():
    mask = df['Label'] == label
    ax2.hist(df.loc[mask, 'Conversion'], bins=30,
             alpha=0.6, label=name, color=colors[label], edgecolor='white')
ax2.set_xlabel('Fractional Conversion X', fontsize=11)
ax2.set_ylabel('Count', fontsize=11)
ax2.set_title('Conversion Distribution\nfor Each Condition', fontsize=11)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)


# --- PLOT 3: Residence Time vs Ca_exit ---
ax3 = axes[0, 2]
for label, name in label_names.items():
    mask = df['Label'] == label
    ax3.scatter(df.loc[mask, 'ResidenceTime_min'],
                df.loc[mask, 'Ca_molL'],
                c=colors[label], label=name, alpha=0.6, s=20)
ax3.set_xlabel('Residence Time τ (min)', fontsize=11)
ax3.set_ylabel('Exit Concentration Ca (mol/L)', fontsize=11)
ax3.set_title('Residence Time vs Exit Concentration', fontsize=11)
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)
ax3.set_xlim(0, 300)


# --- PLOT 4: Confusion Matrix ---
ax4 = axes[1, 0]
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4,
            xticklabels=list(label_names.values()),
            yticklabels=list(label_names.values()),
            linewidths=0.5)
ax4.set_xlabel('Predicted Label', fontsize=11)
ax4.set_ylabel('True Label', fontsize=11)
ax4.set_title(f'Confusion Matrix\nAccuracy = {accuracy*100:.1f}%', fontsize=11)
ax4.tick_params(axis='x', rotation=15)
ax4.tick_params(axis='y', rotation=0)


# --- PLOT 5: Feature Importance ---
ax5 = axes[1, 1]
feat_sorted = feat_imp.sort_values('Importance', ascending=True)
bars = ax5.barh(feat_sorted['Feature'], feat_sorted['Importance'],
                color='#7B1FA2', alpha=0.8, edgecolor='white')
ax5.set_xlabel('Importance Score', fontsize=11)
ax5.set_title('Feature Importance\n(which sensor matters most?)', fontsize=11)
ax5.grid(True, alpha=0.3, axis='x')
for bar, val in zip(bars, feat_sorted['Importance']):
    ax5.text(val + 0.002, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=8)


# --- PLOT 6: Arrhenius curve (rate constant vs temperature) ---
ax6 = axes[1, 2]
T_range = np.linspace(290, 420, 200)
k_range = rate_constant(T_range)
ax6.plot(T_range, k_range, 'b-', linewidth=2.5)
ax6.axvspan(310, 330, alpha=0.15, color='green', label='Normal zone')
ax6.axvspan(360, 400, alpha=0.15, color='red',   label='Cooling fault zone')
ax6.set_xlabel('Temperature (K)', fontsize=11)
ax6.set_ylabel('Rate Constant k (1/min)', fontsize=11)
ax6.set_title('Arrhenius Equation: k vs T\n(exponential sensitivity)', fontsize=11)
ax6.legend(fontsize=9)
ax6.grid(True, alpha=0.3)


plt.tight_layout()
plt.savefig('cstr_fault_detection_results.png', dpi=150,
            bbox_inches='tight', facecolor='white')
print("[SAVED] Plot saved as cstr_fault_detection_results.png")
plt.show()


# =============================================================
# SECTION 6: TEST THE MODEL ON NEW SENSOR READINGS
# =============================================================
# This simulates what would happen in a real plant:
# Sensor readings come in → model predicts condition instantly

print("\n" + "="*60)
print("  REAL-TIME PREDICTION DEMO")
print("="*60)

def predict_condition(T, F, Ca0):
    """
    Given sensor readings, predict if reactor is normal or faulty.
    This is what would run in a real industrial control system.
    """
    Ca, X, tau = simulate_cstr(T, F, Ca0)
    sensor_reading = np.array([[T, F, Ca0, Ca, X, tau]])
    sensor_scaled  = scaler.transform(sensor_reading)
    prediction     = model.predict(sensor_scaled)[0]
    probabilities  = model.predict_proba(sensor_scaled)[0]
    return prediction, probabilities, Ca, X

# Test case 1: Normal operation
p, probs, Ca, X = predict_condition(T=320, F=1.0, Ca0=1.0)
print(f"\nTest 1 — Normal conditions (T=320K, F=1.0, Ca0=1.0):")
print(f"  Prediction: {label_names[p]}")
print(f"  Confidence: Normal={probs[0]:.0%}, Pump={probs[1]:.0%}, Cooling={probs[2]:.0%}")
print(f"  Ca={Ca:.4f} mol/L, Conversion={X*100:.1f}%")

# Test case 2: Pump failure
p, probs, Ca, X = predict_condition(T=318, F=0.15, Ca0=1.0)
print(f"\nTest 2 — Pump failure (T=318K, F=0.15 L/min, Ca0=1.0):")
print(f"  Prediction: {label_names[p]}")
print(f"  Confidence: Normal={probs[0]:.0%}, Pump={probs[1]:.0%}, Cooling={probs[2]:.0%}")
print(f"  Ca={Ca:.4f} mol/L, Conversion={X*100:.1f}%")

# Test case 3: Cooling failure
p, probs, Ca, X = predict_condition(T=385, F=1.0, Ca0=1.0)
print(f"\nTest 3 — Cooling failure (T=385K, F=1.0, Ca0=1.0):")
print(f"  Prediction: {label_names[p]}")
print(f"  Confidence: Normal={probs[0]:.0%}, Pump={probs[1]:.0%}, Cooling={probs[2]:.0%}")
print(f"  Ca={Ca:.4f} mol/L, Conversion={X*100:.1f}%")


print("\n" + "="*60)
print("  PROJECT COMPLETE — FILES GENERATED:")
print("  1. cstr_dataset.csv              (your simulation data)")
print("  2. cstr_fault_detection_results.png (all 6 plots)")
print("="*60)
print("\nNext step: Upload both files + this .py file to GitHub!")
