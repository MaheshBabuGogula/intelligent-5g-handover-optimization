
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ============================================================
# 1. CONFIGURATION
# ============================================================

np.random.seed(42)

SIM_TIME = 150
DT = 1.0

UE_SPEED = 10.0               # m/s (36 km/h)
UE_START = 0.0
UE_END = 1500.0

BS_POSITIONS = np.array([0.0, 500.0, 1000.0, 1500.0])
NUM_BS = len(BS_POSITIONS)

TX_POWER_DBM = 46.0
PATH_LOSS_EXP = 3.5
REFERENCE_DISTANCE = 10.0
REFERENCE_LOSS_DB = 80.0

NOISE_DBM = -100.0

HYSTERESIS_DB = 3.0
TTT = 3                      # Time-to-trigger in seconds
COOLDOWN = 5                 # Prevent rapid reverse handovers
DROP_THRESHOLD_DBM = -110.0

# ============================================================
# 2. UE MOBILITY MODEL
# ============================================================

time = np.arange(0, SIM_TIME, DT)

ue_position = UE_START + UE_SPEED * time
ue_position = np.clip(ue_position, UE_START, UE_END)

# ============================================================
# 3. RSRP CALCULATION
# ============================================================

def calculate_rsrp(position, bs_positions):
    """
    Calculate RSRP from every base station using a
    log-distance path loss model.
    """

    distance = np.abs(position - bs_positions)
    distance = np.maximum(distance, 1.0)

    path_loss = (
        REFERENCE_LOSS_DB
        + 10 * PATH_LOSS_EXP
        * np.log10(distance / REFERENCE_DISTANCE)
    )

    shadowing = np.random.normal(0, 2.0, len(bs_positions))

    rsrp = TX_POWER_DBM - path_loss + shadowing

    return rsrp


rsrp_data = np.array([
    calculate_rsrp(pos, BS_POSITIONS)
    for pos in ue_position
])

# ============================================================
# 4. SINR CALCULATION
# ============================================================

def calculate_sinr(rsrp):
    """
    SINR = Signal / (Interference + Noise)
    """

    sinr_values = []

    for serving_index in range(len(rsrp)):

        signal_mw = 10 ** (rsrp[serving_index] / 10)

        interference_db = np.delete(rsrp, serving_index)
        interference_mw = np.sum(10 ** (interference_db / 10))

        noise_mw = 10 ** (NOISE_DBM / 10)

        sinr_linear = signal_mw / (interference_mw + noise_mw)

        sinr_db = 10 * np.log10(sinr_linear)

        sinr_values.append(sinr_db)

    return np.array(sinr_values)


sinr_data = np.array([
    calculate_sinr(r)
    for r in rsrp_data
])

# ============================================================
# 5. MACHINE LEARNING DATASET GENERATION
# ============================================================

def create_training_dataset(samples=6000):

    X = []
    y = []

    for _ in range(samples):

        serving_rsrp = np.random.uniform(-115, -65)

        target_rsrp = serving_rsrp + np.random.uniform(-5, 15)

        serving_sinr = np.random.uniform(-5, 25)

        target_sinr = np.random.uniform(-5, 30)

        rsrp_difference = target_rsrp - serving_rsrp
        sinr_difference = target_sinr - serving_sinr

        # Positive label:
        # Target cell is stronger and serving cell is degrading.

        label = int(
            rsrp_difference > HYSTERESIS_DB
            and serving_rsrp < -85
            and sinr_difference > 0
        )

        features = [
            serving_rsrp,
            target_rsrp,
            rsrp_difference,
            serving_sinr,
            target_sinr,
            sinr_difference
        ]

        X.append(features)
        y.append(label)

    return np.array(X), np.array(y)


X_train, y_train = create_training_dataset()

# ============================================================
# 6. FEATURE NORMALIZATION
# ============================================================

feature_mean = X_train.mean(axis=0)
feature_std = X_train.std(axis=0) + 1e-8

X_norm = (X_train - feature_mean) / feature_std

# Add bias term
X_norm = np.column_stack([
    np.ones(len(X_norm)),
    X_norm
])

# ============================================================
# 7. LOGISTIC REGRESSION USING SCIPY
# ============================================================

def sigmoid(z):
    z = np.clip(z, -40, 40)
    return 1.0 / (1.0 + np.exp(-z))


def loss_function(theta, X, y):

    predictions = sigmoid(X @ theta)

    epsilon = 1e-9

    loss = -np.mean(
        y * np.log(predictions + epsilon)
        + (1 - y) * np.log(1 - predictions + epsilon)
    )

    # L2 regularization
    loss += 0.001 * np.sum(theta[1:] ** 2)

    return loss


initial_theta = np.zeros(X_norm.shape[1])

result = minimize(
    loss_function,
    initial_theta,
    args=(X_norm, y_train),
    method="L-BFGS-B"
)

theta = result.x

print("ML model trained")
print("Optimization successful:", result.success)
print("Training loss:", result.fun)

# ============================================================
# 8. ML HANDOVER PREDICTION
# ============================================================

def predict_handover_probability(features):

    features = np.array(features)

    normalized = (features - feature_mean) / feature_std

    model_input = np.insert(normalized, 0, 1.0)

    probability = sigmoid(model_input @ theta)

    return float(probability)


# ============================================================
# 9. HANDOVER SIMULATION
# ============================================================

serving_bs = 0

handover_events = []
serving_history = []
probability_history = []
drop_events = []

candidate_timer = 0
last_handover_time = -COOLDOWN

for i in range(len(time)):

    current_time = time[i]
    current_rsrp = rsrp_data[i]
    current_sinr = sinr_data[i]

    serving_signal = current_rsrp[serving_bs]
    serving_sinr = current_sinr[serving_bs]

    # Find the strongest alternative base station
    alternatives = np.delete(np.arange(NUM_BS), serving_bs)

    target_bs = alternatives[
        np.argmax(current_rsrp[alternatives])
    ]

    target_signal = current_rsrp[target_bs]
    target_sinr = current_sinr[target_bs]

    # ML feature vector
    features = [
        serving_signal,
        target_signal,
        target_signal - serving_signal,
        serving_sinr,
        target_sinr,
        target_sinr - serving_sinr
    ]

    probability = predict_handover_probability(features)

    probability_history.append(probability)

    # Handover condition
    condition = (
        probability > 0.60
        and target_signal > serving_signal + HYSTERESIS_DB
        and serving_signal < -85
        and target_sinr > serving_sinr
    )

    if condition:
        candidate_timer += DT
    else:
        candidate_timer = 0

    # Apply TTT and cooldown
    if (
        candidate_timer >= TTT
        and current_time - last_handover_time >= COOLDOWN
    ):

        previous_bs = serving_bs
        serving_bs = target_bs

        handover_events.append(
            (current_time, previous_bs, serving_bs)
        )

        last_handover_time = current_time
        candidate_timer = 0

    serving_history.append(serving_bs)

    # Call-drop detection
    if serving_signal < DROP_THRESHOLD_DBM:
        drop_events.append(current_time)

# ============================================================
# 10. PERFORMANCE SUMMARY
# ============================================================

serving_history = np.array(serving_history)

print("\n========== 5G HANDOVER RESULTS ==========")
print("Total simulation time:", SIM_TIME, "seconds")
print("UE speed:", UE_SPEED, "m/s")
print("Number of gNodeBs:", NUM_BS)
print("Total handovers:", len(handover_events))
print("Potential drop samples:", len(drop_events))
print("Average ML probability:",
      round(np.mean(probability_history), 3))

print("\nHandover events:")
for event in handover_events:
    print(
        f"Time {event[0]:.1f}s: "
        f"gNodeB {event[1]} -> gNodeB {event[2]}"
    )

# ============================================================
# 11. VISUALIZATION
# ============================================================

plt.figure(figsize=(12, 6))

for bs in range(NUM_BS):
    plt.plot(
        time,
        rsrp_data[:, bs],
        label=f"gNodeB {bs} RSRP"
    )

plt.xlabel("Time (seconds)")
plt.ylabel("RSRP (dBm)")
plt.title("5G UE Mobility - RSRP from Multiple gNodeBs")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# UE movement and base stations
plt.figure(figsize=(12, 4))

plt.plot(time, ue_position, label="UE Position")
for bs_pos in BS_POSITIONS:
    plt.axhline(bs_pos, linestyle="--", alpha=0.5)

plt.xlabel("Time (seconds)")
plt.ylabel("Position (meters)")
plt.title("UE Mobility and gNodeB Locations")
plt.grid(True)
plt.tight_layout()
plt.show()

# SINR of serving base station
serving_sinr_history = np.array([
    sinr_data[i, serving_history[i]]
    for i in range(len(time))
])

plt.figure(figsize=(12, 5))
plt.plot(time, serving_sinr_history, label="Serving SINR")
plt.xlabel("Time (seconds)")
plt.ylabel("SINR (dB)")
plt.title("Serving Cell SINR During Mobility")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ML handover probability
plt.figure(figsize=(12, 4))
plt.plot(time, probability_history, label="Handover Probability")
plt.axhline(0.60, linestyle="--", label="Decision Threshold")

plt.xlabel("Time (seconds)")
plt.ylabel("Probability")
plt.title("ML-Based Handover Prediction")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Serving gNodeB timeline
plt.figure(figsize=(12, 4))
plt.step(time, serving_history, where="post")
plt.xlabel("Time (seconds)")
plt.ylabel("Serving gNodeB ID")
plt.title("Intelligent 5G Handover Timeline")
plt.yticks(range(NUM_BS))
plt.grid(True)
plt.tight_layout()
plt.show()
