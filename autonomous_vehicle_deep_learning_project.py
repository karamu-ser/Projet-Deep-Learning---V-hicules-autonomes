# Projet Deep Learning - Véhicules autonomes


# ==============================================================================
# Installation et imports
# ==============================================================================
# Dans Google Colab, si nécessaire :
# !pip install numpy pandas matplotlib scikit-learn tensorflow -q

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import heapq

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# TensorFlow est utilisé pour le réseau de neurones de décision.
# Si TensorFlow n'est pas installé localement, il est possible d'utiliser Google Colab.
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

np.random.seed(42)
tf.random.set_seed(42)


# ==============================================================================
# Partie 1 - Simulation de données de conduite
# ==============================================================================
ACTIONS = np.array(["STOP", "SLOW", "KEEP", "ACCELERATE", "CHANGE_LEFT", "CHANGE_RIGHT"])
ACTION_TO_ID = {name: i for i, name in enumerate(ACTIONS)}
ID_TO_ACTION = {i: name for name, i in ACTION_TO_ID.items()}

def generate_driving_data(n=8000, seed=42):
    rng = np.random.default_rng(seed)
    obstacle_distance = rng.uniform(2, 120, n)             # distance obstacle en mètres
    speed = rng.uniform(0, 130, n)                         # vitesse en km/h
    traffic_light = rng.integers(0, 3, n)                  # 0=vert, 1=orange, 2=rouge
    pedestrian = rng.binomial(1, 0.12, n)                  # piéton détecté ou non
    lane_offset = rng.normal(0, 0.65, n).clip(-1.8, 1.8)   # décalage par rapport au centre de voie
    front_car_speed = rng.uniform(0, 120, n)               # vitesse voiture devant

    labels = []
    for d, v, light, ped, offset, front_v in zip(
        obstacle_distance, speed, traffic_light, pedestrian, lane_offset, front_car_speed
    ):
        if light == 2 or (ped == 1 and d < 35) or d < 15:
            labels.append("STOP")
        elif light == 1 or d < 35 or v > 105 or (front_v + 15 < v and d < 55):
            labels.append("SLOW")
        elif offset > 0.75:
            labels.append("CHANGE_LEFT")
        elif offset < -0.75:
            labels.append("CHANGE_RIGHT")
        elif light == 0 and d > 70 and v < 75 and front_v > v:
            labels.append("ACCELERATE")
        else:
            labels.append("KEEP")

    X = pd.DataFrame({
        "obstacle_distance_m": obstacle_distance,
        "speed_kmh": speed,
        "traffic_light": traffic_light,
        "pedestrian_detected": pedestrian,
        "lane_offset_m": lane_offset,
        "front_car_speed_kmh": front_car_speed,
    })
    y = np.array(labels)
    return X, y

X, y = generate_driving_data()
print(X.head())
print("Distribution des actions :")
print(pd.Series(y).value_counts())

plt.figure(figsize=(8, 4))
pd.Series(y).value_counts().reindex(ACTIONS).plot(kind="bar")
plt.title("Distribution des actions simulées")
plt.ylabel("Nombre d'exemples")
plt.grid(axis="y", alpha=0.3)
plt.show()


# ==============================================================================
# Partie 2 - Réseau de neurones pour la prise de décision
# ==============================================================================
# Encodage des labels
labels_int = np.array([ACTION_TO_ID[a] for a in y])
y_cat = to_categorical(labels_int, num_classes=len(ACTIONS))

X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.25, random_state=42, stratify=labels_int
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = Sequential([
    Dense(64, activation="relu", input_shape=(X_train_s.shape[1],)),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(len(ACTIONS), activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(
    X_train_s, y_train,
    epochs=25,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

loss, acc = model.evaluate(X_test_s, y_test, verbose=0)
print(f"Test accuracy : {acc:.4f}")

# Courbes d'apprentissage
plt.figure(figsize=(8, 4))
plt.plot(history.history["accuracy"], label="Train accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.title("Courbe d'accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="Train loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.title("Courbe de perte")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# Matrice de confusion
proba = model.predict(X_test_s)
y_pred_id = np.argmax(proba, axis=1)
y_true_id = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true_id, y_pred_id)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=ACTIONS)
fig, ax = plt.subplots(figsize=(9, 8))
disp.plot(ax=ax, xticks_rotation=45)
plt.title("Matrice de confusion - décision autonome")
plt.show()

print(classification_report(y_true_id, y_pred_id, target_names=ACTIONS))


# ==============================================================================
# Partie 3 - Simulation de perception
# ==============================================================================
# Cette partie représente une perception simplifiée : voie + objets détectés.
# Dans un vrai véhicule autonome, on utiliserait des CNN, YOLO, Mask R-CNN, LiDAR, etc.

plt.figure(figsize=(10, 5))
ax = plt.gca()
ax.set_facecolor("lightgray")

road = plt.Polygon([[0, 0], [10, 0], [6, 5], [4, 5]], closed=True, color="dimgray")
ax.add_patch(road)

# Lignes de voie
ax.plot([4.7, 5.0], [0, 5], linestyle="--", linewidth=3)
ax.plot([5.3, 5.0], [0, 5], linestyle="--", linewidth=3)

# Boîtes de détection simulées
objects = [
    (4.2, 2.4, 0.8, 0.55, "voiture 0.91"),
    (5.3, 3.1, 0.75, 0.5, "voiture 0.87"),
    (6.3, 1.35, 0.25, 0.65, "piéton 0.78"),
]

for x0, y0, w, h, label in objects:
    ax.add_patch(plt.Rectangle((x0, y0), w, h, fill=False, linewidth=2))
    ax.text(x0 + w/2, y0 + h + 0.1, label, ha="center", fontsize=10)

ax.text(1, 4.5, "Perception simulée : voie + objets détectés", fontsize=14, fontweight="bold")
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")
plt.show()


# ==============================================================================
# Partie 4 - Navigation avec A*
# ==============================================================================
def astar(grid, start, goal):
    rows, cols = grid.shape

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    open_set = [(0, start)]
    came_from = {}
    g_score = {start: 0}
    visited = set()

    while open_set:
        _, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]

        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nr, nc = current[0] + dr, current[1] + dc
            neighbor = (nr, nc)
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                tentative_g = g_score[current] + 1
                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, neighbor))
    return []

# Carte : 0 = libre, 1 = obstacle
grid = np.zeros((15, 20), dtype=int)
grid[4:12, 7] = 1
grid[2:9, 13] = 1
grid[10, 10:17] = 1
grid[7, 2:6] = 1

start = (13, 1)
goal = (1, 18)
path = astar(grid, start, goal)

plt.figure(figsize=(10, 6))
plt.imshow(grid, cmap="Greys")
if path:
    rows = [p[0] for p in path]
    cols = [p[1] for p in path]
    plt.plot(cols, rows, linewidth=3, marker="o", markersize=3, label="Trajectoire")
plt.scatter([start[1]], [start[0]], s=150, marker="s", label="Départ")
plt.scatter([goal[1]], [goal[0]], s=150, marker="*", label="Destination")
plt.title("Navigation : planification de trajectoire avec A*")
plt.xlabel("Colonnes")
plt.ylabel("Lignes")
plt.legend()
plt.grid(alpha=0.2)
plt.show()


# ==============================================================================
# Partie 5 - Test d’un scénario réel
# ==============================================================================
def predict_action(obstacle_distance_m, speed_kmh, traffic_light, pedestrian_detected, lane_offset_m, front_car_speed_kmh):
    sample = pd.DataFrame([{
        "obstacle_distance_m": obstacle_distance_m,
        "speed_kmh": speed_kmh,
        "traffic_light": traffic_light,
        "pedestrian_detected": pedestrian_detected,
        "lane_offset_m": lane_offset_m,
        "front_car_speed_kmh": front_car_speed_kmh,
    }])
    sample_scaled = scaler.transform(sample)
    prob = model.predict(sample_scaled, verbose=0)[0]
    action_id = int(np.argmax(prob))
    return ACTIONS[action_id], prob

scenarios = [
    {
        "obstacle_distance_m": 12,
        "speed_kmh": 55,
        "traffic_light": 0,
        "pedestrian_detected": 0,
        "lane_offset_m": 0.1,
        "front_car_speed_kmh": 40,
    },
    {
        "obstacle_distance_m": 80,
        "speed_kmh": 45,
        "traffic_light": 0,
        "pedestrian_detected": 0,
        "lane_offset_m": 0.0,
        "front_car_speed_kmh": 70,
    },
    {
        "obstacle_distance_m": 50,
        "speed_kmh": 80,
        "traffic_light": 2,
        "pedestrian_detected": 0,
        "lane_offset_m": 0.1,
        "front_car_speed_kmh": 50,
    },
    {
        "obstacle_distance_m": 90,
        "speed_kmh": 60,
        "traffic_light": 0,
        "pedestrian_detected": 0,
        "lane_offset_m": 1.1,
        "front_car_speed_kmh": 65,
    },
]

for i, s in enumerate(scenarios, start=1):
    action, prob = predict_action(**s)
    print(f"Scénario {i} : {s}")
    print("Action prédite :", action)
    print("Probabilités :", dict(zip(ACTIONS, np.round(prob, 3))))
    print("-" * 70)
