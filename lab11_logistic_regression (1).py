# LAB 11 - LOGISTIC REGRESSION
# Run this file in VS Code. Keep both CSV files in the same folder as this .py file.
# The CSV datasets are synthetic practice data created for this lab.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# Common logistic regression functions
# ---------------------------------------------------------

def sigmoid(z):
    """Compute sigmoid for a number, vector, or matrix."""
    z = np.clip(z, -500, 500)  # avoids overflow in exp
    return 1 / (1 + np.exp(-z))


def compute_cost(X, y, w, b):
    """Logistic regression cost (cross-entropy)."""
    m = X.shape[0]
    predictions = sigmoid(X @ w + b)
    epsilon = 1e-15
    predictions = np.clip(predictions, epsilon, 1 - epsilon)
    cost = -np.mean(y * np.log(predictions) +
                    (1 - y) * np.log(1 - predictions))
    return cost


def compute_gradient(X, y, w, b):
    """Gradient of logistic regression cost."""
    m = X.shape[0]
    predictions = sigmoid(X @ w + b)
    errors = predictions - y
    dj_dw = (X.T @ errors) / m
    dj_db = np.sum(errors) / m
    return dj_db, dj_dw


def gradient_descent(X, y, w, b, alpha, iterations,
                     cost_function, gradient_function, lambda_=0):
    """Batch gradient descent; lambda_ is used for regularization."""
    for _ in range(iterations):
        dj_db, dj_dw = gradient_function(X, y, w, b)
        if lambda_ != 0:
            dj_dw = dj_dw + (lambda_ / X.shape[0]) * w
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
    return w, b


def predict(X, w, b):
    """Return class 0 or 1 using a probability threshold of 0.5."""
    return (sigmoid(X @ w + b) >= 0.5).astype(int)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred) * 100


# ---------------------------------------------------------
# PART 1: Logistic Regression - University Admission
# ---------------------------------------------------------

print("\n========== PART 1: LOGISTIC REGRESSION ==========")

admission = pd.read_csv("admission_data.csv")
X_train = admission[["Exam1_Score", "Exam2_Score"]].to_numpy(dtype=float)
y_train = admission["Admitted"].to_numpy(dtype=float)

print("Dataset: admission_data.csv")
print("First five rows:\n", admission.head().to_string(index=False))
print("X shape:", X_train.shape)
print("y shape:", y_train.shape)
print("Training examples:", len(y_train))

# Visualize training examples
plt.figure(figsize=(7, 5))
plt.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1],
            marker="+", label="Admitted")
plt.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1],
            marker="o", label="Not admitted")
plt.xlabel("Exam 1 score")
plt.ylabel("Exam 2 score")
plt.title("University Admission Data")
plt.legend()
plt.tight_layout()
plt.show()

# Exercise 1: Sigmoid
print("\nExercise 1 - Sigmoid")
print("sigmoid(0) =", sigmoid(0))
print("sigmoid([-1, 0, 1, 2]) =", sigmoid(np.array([-1, 0, 1, 2])))

# Exercise 2: Cost function
initial_w = np.zeros(X_train.shape[1])
initial_b = 0.0
initial_cost = compute_cost(X_train, y_train, initial_w, initial_b)
print("\nExercise 2 - Cost")
print(f"Cost at initial w and b (zeros): {initial_cost:.3f}")

# Exercise 3: Gradient
dj_db, dj_dw = compute_gradient(X_train, y_train, initial_w, initial_b)
print("\nExercise 3 - Gradient")
print("dj_db at initial w and b (zeros):", round(float(dj_db), 6))
print("dj_dw at initial w and b (zeros):", dj_dw)

# Exercise 4: Learn parameters using gradient descent
# The exam scores are scaled to 0..1 to make gradient descent stable.
X_scaled = X_train / 100.0
w = np.zeros(X_scaled.shape[1])
b = 0.0
w, b = gradient_descent(
    X_scaled, y_train, w, b, alpha=0.1, iterations=10000,
    cost_function=compute_cost, gradient_function=compute_gradient
)
final_cost = compute_cost(X_scaled, y_train, w, b)
predictions = predict(X_scaled, w, b)

print("\nExercise 4 - Training and Prediction")
print("Learned w:", w)
print("Learned b:", round(float(b), 4))
print(f"Final cost: {final_cost:.4f}")
print(f"Training accuracy: {accuracy(y_train, predictions):.2f}%")
print("First 10 predictions:", predictions[:10])

# Plot linear decision boundary in original score coordinates
plt.figure(figsize=(7, 5))
plt.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1],
            marker="+", label="Admitted")
plt.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1],
            marker="o", label="Not admitted")
x_line = np.linspace(X_train[:, 0].min(), X_train[:, 0].max(), 200)
# w[0]*(Exam1/100) + w[1]*(Exam2/100) + b = 0
if abs(w[1]) > 1e-12:
    y_line = -(w[0] * (x_line / 100) + b) * 100 / w[1]
    plt.plot(x_line, y_line, label="Decision boundary")
plt.xlabel("Exam 1 score")
plt.ylabel("Exam 2 score")
plt.title("Logistic Regression Decision Boundary")
plt.legend()
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# PART 2: Regularized Logistic Regression - Microchip QA
# ---------------------------------------------------------

print("\n========== PART 2: REGULARIZED LOGISTIC REGRESSION ==========")

microchips = pd.read_csv("microchip_data.csv")
X_micro = microchips[["Microchip_Test1", "Microchip_Test2"]].to_numpy(dtype=float)
y_micro = microchips["Accepted"].to_numpy(dtype=float)

print("Dataset: microchip_data.csv")
print("First five rows:\n", microchips.head().to_string(index=False))
print("Original X shape:", X_micro.shape)
print("y shape:", y_micro.shape)
print("Training examples:", len(y_micro))

plt.figure(figsize=(7, 5))
plt.scatter(X_micro[y_micro == 1, 0], X_micro[y_micro == 1, 1],
            marker="+", label="Accepted")
plt.scatter(X_micro[y_micro == 0, 0], X_micro[y_micro == 0, 1],
            marker="o", label="Rejected")
plt.xlabel("Microchip Test 1")
plt.ylabel("Microchip Test 2")
plt.title("Microchip Quality Assurance Data")
plt.legend()
plt.tight_layout()
plt.show()


# Exercise 5: Feature mapping (two input features -> 27 features)
def map_feature(x1, x2):
    """Create polynomial features up to degree 6 (27 columns)."""
    x1 = np.asarray(x1).reshape(-1)
    x2 = np.asarray(x2).reshape(-1)
    features = []
    for degree in range(1, 7):
        for power_x2 in range(degree + 1):
            power_x1 = degree - power_x2
            features.append((x1 ** power_x1) * (x2 ** power_x2))
    return np.column_stack(features)


X_mapped = map_feature(X_micro[:, 0], X_micro[:, 1])
print("\nExercise 5 - Feature Mapping")
print("Shape after feature mapping:", X_mapped.shape)

# Exercise 6: Regularized cost and gradient
def compute_cost_reg(X, y, w, b, lambda_):
    m = X.shape[0]
    regularization_cost = (lambda_ / (2 * m)) * np.sum(w ** 2)
    return compute_cost(X, y, w, b) + regularization_cost


def compute_gradient_reg(X, y, w, b, lambda_):
    dj_db, dj_dw = compute_gradient(X, y, w, b)
    dj_dw = dj_dw + (lambda_ / X.shape[0]) * w
    return dj_db, dj_dw


print("\nExercise 6 - Regularized Cost and Gradient")
test_w = np.zeros(X_mapped.shape[1])
test_b = 0.0
lambda_ = 0.01
print(f"Regularized cost (initial parameters): "
      f"{compute_cost_reg(X_mapped, y_micro, test_w, test_b, lambda_):.4f}")
test_dj_db, test_dj_dw = compute_gradient_reg(
    X_mapped, y_micro, test_w, test_b, lambda_
)
print("Regularized dj_db:", round(float(test_dj_db), 6))
print("First four regularized dj_dw values:", test_dj_dw[:4])

# Exercise 7: Train regularized logistic regression
w_reg = np.zeros(X_mapped.shape[1])
b_reg = 0.0
w_reg = w_reg.astype(float)
for _ in range(12000):
    reg_dj_db, reg_dj_dw = compute_gradient_reg(
        X_mapped, y_micro, w_reg, b_reg, lambda_
    )
    w_reg -= 0.5 * reg_dj_dw
    b_reg -= 0.5 * reg_dj_db

reg_cost = compute_cost_reg(X_mapped, y_micro, w_reg, b_reg, lambda_)
micro_predictions = predict(X_mapped, w_reg, b_reg)

print("\nExercise 7 - Regularized Model Training")
print(f"Regularized final cost: {reg_cost:.4f}")
print("Learned bias:", round(float(b_reg), 4))

# Plot nonlinear decision boundary
plt.figure(figsize=(7, 5))
plt.scatter(X_micro[y_micro == 1, 0], X_micro[y_micro == 1, 1],
            marker="+", label="Accepted")
plt.scatter(X_micro[y_micro == 0, 0], X_micro[y_micro == 0, 1],
            marker="o", label="Rejected")
grid_x1 = np.linspace(X_micro[:, 0].min() - 0.1,
                      X_micro[:, 0].max() + 0.1, 250)
grid_x2 = np.linspace(X_micro[:, 1].min() - 0.1,
                      X_micro[:, 1].max() + 0.1, 250)
xx1, xx2 = np.meshgrid(grid_x1, grid_x2)
grid_points = map_feature(xx1.ravel(), xx2.ravel())
grid_probabilities = sigmoid(grid_points @ w_reg + b_reg).reshape(xx1.shape)
plt.contour(xx1, xx2, grid_probabilities, levels=[0.5])
plt.xlabel("Microchip Test 1")
plt.ylabel("Microchip Test 2")
plt.title("Regularized Logistic Regression Decision Boundary")
plt.legend()
plt.tight_layout()
plt.show()

# Exercise 8: Evaluate regularized model
print("\nExercise 8 - Evaluation")
print(f"Train Accuracy: {accuracy(y_micro, micro_predictions):.2f}%")
print("\nLab 11 completed successfully.")
