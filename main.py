"""
Student Assignment Score Predictor
-----------------------------------
Uses a Linear Regression model to predict student assignment scores
based on study hours, attendance percentage, and sleep hours.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CSV_OUTPUT = "prac.csv"
PROGRESS_ROUNDS = 3

STUDENT_DATA = {
    "study_hours":      [1,  2,  3,  4,  5,   6,   7,  8,  9,  10],
    "Attendance":       [40, 35, 60, 50, 95, 100,  40, 90, 55,  10],
    "Sleep_hours":      [8,  7,  6,  5,  4,   3,   2,  1,  0,   5],
    "Assignment_score": [47, 55, 60, 75, 90,  85,  40, 90, 55,  80],
}

FEATURES = ["study_hours", "Attendance", "Sleep_hours"]
TARGET   = "Assignment_score"


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def build_and_train_model(df: pd.DataFrame):
    """Split data, fit a Linear Regression model, and return model + metrics."""
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mse  = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)

    print(f"Mean Squared Error : {mse:.4f}")
    print(f"RMSE               : {rmse:.4f}")
    print(f"Model Coefficients : {model.coef_}")

    return model, X_test, y_test, predictions, rmse


# ---------------------------------------------------------------------------
# User input
# ---------------------------------------------------------------------------

def get_student_input() -> tuple[int, int, int]:
    """Prompt the user for their study hours, attendance, and sleep hours."""
    study      = int(input("\nEnter the number of hours you study  : "))
    attendance = int(input("Enter your attendance percentage      : "))
    sleep      = int(input("Enter the number of hours you sleep   : "))
    return study, attendance, sleep


def validate_inputs(*values: int) -> bool:
    """Return True only if all values are non-negative."""
    return all(v >= 0 for v in values)


# ---------------------------------------------------------------------------
# Prediction & feedback
# ---------------------------------------------------------------------------

def predict_score(model: LinearRegression, study: int, attendance: int, sleep: int) -> float:
    """Return the predicted assignment score for one student."""
    features = np.array([[study, attendance, sleep]])
    return model.predict(features)[0]


def print_grade_feedback(score: float, study_hours: int) -> None:
    """Print a grade letter and personalised study advice."""
    if score >= 85 and study_hours < 4:
        grade, advice = "A", "You're doing great — more study hours could push you even higher!"
    elif score >= 75:
        grade, advice = "B", "Good performance! Try improving your sleep to boost further."
    elif score >= 55:
        grade, advice = "C", "Decent performance. Increase study hours and consistency."
    else:
        grade, advice = "F", "Performance is low. Focus on study time and attendance."

    print(f"\n  GRADE  : {grade}")
    print(f"  Advice : {advice}")


def save_to_csv(study: int, attendance: int, sleep: int, score: float) -> None:
    """Append a single student's data row to the CSV output file."""
    row = pd.DataFrame({
        "study_hours":     [study],
        "Attendance":      [attendance],
        "Sleep_hours":     [sleep],
        "Predicted_score": [round(score, 2)],
    })
    row.to_csv(CSV_OUTPUT, mode="a", header=False, index=False)
    print(f"\nResult saved to '{CSV_OUTPUT}'.")


# ---------------------------------------------------------------------------
# Progress tracking
# ---------------------------------------------------------------------------

def collect_progress(model: LinearRegression) -> list[float]:
    """Ask the user for PROGRESS_ROUNDS sets of inputs and return predicted scores."""
    history = []
    print(f"\n--- Progress Tracker ({PROGRESS_ROUNDS} rounds) ---")

    for i in range(1, PROGRESS_ROUNDS + 1):
        print(f"\nRound {i}:")
        study, attendance, sleep = get_student_input()
        score = predict_score(model, study, attendance, sleep)
        print(f"  Predicted Score: {round(score, 2)}")
        history.append(score)

    return history


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_progress(history: list[float]) -> None:
    """Line chart of predicted scores across progress-tracker rounds."""
    plt.figure()
    plt.plot(range(1, len(history) + 1), history, marker="o")
    plt.axhline(np.mean(history), linestyle="--", label="Average")
    plt.xlabel("Round")
    plt.ylabel("Predicted Score")
    plt.title("Student Progress Over Time")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_study_vs_score(X_test: pd.DataFrame, y_test: pd.Series, predictions: np.ndarray) -> None:
    """Scatter + regression line: study hours vs actual and predicted scores."""
    sorted_idx = X_test["study_hours"].argsort()
    x_sorted   = X_test["study_hours"].iloc[sorted_idx]
    y_sorted   = predictions[sorted_idx]

    plt.figure()
    plt.scatter(X_test["study_hours"], y_test,       color="blue", label="Actual",    zorder=3)
    plt.scatter(X_test["study_hours"], predictions,  color="red",  label="Predicted", zorder=3)
    plt.plot(x_sorted, y_sorted, color="red")
    plt.xlabel("Study Hours")
    plt.ylabel("Score")
    plt.title("Study Hours vs Score")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Dashboard summary
# ---------------------------------------------------------------------------

def print_dashboard(score: float, rmse: float, history: list[float]) -> None:
    """Print a concise summary dashboard."""
    improvement = ((history[-1] - history[0]) / history[0]) * 100 if history[0] != 0 else 0.0

    print("\n" + "=" * 35)
    print("       STUDENT DASHBOARD")
    print("=" * 35)
    print(f"  Predicted Score  : {round(score, 2)}")
    print(f"  Model RMSE       : {round(rmse, 4)}")
    print(f"  Progress Change  : {round(improvement, 2)} %")
    print("=" * 35)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # 1. Load data and train model
    df = pd.DataFrame(STUDENT_DATA)
    model, X_test, y_test, predictions, rmse = build_and_train_model(df)

    # 2. Get single student prediction
    print("\n--- Single Prediction ---")
    study, attendance, sleep = get_student_input()

    if not validate_inputs(study, attendance, sleep):
        print("Invalid input: values cannot be negative.")
        return

    score = predict_score(model, study, attendance, sleep)
    print(f"\nThe predicted score is: {round(score, 2)}")

    print_grade_feedback(score, study)
    save_to_csv(study, attendance, sleep, score)

    # 3. Progress tracker
    history = collect_progress(model)

    # 4. Visualisations
    plot_progress(history)
    plot_study_vs_score(X_test, y_test, predictions)

    # 5. Final dashboard
    print_dashboard(score, rmse, history)


if __name__ == "__main__":
    main()
