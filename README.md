# 🎓 Student Performance Analytics & Prediction System

A machine learning project that predicts student assignment scores based on study habits, attendance, and sleep patterns. It also provides performance classification, progress tracking, and data logging.

---

## 🚀 Project Overview

This project uses a **Linear Regression model** to estimate student performance and provides insights such as:

- Predicted assignment score
- Performance grade (A, B, C, F)
- Personalized feedback
- Progress tracking over multiple attempts
- Data storage in CSV format
- Visual analysis of results

---

## 🧠 Features

### 📊 Machine Learning
- Linear Regression model trained on student behavior data
- Evaluation using Mean Squared Error (MSE) and RMSE
- Model coefficients for interpretability

### 🧾 Prediction System
- Predicts assignment score based on:
  - Study hours
  - Attendance percentage
  - Sleep hours

### 🏁 Performance Classification
- A (Excellent)
- B (Good)
- C (Average)
- F (Poor performance)

### 📈 Progress Tracking
- Tracks multiple prediction attempts
- Visualizes improvement over time

### 💾 Data Storage
- Saves predictions into a CSV file for future analysis

### 📊 Visualization
- Study hours vs score comparison
- Progress trend graph

---

## 🛠️ Tech Stack

- Python 🐍
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

---

## 📂 Project Structure

---

## ⚙️ How It Works

1. The dataset is loaded and cleaned
2. A Linear Regression model is trained
3. User inputs their study habits
4. The model predicts a score
5. The system:
   - Assigns a grade
   - Gives feedback
   - Saves data
   - Tracks progress
   - Visualizes results

---

## 📊 Example Output

```

The predicted score is: 78.45

GRADE: B
Good performance! Try improving your sleep to boost further.

Model RMSE: 6.20
