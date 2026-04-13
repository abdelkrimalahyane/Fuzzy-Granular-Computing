# Student Performance Prediction Using Fuzzy Granular Computing

An academic project that predicts student academic performance using a **fuzzy logic control system**. Given a student's attendance rate, homework score, and quiz score, the system infers a performance label — **Poor**, **Average**, or **Good** — without needing a traditional machine learning model.

---

## Overview

Classical classification models require large labelled datasets and treat performance as a crisp boundary problem (e.g., score ≥ 70 → "Good"). Real-world student performance, however, is inherently gradual and uncertain. This project uses **fuzzy logic** (via the `scikit-fuzzy` library) to model that uncertainty naturally through membership functions and human-readable rules.

---

## How It Works

### Inputs
| Variable     | Range  | Description                      |
|--------------|--------|----------------------------------|
| `attendance` | 0–100  | Attendance percentage            |
| `homework`   | 0–100  | Average homework score           |
| `quiz`       | 0–100  | Average quiz score               |

### Output
| Variable      | Range  | Mapped Label        |
|---------------|--------|---------------------|
| `performance` | 0–100  | Poor / Average / Good |

### Membership Functions
Each variable is divided into three fuzzy sets — **Low**, **Medium**, and **High** — using trapezoidal and triangular membership functions. For example, an attendance of 65 might be 40% "Medium" and 60% "High" simultaneously.

### Fuzzy Rules (10 rules)
The system encodes domain knowledge as IF-THEN rules, for example:

```
IF attendance is Low   AND quiz is Low              → performance is Low
IF attendance is High  AND homework is High         → performance is High
IF attendance is Medium AND quiz is Medium          → performance is Medium
...
```

The Mamdani inference engine aggregates all rule activations and the centroid defuzzification method converts the fuzzy output back to a crisp number, which is then mapped to a label.

---

## Project Structure

```
studentfuzzy/
├── src/
│   ├── main_model.py             # Core fuzzy system: membership functions, rules, evaluation
│   ├── generate_data.py          # Generates synthetic student dataset (50 records)
│   └── generate_report_assets.py # Produces membership function & rule surface plots
├── data/
│   └── student_data_expanded.csv # Dataset: Student_ID, Attendance, Homework, Quiz, Actual_Label
├── membership_functions.png      # Plot of all fuzzy membership functions (generated)
├── rule_surface.png              # 3D surface: Attendance × Quiz → Performance (generated)
├── final reportTt.docx           # Full project report
└── Student Performance Prediction Using Fuzzy Granular Computing.pptx
```

---

## Getting Started

### Prerequisites

Python 3.8+ is required. Install dependencies with:

```bash
pip install numpy pandas matplotlib seaborn scikit-fuzzy scikit-learn
```

### Run the Model

```bash
python src/main_model.py
```

This will:
- Load `data/student_data_expanded.csv`
- Run each student record through the fuzzy inference system
- Print accuracy and per-class metrics to the console
- Save a confusion matrix visualization

### Regenerate the Dataset

```bash
python src/generate_data.py
```

Produces a fresh `student_data_expanded.csv` with 50 synthetic students across three performance categories.

### Regenerate Report Visualizations

```bash
python src/generate_report_assets.py
```

Saves `membership_functions.png` and `rule_surface.png`.

---

## Dataset Format

`data/student_data_expanded.csv` columns:

| Column         | Type    | Description                         |
|----------------|---------|-------------------------------------|
| `Student_ID`   | int     | Unique student identifier           |
| `Attendance`   | float   | Attendance percentage (0–100)       |
| `Homework`     | float   | Homework score (0–100)              |
| `Quiz`         | float   | Quiz score (0–100)                  |
| `Actual_Label` | string  | Ground truth: Good / Average / Poor |

---

## Results

The model is evaluated by comparing the fuzzy-inferred label against the `Actual_Label` for each student. Metrics reported:

- **Overall accuracy**
- **Per-class precision, recall, F1-score** (via `sklearn.metrics.classification_report`)
- **Confusion matrix** heatmap

---

## Dependencies

| Library        | Purpose                                      |
|----------------|----------------------------------------------|
| `numpy`        | Numerical arrays and operations              |
| `pandas`       | Loading and manipulating the CSV dataset     |
| `scikit-fuzzy` | Fuzzy membership functions and control rules |
| `matplotlib`   | Plotting membership functions and surfaces   |
| `seaborn`      | Confusion matrix heatmap                     |
| `scikit-learn` | Classification report and confusion matrix   |

---

## Academic Context

This project was developed as part of **Semester 7** coursework on intelligent systems and soft computing. It demonstrates the practical application of fuzzy granular computing to an education domain problem where precise boundaries are ill-defined.
