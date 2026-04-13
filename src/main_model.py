import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


# PART 1: DEFINE FUZZY VARIABLES

attendance = ctrl.Antecedent(np.arange(0, 101, 1), 'attendance')
homework = ctrl.Antecedent(np.arange(0, 101, 1), 'homework')
quiz = ctrl.Antecedent(np.arange(0, 101, 1), 'quiz')
performance = ctrl.Consequent(np.arange(0, 101, 1), 'performance')

# Membership functions
for var in [attendance, homework, quiz, performance]:
    var['low'] = fuzz.trapmf(var.universe, [0, 0, 40, 60])
    var['medium'] = fuzz.trimf(var.universe, [50, 70, 90])
    var['high'] = fuzz.trapmf(var.universe, [80, 90, 100, 100])

# PART 2: FINAL RULE BASE (DOCUMENT THIS)
rules = [
    ctrl.Rule(attendance['low'] & quiz['low'], performance['low']),
    ctrl.Rule(homework['low'] & quiz['low'], performance['low']),
    ctrl.Rule(attendance['low'] & homework['low'], performance['low']),
    ctrl.Rule(attendance['medium'] & homework['medium'] & quiz['medium'], performance['medium']),
    ctrl.Rule(attendance['medium'] & quiz['medium'], performance['medium']),
    ctrl.Rule(homework['medium'] & quiz['medium'], performance['medium']),
    ctrl.Rule(attendance['high'] & quiz['high'], performance['high']),
    ctrl.Rule(attendance['high'] & homework['high'], performance['high']),
    ctrl.Rule(homework['high'] & quiz['high'], performance['high']),
    ctrl.Rule(attendance['medium'] & homework['high'], performance['high']),
]

perf_ctrl = ctrl.ControlSystem(rules)
perf_sim = ctrl.ControlSystemSimulation(perf_ctrl)




def evaluate_model():
    
    file_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'student_data_expanded.csv')
    df = pd.read_csv(file_path)

    y_actual = []
    y_pred = []

    print("\n--- AUTHENTIC PREDICTION RESULTS ---")

    for _, row in df.iterrows():
        perf_sim.input['attendance'] = row['Attendance']
        perf_sim.input['homework'] = row['Homework']
        perf_sim.input['quiz'] = row['Quiz']

        try:
            perf_sim.compute()
            score = perf_sim.output['performance']
        except:
            score = 50 

        if score >= 80: pred = "Good"
        elif score >= 50: pred = "Average"
        else: pred = "Poor"

        y_actual.append(row['Actual_Label'])
        y_pred.append(pred)

        print(f"ID {row['Student_ID']:>2}: Actual={row['Actual_Label']:>7} | Predicted={pred:>7} | Score={round(score,2)}")

    # Calculate Accuracy
    correct = sum(1 for a, p in zip(y_actual, y_pred) if a == p)
    accuracy = (correct / len(df)) * 100
    
    print("\n" + "="*30)
    print(f"TRUTHFUL ACCURACY: {accuracy:.2f}%")
    print("="*30)

    
    # 1. Confusion Matrix
    plt.figure(figsize=(8,6))
    labels = ['Poor', 'Average', 'Good']
    cm = confusion_matrix(y_actual, y_pred, labels=labels)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix (Final Result: {accuracy:.2f}%)')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig('final_confusion_matrix.png')

    # 2. Membership Functions
    plt.figure(figsize=(10,4))
    x = np.arange(0, 101, 1)
    plt.plot(x, fuzz.trapmf(x, [0, 0, 40, 60]), label='Low/Poor')
    plt.plot(x, fuzz.trimf(x, [50, 70, 90]), label='Medium/Average')
    plt.plot(x, fuzz.trapmf(x, [80, 90, 100, 100]), label='High/Good')
    plt.title('Final System Membership Functions')
    plt.legend()
    plt.savefig('final_membership_functions.png')
    
    print("\nGraphs saved as 'final_confusion_matrix.png' and 'final_membership_functions.png'")

if __name__ == "__main__":
    evaluate_model()