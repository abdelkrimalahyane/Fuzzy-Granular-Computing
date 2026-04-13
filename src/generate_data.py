import pandas as pd
import random

data = []
for i in range(1, 51):
    student_type = random.choice(['Good', 'Average', 'Poor'])
    
    if student_type == 'Good':
        att = random.randint(80, 100)
        hw = random.randint(75, 100)
        qz = random.randint(80, 100)
    elif student_type == 'Average':
        att = random.randint(60, 85)
        hw = random.randint(50, 80)
        qz = random.randint(55, 85)
    else: # Poor
        att = random.randint(0, 60)
        hw = random.randint(0, 60)
        qz = random.randint(0, 60)
        
    data.append([i, att, hw, qz, student_type])

df = pd.DataFrame(data, columns=['Student_ID', 'Attendance', 'Homework', 'Quiz', 'Actual_Label'])
df.to_csv('student_data_expanded.csv', index=False)
print("Expanded dataset created!")