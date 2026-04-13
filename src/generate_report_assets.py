import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

# Create artifact directory if it doesn't exist (though it should)
output_dir = r"c:\Users\Admin\.gemini\antigravity\brain\e1b2d5fe-d803-4dd8-b7d2-2d9eda8b0a8e"

# Define Universe
x = np.arange(0, 101, 1)

# Membership Functions
low = fuzz.trapmf(x, [0, 0, 40, 60])
medium = fuzz.trimf(x, [50, 70, 90])
high = fuzz.trapmf(x, [80, 90, 100, 100])

# Plot Membership Functions
plt.figure(figsize=(10, 6))
plt.plot(x, low, 'b', linewidth=1.5, label='Low/Poor')
plt.plot(x, medium, 'g', linewidth=1.5, label='Medium/Average')
plt.plot(x, high, 'r', linewidth=1.5, label='High/Good')
plt.title('Student Performance Membership Functions')
plt.ylabel('Membership Degree')
plt.xlabel('Score / Percentage')
plt.legend(loc='center right', bbox_to_anchor=(1.25, 0.5), ncol=1, fancybox=True, shadow=True)
plt.grid(True)
plt.savefig(os.path.join(output_dir, 'membership_functions.png'), bbox_inches='tight', dpi=300)
plt.close()

# Rule Surface (3D Plot)
# To plot a surface, we need to choose 2 inputs and see the output
# Let's use Attendance and Quiz as inputs

attendance = ctrl.Antecedent(np.arange(0, 101, 1), 'attendance')
homework = ctrl.Antecedent(np.arange(0, 101, 1), 'homework')
quiz = ctrl.Antecedent(np.arange(0, 101, 1), 'quiz')
performance = ctrl.Consequent(np.arange(0, 101, 1), 'performance')

for var in [attendance, homework, quiz, performance]:
    var['low'] = fuzz.trapmf(var.universe, [0, 0, 40, 60])
    var['medium'] = fuzz.trimf(var.universe, [50, 70, 90])
    var['high'] = fuzz.trapmf(var.universe, [80, 90, 100, 100])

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

system = ctrl.ControlSystem(rules)
simulation = ctrl.ControlSystemSimulation(system)

upsampled = np.linspace(0, 100, 21)
x_val, y_val = np.meshgrid(upsampled, upsampled)
z_val = np.zeros_like(x_val)

for i in range(21):
    for j in range(21):
        simulation.input['attendance'] = x_val[i, j]
        simulation.input['quiz'] = y_val[i, j]
        simulation.input['homework'] = 70  # Keep homework constant for this surface
        try:
            simulation.compute()
            z_val[i, j] = simulation.output['performance']
        except:
            z_val[i, j] = 50

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(x_val, y_val, z_val, cmap='viridis', edgecolor='none')
ax.set_xlabel('Attendance')
ax.set_ylabel('Quiz')
ax.set_zlabel('Performance')
ax.set_title('Rule Surface (Attendance vs Quiz)')
fig.colorbar(surf, shrink=0.5, aspect=5)
plt.savefig(os.path.join(output_dir, 'rule_surface.png'), bbox_inches='tight', dpi=300)
plt.close()

print("Generated membership_functions.png and rule_surface.png")
