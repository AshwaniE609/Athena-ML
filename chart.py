import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

# --- SETUP ---
csv_file = 'swing_history.csv'

# Check if file exists
if not os.path.exists(csv_file):
    print(f"Error: {csv_file} not found. Run the main swing analyzer first!")
    sys.exit()

# Read Data
try:
    df = pd.read_csv(csv_file)
    # Combine Date and Time for a proper x-axis
    df['Date'] = pd.to_datetime(df['Date'])
except Exception as e:
    print(f"Error reading CSV: {e}")
    sys.exit()

# --- PLOTTING ---
plt.figure(figsize=(10, 6))

# Plot 1: Swing Score (Green Line)
plt.plot(df['Date'], df['Score'], marker='o', linestyle='-', color='green', linewidth=2, label='Swing Accuracy Score')

# Plot 2: Shoulder Turn (Blue Dashed) - Scaled to fit graph if needed
plt.plot(df['Date'], df['Max_Shoulder_Turn'], marker='s', linestyle='--', color='blue', alpha=0.6, label='Shoulder Turn (deg)')

# Formatting
plt.title('Golfer Progress Tracking (SmartSwing)', fontsize=14, fontweight='bold')
plt.xlabel('Session Time', fontsize=12)
plt.ylabel('Performance Metrics', fontsize=12)
plt.ylim(0, 180) # Fixed scale for consistency
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()

# Save Chart
output_file = 'progress_chart.png'
plt.savefig(output_file)
print(f"Success! Chart saved as '{output_file}'. Include this in your report.")
plt.show()