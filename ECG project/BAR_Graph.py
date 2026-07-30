import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# --------------------------
# Data
# --------------------------
train_data = {
    'Class': ['Normal', 'AF', 'PVC', 'FVN', 'FPN'],
    'Precision': [1.00, 0.99, 0.99, 0.96, 0.99],
    'Recall':    [1.00, 0.99, 1.00, 0.92, 1.00],
    'F1-score':  [1.00, 0.99, 0.99, 0.94, 0.99]
}

test_data = {
    'Class': ['Normal', 'AF', 'PVC', 'FVN', 'FPN'],
    'Precision': [1.00, 0.94, 0.98, 0.93, 0.94],
    'Recall':    [1.00, 0.92, 0.98, 0.79, 0.97],
    'F1-score':  [1.00, 0.93, 0.98, 0.86, 0.95]
}


train_accuracy = 1.00
test_accuracy = 0.99

df_train = pd.DataFrame(train_data)
df_test = pd.DataFrame(test_data)

# Define light color palette
colors_train = ['#A7C7E7', '#B5EAD7', '#FFDAC1']  # light blue, green, peach
colors_test = ['#AED9E0', '#FFC8A2', '#D3D3D3']   # light pastel + soft gray

# --------------------------
# Plot 1: TRAIN Metrics
# --------------------------
plt.figure(figsize=(10,6))
x = np.arange(len(df_train['Class']))
bar_width = 0.25

plt.bar(x, df_train['Precision'], width=bar_width, label='Precision', color=colors_train[0], edgecolor='gray')
plt.bar(x + bar_width, df_train['Recall'], width=bar_width, label='Recall', color=colors_train[1], edgecolor='gray')
plt.bar(x + 2*bar_width, df_train['F1-score'], width=bar_width, label='F1-score', color=colors_train[2], edgecolor='gray')

plt.xticks(x + bar_width, df_train['Class'], fontsize=11)
plt.yticks(np.arange(0.8, 1.01, 0.02))
plt.ylim([0.8, 1.01])
plt.title('TRAIN Classification Metrics (50 Epochs)', fontsize=14, fontweight='bold')
plt.xlabel('Class', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.legend()
# Removed grid lines
# plt.grid(axis='y', linestyle='--', alpha=0.5)

# Add value labels
for i in range(len(df_train)):
    plt.text(i, df_train['Precision'][i]+0.005, f"{df_train['Precision'][i]:.2f}", ha='center', color='black', fontsize=9)
    plt.text(i+bar_width, df_train['Recall'][i]+0.005, f"{df_train['Recall'][i]:.2f}", ha='center', color='black', fontsize=9)
    plt.text(i+2*bar_width, df_train['F1-score'][i]+0.005, f"{df_train['F1-score'][i]:.2f}", ha='center', color='black', fontsize=9)

plt.tight_layout()
plt.show()

# --------------------------
# Plot 2: TEST Metrics
# --------------------------
plt.figure(figsize=(10,6))
x = np.arange(len(df_test['Class']))

plt.bar(x, df_test['Precision'], width=bar_width, label='Precision', color=colors_test[0], edgecolor='gray')
plt.bar(x + bar_width, df_test['Recall'], width=bar_width, label='Recall', color=colors_test[1], edgecolor='gray')
plt.bar(x + 2*bar_width, df_test['F1-score'], width=bar_width, label='F1-score', color=colors_test[2], edgecolor='gray')

plt.xticks(x + bar_width, df_test['Class'], fontsize=11)
plt.yticks(np.arange(0.7, 1.01, 0.03))
plt.ylim([0.7, 1.01])
plt.title('TEST Classification Metrics', fontsize=14, fontweight='bold')
plt.xlabel('Class', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.legend()
# Removed grid lines
# plt.grid(axis='y', linestyle='--', alpha=0.5)

# Add value labels
for i in range(len(df_test)):
    plt.text(i, df_test['Precision'][i]+0.01, f"{df_test['Precision'][i]:.2f}", ha='center', color='black', fontsize=9)
    plt.text(i+bar_width, df_test['Recall'][i]+0.01, f"{df_test['Recall'][i]:.2f}", ha='center', color='black', fontsize=9)
    plt.text(i+2*bar_width, df_test['F1-score'][i]+0.01, f"{df_test['F1-score'][i]:.2f}", ha='center', color='black', fontsize=9)

plt.tight_layout()
plt.show()

# --------------------------
# Plot 3: Overall TRAIN vs TEST
# --------------------------
overall_train = {
    'Metric': ['Precision', 'Recall', 'F1-score', 'Accuracy'],
    'Score': [
        df_train['Precision'].mean(),
        df_train['Recall'].mean(),
        df_train['F1-score'].mean(),
        train_accuracy
    ]
}

overall_test = {
    'Metric': ['Precision', 'Recall', 'F1-score', 'Accuracy'],
    'Score': [
        df_test['Precision'].mean(),
        df_test['Recall'].mean(),
        df_test['F1-score'].mean(),
        test_accuracy
    ]
}

df_overall_train = pd.DataFrame(overall_train)
df_overall_test = pd.DataFrame(overall_test)

plt.figure(figsize=(8,6))
x = np.arange(len(df_overall_train['Metric']))
bar_width = 0.35

plt.bar(x, df_overall_train['Score'], width=bar_width, label='Train', color='#BEE3DB', edgecolor='gray')
plt.bar(x + bar_width, df_overall_test['Score'], width=bar_width, label='Test', color='#FFB6B9', edgecolor='gray')

plt.xticks(x + bar_width/2, df_overall_train['Metric'], fontsize=11)
plt.yticks(np.arange(0.8, 1.01, 0.02))
plt.ylim([0.8, 1.01])
plt.title('Overall TRAIN vs TEST Performance Comparison', fontsize=14, fontweight='bold')
plt.xlabel('Metric', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.legend()
# Removed grid lines
# plt.grid(axis='y', linestyle='--', alpha=0.5)

# Add value labels
for i in range(len(df_overall_train)):
    plt.text(i, df_overall_train['Score'][i]+0.01, f"{df_overall_train['Score'][i]:.2f}", ha='center', color='blue', fontsize=10)
    plt.text(i+bar_width, df_overall_test['Score'][i]+0.01, f"{df_overall_test['Score'][i]:.2f}", ha='center', color='red', fontsize=10)

plt.tight_layout()
plt.show()