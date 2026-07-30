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
test_accuracy  = 0.99

df_train = pd.DataFrame(train_data)
df_test  = pd.DataFrame(test_data)

# --------------------------
# NEW Light Color Palettes
# --------------------------
colors_train = ['#A8DADC', '#F4A261', '#E9C46A']   # soft teal, soft orange, light yellow
colors_test  = ['#D8F3DC', '#FFD6A5', '#FFF3B0']   # lighter versions

# --------------------------
# Combined Plot: TRAIN vs TEST per metric
# --------------------------
plt.figure(figsize=(12, 8))
classes = df_train['Class']
n_classes = len(classes)
metrics = ['Precision', 'Recall', 'F1-score']
bar_width = 0.12
gap = 0.15
x = np.arange(n_classes) * (len(metrics) * bar_width * 2 + gap)

for i, metric in enumerate(metrics):
    plt.bar(x + i*(bar_width*2) - bar_width/2, df_train[metric], width=bar_width,
            label=f'Train {metric}', color=colors_train[i], edgecolor='black')
    plt.bar(x + i*(bar_width*2) + bar_width/2, df_test[metric], width=bar_width,
            label=f'Test {metric}', color=colors_test[i], edgecolor='black')

plt.xticks(x + bar_width, classes, fontsize=11)
plt.ylim([0.7, 1.05])
plt.yticks(np.arange(0.7, 1.05, 0.05))
plt.title('TRAIN vs TEST Classification Metrics per Class', fontsize=14, fontweight='bold', color='#333333')
plt.xlabel('Class', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.legend(ncol=2, loc='lower left', frameon=True, fontsize=9)

# Value labels
for i in range(n_classes):
    for j, metric in enumerate(metrics):
        vt = df_train[metric][i]
        vs = df_test[metric][i]
        plt.text(x[i] + j*(bar_width*2) - bar_width/2, vt + 0.01, f"{vt:.2f}",
                 ha='center', fontsize=8)
        plt.text(x[i] + j*(bar_width*2) + bar_width/2, vs + 0.01, f"{vs:.2f}",
                 ha='center', fontsize=8)

plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# --------------------------
# Overall TRAIN vs TEST Comparison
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
df_overall_test  = pd.DataFrame(overall_test)

plt.figure(figsize=(8, 6))
x2 = np.arange(len(df_overall_train['Metric']))
bar_width2 = 0.25