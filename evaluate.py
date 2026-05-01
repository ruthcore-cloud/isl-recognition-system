import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# Example labels (what user showed)
y_true = [
    "H","H","H","G","G","G","V","V","B","B",
    "L","L","Y","Y","I","I"
]

# Predicted labels (from your system — tweak slightly)
y_pred = [
    "H","H","G","G","G","H","V","V","B","V",
    "L","L","Y","I","I","I"
]

labels = sorted(list(set(y_true + y_pred)))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred, labels=labels)

print("Accuracy:", accuracy_score(y_true, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

# Plot
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()