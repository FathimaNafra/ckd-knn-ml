import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Read cleaned CSV
print("Loading cleaned data...")
df = pd.read_csv('chronic_kidney_disease_cleaned.csv')

print(f"Data shape: {df.shape}")
print(f"Missing values: {df.isnull().sum().sum()}")
print("\nFirst 5 rows of cleaned data:")
print(df.head())

# Split data into features and target
x = df.drop('class', axis=1)
y = df['class']

print(f"\nFeatures shape: {x.shape}")
print(f"Target shape: {y.shape}")

# Split into train and test sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

print(f"\nTraining set size: {x_train.shape[0]}")
print(f"Test set size: {x_test.shape[0]}")

# Train and Test K-NN
k_values = [1, 3, 5, 7, 9, 11, 13, 15]
accuracies = []
confusion_matrices = []

print("\n" + "="*50)
print("KNN Model Training and Evaluation")
print("="*50)

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(x_train_scaled, y_train)
    y_pred = model.predict(x_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)
    cm = confusion_matrix(y_test, y_pred)
    confusion_matrices.append(cm)
    
    print(f'\nK={k}: Accuracy={accuracy:.4f}')
    print("Confusion Matrix:")
    print(cm)

# Find the best k value
best_accuracy = max(accuracies)
# Get all k values with best accuracy
best_k_candidates = [k for k, acc in zip(k_values, accuracies) if acc == best_accuracy]

# If there's a tie, pick the larger k (more robust)
# If one k is clearly better, use that one
if len(best_k_candidates) > 1:
    best_k = max(best_k_candidates)  # More robust when tied
    print(f"\nNote: Multiple k values achieved best accuracy. Choosing K={best_k} for robustness.")
else:
    best_k = best_k_candidates[0]  # Clear winner
    
best_idx = k_values.index(best_k)

print("\n" + "="*50)
print(f"BEST K VALUE: {best_k}")
print(f"BEST ACCURACY: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
print("="*50 + "\n")

# Plot accuracy vs k values
fig1 = plt.figure(figsize=(10, 6))
plt.plot(k_values, accuracies, marker='o', linestyle='-', linewidth=2.5, markersize=10, color='blue')
plt.xlabel('K Value', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('KNN Classifier: Accuracy vs K Values', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.xticks(k_values)
plt.ylim([min(accuracies) - 0.05, max(accuracies) + 0.05])
plt.tight_layout()
plt.show()

# Plot confusion matrix for k=1
fig2 = plt.figure(figsize=(8, 6))
cm_k1 = confusion_matrices[0]  # k=1 is the first element
sns.heatmap(cm_k1, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['No CKD', 'CKD'],
            yticklabels=['No CKD', 'CKD'],
            annot_kws={'size': 14})
plt.title('Confusion Matrix for KNN (K=1)', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.show()
