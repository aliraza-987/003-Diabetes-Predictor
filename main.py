# ============================================
# DIABETES PREDICTOR PROJECT
# ============================================

# STEP 1: IMPORT TOOLS
print("Loading libraries...")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# STEP 2: LOAD DATASET
print("\nLoading dataset...")
df = pd.read_csv('data/diabetes.csv')
print(f"Total records: {len(df)}")
print(df.head(3))

# STEP 3: PREPARE DATA
print("\nPreparing data...")
X = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# STEP 4: SCALE THE DATA
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("Data scaling done!")

# STEP 5: TRAIN 3 MODELS
print("\nTraining 3 models...")

models = {
    'Logistic Regression': LogisticRegression(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42)
}

results = {}

for name, model in models.items():
    print(f"  Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy
    print(f"  {name} Accuracy: {accuracy * 100:.2f}%")

# STEP 6: BEST MODEL
best_model_name = max(results, key=results.get)
best_accuracy = results[best_model_name]
print(f"\nBest Model: {best_model_name} with {best_accuracy * 100:.2f}% accuracy!")

# STEP 7: DETAILED REPORT
print("\n--- Detailed Report ---")
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test)
print(classification_report(y_test, y_pred_best, target_names=['No Diabetes', 'Diabetes']))

# STEP 8: VISUALIZATIONS
print("\nCreating visualizations...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Chart 1: Model Accuracy Comparison
model_names = list(results.keys())
accuracies = [v * 100 for v in results.values()]
colors = ['#3498db', '#2ecc71', '#e74c3c']
bars = axes[0].bar(model_names, accuracies, color=colors)
axes[0].set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Accuracy (%)')
axes[0].set_ylim([60, 100])
for bar, acc in zip(bars, accuracies):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{acc:.2f}%', ha='center', fontsize=11, fontweight='bold')

# Chart 2: Diabetes Distribution
outcome_counts = df['Outcome'].value_counts()
axes[1].pie(outcome_counts, labels=['No Diabetes', 'Diabetes'],
            autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90)
axes[1].set_title('Dataset Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('results.png')
print("Visualization saved as results.png")
plt.show()

# STEP 9: LIVE PREDICTOR
print("\n" + "="*50)
print("DIABETES RISK PREDICTOR")
print("="*50)
print("Enter patient details to predict diabetes risk!")
print("Type 'quit' to exit\n")

while True:
    user_input = input("Enter details? (yes/quit): ")
    if user_input.lower() == 'quit':
        print("Goodbye!")
        break
    
    try:
        pregnancies = float(input("Number of pregnancies: "))
        glucose = float(input("Glucose level: "))
        blood_pressure = float(input("Blood pressure: "))
        skin_thickness = float(input("Skin thickness: "))
        insulin = float(input("Insulin level: "))
        bmi = float(input("BMI: "))
        diabetes_pedigree = float(input("Diabetes pedigree function: "))
        age = float(input("Age: "))

        input_data = np.array([[pregnancies, glucose, blood_pressure,
                                skin_thickness, insulin, bmi,
                                diabetes_pedigree, age]])
        input_scaled = scaler.transform(input_data)
        prediction = best_model.predict(input_scaled)[0]

        if prediction == 1:
            print("\nResult: HIGH RISK of Diabetes ⚠️\n")
        else:
            print("\nResult: LOW RISK of Diabetes ✅\n")
    except:
        print("Please enter valid numbers!\n")

print("\nPROJECT COMPLETE! 🎉")
