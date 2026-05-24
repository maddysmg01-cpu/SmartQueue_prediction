import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix, classification_report

# -------------------------------
# LOAD DATA
# -------------------------------
# Load and combine both CSV files for more training data
df_expanded = pd.read_csv("Queue_Expanded.csv")
df_new = pd.read_csv("Queue_new.csv")
df = pd.concat([df_expanded, df_new], ignore_index=True)
print(f"Combined dataset: {len(df_expanded)} + {len(df_new)} = {len(df)} total samples")

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------
def add_features(df):
    df = df.copy()
    
    # Time bins
    df['time_bin'] = pd.cut(df['time'], bins=[-1, 5, 11, 17, 23], labels=['Early', 'Morning', 'Afternoon', 'Evening'])
    
    # Day type
    weekend_days = ['Sat', 'Sun']
    df['day_type'] = df['day'].apply(lambda x: 'Weekend' if x in weekend_days else 'Weekday')
    
    # Holiday interaction (if holiday, time might affect differently)
    df['holiday_time'] = df['holiday'].astype(str) + '_' + df['time'].astype(str)
    
    return df

df = add_features(df)

# Mappings for new features
time_bin_map = {'Early': 0, 'Morning': 1, 'Afternoon': 2, 'Evening': 3}
day_type_map = {'Weekday': 0, 'Weekend': 1}

# Encode new features
df['time_bin_encoded'] = df['time_bin'].map(time_bin_map)
df['day_type_encoded'] = df['day_type'].map(day_type_map)
df['holiday_time_encoded'] = df['holiday'].map({'No': 0, 'Yes': 1}) * 24 + df['time']

print("="*60)
print("SMART QUEUE SYSTEM - CROWD PREDICTION")
print("="*60)

# -------------------------------
# DISPLAY DATABASE INFORMATION
# -------------------------------
print("\nFIRST 10 ROWS OF DATABASE:")
print("-"*60)
print(df.head(10).to_string(index=False))
print("-"*60)

print(f"\nDATASET SHAPE: {df.shape[0]} rows × {df.shape[1]} columns")

print("\nDATA TYPES:")
print(df.dtypes)

print("\nSTATUS DISTRIBUTION:")
status_dist = df['status'].value_counts()
for level, count in status_dist.items():
    percentage = (count/len(df))*100
    bar = "-" * int(percentage/2)
    print(f"   {level:6s}: {count:3d} samples ({percentage:5.1f}%) {bar}")

print("\n" + "="*60)

def check_bank_status(time, day, holiday):
    business_hours_start = 9
    business_hours_end = 17
    
    if time < business_hours_start or time >= business_hours_end:
        return False, f"Bank is closed at {time}:00. Business hours are 9:00 AM - 5:00 PM"
    if day == 'Sun':
        return False, "Bank is closed on Sundays"
    return True, "Bank is open"

# -------------------------------
# ENCODING CATEGORICAL VARIABLES
# -------------------------------
le_day = LabelEncoder()
le_weather = LabelEncoder()
le_holiday = LabelEncoder()
le_crowd = LabelEncoder()

df['day'] = le_day.fit_transform(df['day'])
df['weather'] = le_weather.fit_transform(df['weather'])
df['holiday'] = le_holiday.fit_transform(df['holiday'])
df['crowd'] = le_crowd.fit_transform(df['crowd'])

print("\nENCODING MAPPINGS:")
print(f"   Days: {dict(zip(le_day.classes_, le_day.transform(le_day.classes_)))}")
print(f"   Weather: {dict(zip(le_weather.classes_, le_weather.transform(le_weather.classes_)))}")
print(f"   Holiday: {dict(zip(le_holiday.classes_, le_holiday.transform(le_holiday.classes_)))}")
print(f"   Crowd: {dict(zip(le_crowd.classes_, le_crowd.transform(le_crowd.classes_)))}")
print(f"   Time Bin: {time_bin_map}")
print(f"   Day Type: {day_type_map}")

# Use all data for training (including both Open and Closed status)
# This provides more training samples for robust model learning

# -------------------------------
# PREPARE DATA FOR MODELING
# -------------------------------
feature_columns = ['time', 'day', 'weather', 'holiday', 'time_bin_encoded', 'day_type_encoded', 'holiday_time_encoded']
X = df[feature_columns]
y = df['crowd']

# SCALING
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Apply SMOTE to balance classes
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"After SMOTE - Training set: {X_train_sm.shape[0]} samples")
print(f"Class distribution after SMOTE: {pd.Series(y_train_sm).value_counts()}")

print(f"\nDATA SPLIT:")
print(f"   Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"   Testing set : {X_test.shape[0]} samples ({X_test.shape[0]/len(df)*100:.1f}%)")
print("="*60)

# -------------------------------
# TRAIN MODELS WITH HYPERPARAMETER TUNING
# -------------------------------
print("\nTRAINING MODELS WITH HYPERPARAMETER TUNING...")
print("-"*60)

# Define parameter grids
param_grids = {
    'Random Forest': {
        'n_estimators': [50],
        'max_depth': [None, 10],
        'min_samples_split': [2, 5],
        'class_weight': [None, 'balanced']
    },
    'Decision Tree': {
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'class_weight': [None, 'balanced']
    },
    'Logistic Regression': {
        'C': [0.1, 1],
        'solver': ['lbfgs'],
        'max_iter': [1000],
        'class_weight': [None, 'balanced']
    },
    'SVM': {
        'C': [1],
        'kernel': ['rbf'],
        'gamma': ['scale'],
        'class_weight': [None, 'balanced']
    },
    'KNN': {
        'n_neighbors': [5],
        'weights': ['uniform']
    }
}

models = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42),
    'SVM': SVC(random_state=42),
    'KNN': KNeighborsClassifier()
}

results = {}
predictions = {}
best_models = {}

for name, model in models.items():
    print(f"\nTuning {name}...")
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(X_train_sm, y_train_sm)
    
    best_model = grid_search.best_estimator_
    best_models[name] = best_model
    
    print(f"   Best Parameters: {grid_search.best_params_}")
    print(f"   Best CV Score: {grid_search.best_score_:.4f}")
    
    # Evaluate on test set
    y_pred = best_model.predict(X_test)
    predictions[name] = y_pred
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    results[name] = {'Accuracy': acc, 'Precision': prec, 'F1 Score': f1}
    
    # Add cross-validation score
    cv_scores = cross_val_score(best_model, X_train_sm, y_train_sm, cv=5, scoring='accuracy')
    results[name]['CV Mean'] = cv_scores.mean()
    results[name]['CV Std'] = cv_scores.std()
    
    print(f"   CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

# Display results table
print("\n" + "-"*80)
print("MODEL PERFORMANCE SUMMARY:")
print("-"*80)
results_df = pd.DataFrame(results).T
print(results_df.round(4))
print("="*80)

# -------------------------------
# CONFUSION MATRICES
# -------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

for idx, (name, y_pred) in enumerate(predictions.items()):
    row = idx // 3
    col = idx % 3
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[row, col], cmap='Blues', cbar=False)
    axes[row, col].set_title(f'{name}', fontsize=12, fontweight='bold')
    axes[row, col].set_xlabel('Predicted', fontsize=10)
    axes[row, col].set_ylabel('Actual', fontsize=10)

# Hide the last empty subplot
axes[1, 2].set_visible(False)

plt.suptitle('Confusion Matrices - Model Comparison', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrices.png')
# plt.show()

# -------------------------------
# MODEL COMPARISON GRAPHS
# -------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

models_list = list(results.keys())
accuracies = [results[m]['Accuracy'] for m in models_list]
f1_scores = [results[m]['F1 Score'] for m in models_list]

# Accuracy comparison
bars1 = ax1.bar(models_list, accuracies, color=['#4ECDC4', '#FF6B6B', '#45B7D1', '#96CEB4', '#FECA57'])
ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_ylabel('Accuracy', fontsize=12)
ax1.set_ylim([0, 1])
ax1.grid(axis='y', alpha=0.3)
ax1.set_xticklabels(models_list, rotation=45, ha='right')
for bar, acc in zip(bars1, accuracies):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{acc:.3f}', ha='center', fontweight='bold', fontsize=11)

# F1 Score comparison
bars2 = ax2.bar(models_list, f1_scores, color=['#4ECDC4', '#FF6B6B', '#45B7D1', '#96CEB4', '#FECA57'])
ax2.set_title('Model F1 Score Comparison', fontsize=14, fontweight='bold')
ax2.set_ylabel('F1 Score', fontsize=12)
ax2.set_ylim([0, 1])
ax2.grid(axis='y', alpha=0.3)
ax2.set_xticklabels(models_list, rotation=45, ha='right')
for bar, f1 in zip(bars2, f1_scores):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{f1:.3f}', ha='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig('model_comparison.png')
# plt.show()

# -------------------------------
# FEATURE IMPORTANCE
# -------------------------------
feature_importance = pd.DataFrame({
    'feature': ['Time', 'Day', 'Weather', 'Holiday', 'Time Bin', 'Day Type', 'Holiday Time'],
    'importance': best_models['Random Forest'].feature_importances_
}).sort_values('importance', ascending=True)

plt.figure(figsize=(8, 5))
colors = plt.cm.viridis(np.linspace(0, 1, len(feature_importance)))
bars = plt.barh(feature_importance['feature'], feature_importance['importance'], color=colors)
plt.title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score', fontsize=12)
plt.tight_layout()

# Add value labels
for i, (_, row) in enumerate(feature_importance.iterrows()):
    plt.text(row['importance'] + 0.01, i, f'{row["importance"]:.3f}', va='center')

plt.savefig('feature_importance.png')
# plt.show()

print("\nFEATURE IMPORTANCE ANALYSIS:")
print("-"*60)
for _, row in feature_importance.iterrows():
    print(f"   {row['feature']:10s}: {row['importance']:.4f} ({row['importance']/feature_importance['importance'].sum()*100:.1f}%)")
print("="*60)

# -------------------------------
# PREDICTION SYSTEM
# -------------------------------
print("\n🔮 CROWD PREDICTION SYSTEM")
print("="*60)
print("\nEnter the following details for prediction:")

while True:
    try:
        print("\n" + "-"*40)
        time = int(input("   Time (0-23): "))
        if time < 0 or time > 23:
            print("   WARNING: Time should be between 0 and 23. Using default value 12.")
            time = 12
            
        day = input("   Day (Mon/Tue/Wed/Thu/Fri/Sat/Sun): ").capitalize()
        if day not in le_day.classes_:
            print(f"   WARNING: Invalid day. Using 'Mon'. Valid days: {list(le_day.classes_)}")
            day = 'Mon'
            
        weather = input("   Weather (Sunny/Rainy/Cloudy): ").capitalize()
        if weather not in le_weather.classes_:
            print(f"   WARNING: Invalid weather. Using 'Sunny'. Valid: {list(le_weather.classes_)}")
            weather = 'Sunny'
            
        holiday = input("   Holiday (Yes/No): ").capitalize()
        if holiday not in le_holiday.classes_:
            print(f"   WARNING: Invalid holiday. Using 'No'. Valid: {list(le_holiday.classes_)}")
            holiday = 'No'

        is_open, status_message = check_bank_status(time, day, holiday)

        print("\n" + "="*60)
        if not is_open:
            print("🏦 BANK STATUS: CLOSED")
            print("-"*60)
            print(f"❌ Reason: {status_message}")
            print("💡 Suggestion: Please visit between 9:00 AM and 5:00 PM")
            print("="*60)

            another = input("\nTry another time? (yes/no): ").lower()
            if another not in ['yes', 'y']:
                break
            continue

        # Encode input
        day_encoded = le_day.transform([day])[0]
        weather_encoded = le_weather.transform([weather])[0]
        holiday_encoded = le_holiday.transform([holiday])[0]

        # Add features
        time_bin = pd.cut([time], bins=[-1, 5, 11, 17, 23], labels=['Early', 'Morning', 'Afternoon', 'Evening'])[0]
        day_type = 'Weekend' if day in ['Sat', 'Sun'] else 'Weekday'
        holiday_time_encoded = (1 if holiday == 'Yes' else 0) * 24 + time

        time_bin_encoded = time_bin_map.get(time_bin, 1)  # default to 1
        day_type_encoded = day_type_map.get(day_type, 0)  # default to 0

        # Scale input
        user_input = np.array([[time, day_encoded, weather_encoded, holiday_encoded, time_bin_encoded, day_type_encoded, holiday_time_encoded]])
        user_input_df = pd.DataFrame(user_input, columns=feature_columns)
        user_input_scaled = scaler.transform(user_input_df)

        print("BANK STATUS: OPEN")
        print("PREDICTION RESULTS:")
        print("-"*60)

        predictions_result = {}
        for name, model in best_models.items():
            pred = model.predict(user_input_scaled)
            crowd_pred = le_crowd.inverse_transform(pred)[0]
            predictions_result[name] = crowd_pred
            
            # Add colored dot emojis based on crowd level
            if crowd_pred.lower() == 'low':
                emoji = '🟢'
            elif crowd_pred.lower() == 'medium':
                emoji = '🟡'
            elif crowd_pred.lower() == 'high':
                emoji = '🔴'
            else:
                emoji = '⚪'
                
            print(f"   {name:20s}: {crowd_pred} {emoji}")

        # Majority voting
        from collections import Counter
        final_prediction = Counter(predictions_result.values()).most_common(1)[0][0]
        confidence = Counter(predictions_result.values()).most_common(1)[0][1] / len(predictions_result) * 100

        # Add emoji for final prediction
        if final_prediction.lower() == 'low':
            final_emoji = '🟢'
        elif final_prediction.lower() == 'medium':
            final_emoji = '🟡'
        elif final_prediction.lower() == 'high':
            final_emoji = '🔴'
        else:
            final_emoji = '⚪'

        print("-"*60)
        print(f"FINAL CROWD PREDICTION: {final_prediction} {final_emoji}")
        print(f"🎯 Confidence: {confidence:.0f}% (based on {len(predictions_result)} models)")
        print("💡 Suggestion: Use this result only when the bank is open.")
        print("="*60)

        another = input("\nTry another time? (yes/no): ").lower()
        if another not in ['yes', 'y']:
            break
            
    except Exception as e:
        print(f"\nError: {e}")
        print("   Please try again with valid inputs.")
        continue

print("\nAnalysis Complete! Thank you for using Smart Queue System.")