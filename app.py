import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, f1_score
from sklearn.model_selection import train_test_split, GridSearchCV
import plotly.express as px
import plotly.graph_objects as go

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Smart Queue System",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #2c3e50;
        padding: 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .prediction-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .low-crowd { color: #28a745; font-weight: bold; }
    .medium-crowd { color: #ffc107; font-weight: bold; }
    .high-crowd { color: #dc3545; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("Queue_new.csv")
    return df

df = load_data()

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------
@st.cache_data
def add_features(df):
    df = df.copy()
    
    # Time bins
    df['time_bin'] = pd.cut(df['time'], bins=[-1, 5, 11, 17, 23], labels=['Early', 'Morning', 'Afternoon', 'Evening'])
    
    # Day type
    weekend_days = ['Sat', 'Sun']
    df['day_type'] = df['day'].apply(lambda x: 'Weekend' if x in weekend_days else 'Weekday')
    
    # Holiday interaction
    df['holiday_time'] = df['holiday'].astype(str) + '_' + df['time'].astype(str)
    
    return df

df = add_features(df)

# -------------------------------
# ENCODING
# -------------------------------
@st.cache_resource
def encode_data(df):
    le_day = LabelEncoder()
    le_weather = LabelEncoder()
    le_holiday = LabelEncoder()
    le_status = LabelEncoder()
    
    df_encoded = df.copy()
    df_encoded['day'] = le_day.fit_transform(df_encoded['day'])
    df_encoded['weather'] = le_weather.fit_transform(df_encoded['weather'])
    df_encoded['holiday'] = le_holiday.fit_transform(df_encoded['holiday'])
    df_encoded['status'] = le_status.fit_transform(df_encoded['status'])
    
    # Encode new features
    time_bin_map = {'Early': 0, 'Morning': 1, 'Afternoon': 2, 'Evening': 3}
    day_type_map = {'Weekday': 0, 'Weekend': 1}
    
    df_encoded['time_bin_encoded'] = df_encoded['time_bin'].map(time_bin_map)
    df_encoded['day_type_encoded'] = df_encoded['day_type'].map(day_type_map)
    df_encoded['holiday_time_encoded'] = df_encoded['holiday'].map({'No': 0, 'Yes': 1}) * 24 + df_encoded['time']
    
    return df_encoded, le_day, le_weather, le_holiday, le_status

# -------------------------------
# TRAIN MODELS
# -------------------------------
@st.cache_resource
def train_models(df_encoded):
    X = df_encoded[['time', 'day', 'weather', 'holiday', 'time_bin_encoded', 'day_type_encoded', 'holiday_time_encoded']]
    y = df_encoded['status']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Apply SMOTE
    from imblearn.over_sampling import SMOTE
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    
    # Define parameter grids
    param_grids = {
        'Random Forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5, 10],
            'class_weight': [None, 'balanced']
        },
        'Decision Tree': {
            'max_depth': [None, 5, 10, 15],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'class_weight': [None, 'balanced']
        },
        'Logistic Regression': {
            'C': [0.1, 1, 10, 100],
            'solver': ['lbfgs', 'newton-cg'],
            'max_iter': [1000, 2000],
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
    trained_models = {}
    predictions = {}
    
    for name, model in models.items():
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
        trained_models[name] = best_model
        
        y_pred = best_model.predict(X_test)
        predictions[name] = y_pred
        
        results[name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average='weighted'),
            'F1 Score': f1_score(y_test, y_pred, average='weighted')
        }
    
    return trained_models, results, predictions, scaler, X_test, y_test

trained_models, results, predictions, scaler, X_test, y_test = train_models(df_encoded)

# -------------------------------
# HEADER
# -------------------------------
st.markdown('<div class="main-header"><h1>🚀 Smart Queue Status Prediction System</h1><p>AI-Powered Queue Management Solution</p></div>', unsafe_allow_html=True)

# -------------------------------
# SIDEBAR - Data Overview
# -------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/queue.png", width=80)
    st.title("📊 Dashboard")
    st.markdown("---")
    
    st.metric("Total Records", len(df))
    st.metric("Features", len(df.columns))
    
    st.markdown("---")
    st.subheader("📋 Status Distribution")
    status_counts = df['status'].value_counts()
    for level, count in status_counts.items():
        percentage = (count/len(df))*100
        st.progress(percentage/100)
        st.text(f"{level}: {count} ({percentage:.1f}%)")
    
    st.markdown("---")
    st.subheader("ℹ️ About")
    st.info("This system uses Machine Learning to predict status (Open/Closed) based on time, day, weather, and holidays.")

# -------------------------------
# MAIN CONTENT
# -------------------------------

# Metrics Row
st.subheader("📊 Model Performance Metrics")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("🏆 Best Model", max(results, key=lambda x: results[x]['Accuracy']))
with col2:
    st.metric("📈 Best Accuracy", f"{max([r['Accuracy'] for r in results.values()]):.2%}")
with col3:
    st.metric("🎯 Best F1 Score", f"{max([r['F1 Score'] for r in results.values()]):.2%}")
with col4:
    st.metric("📊 Dataset Size", f"{len(df)} rows")

# Model Performance Table
st.subheader("📈 Model Performance Comparison")
performance_df = pd.DataFrame(results).T
st.dataframe(performance_df.style.format("{:.2%}").background_gradient(cmap='Blues'), use_container_width=True)

# Metrics Visualization
col1, col2 = st.columns(2)

with col1:
    fig = go.Figure()
    for model in results.keys():
        fig.add_trace(go.Bar(name=model, x=['Accuracy', 'Precision', 'F1 Score'], 
                            y=[results[model]['Accuracy'], results[model]['Precision'], results[model]['F1 Score']]))
    fig.update_layout(title='Model Performance Comparison', barmode='group', height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    # Confusion Matrix for Random Forest
    cm = confusion_matrix(y_test, predictions['Random Forest'])
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                xticklabels=le_status.classes_, yticklabels=le_status.classes_)
    ax.set_title('Confusion Matrix - Random Forest')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    st.pyplot(fig)

# Feature Importance
st.subheader("🔍 Feature Importance Analysis")
feature_importance = pd.DataFrame({
    'Feature': ['Time', 'Day', 'Weather', 'Holiday', 'Time Bin', 'Day Type', 'Holiday Time'],
    'Importance': trained_models['Random Forest'].feature_importances_
}).sort_values('Importance', ascending=True)

fig = px.bar(feature_importance, x='Importance', y='Feature', orientation='h', 
             title='What Factors Most Affect Crowd Levels?',
             color='Importance', color_continuous_scale='Viridis')
fig.update_layout(height=400)
st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# PREDICTION SECTION
# -------------------------------
st.markdown("---")
st.subheader("🔮 Real-Time Status Prediction")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📝 Input Parameters")
    time = st.slider("⏰ Time (24-hour format)", 0, 23, 12, help="Select the time of day")
    day = st.selectbox("📅 Day of Week", le_day.classes_)
    
with col2:
    weather = st.selectbox("🌤️ Weather Condition", le_weather.classes_)
    holiday = st.selectbox("🎉 Holiday Status", le_holiday.classes_)

if st.button("🚀 Predict Status", use_container_width=True):
    # Encode input
    day_encoded = le_day.transform([day])[0]
    weather_encoded = le_weather.transform([weather])[0]
    holiday_encoded = le_holiday.transform([holiday])[0]
    
    # Add features
    time_bin = pd.cut([time], bins=[-1, 5, 11, 17, 23], labels=['Early', 'Morning', 'Afternoon', 'Evening'])[0]
    day_type = 'Weekend' if day in ['Sat', 'Sun'] else 'Weekday'
    holiday_time_encoded = (1 if holiday == 'Yes' else 0) * 24 + time
    
    time_bin_encoded = {'Early': 0, 'Morning': 1, 'Afternoon': 2, 'Evening': 3}.get(time_bin, 1)
    day_type_encoded = {'Weekday': 0, 'Weekend': 1}.get(day_type, 0)
    
    # Scale input
    user_input = np.array([[time, day_encoded, weather_encoded, holiday_encoded, time_bin_encoded, day_type_encoded, holiday_time_encoded]])
    user_input_scaled = scaler.transform(user_input)
    
    # Get predictions from all models
    predictions_list = []
    model_names = list(trained_models.keys())
    
    for i, (name, model) in enumerate(trained_models.items()):
        pred = model.predict(user_input_scaled)
        status_pred = le_status.inverse_transform(pred)[0]
        predictions_list.append(status_pred)
        
        # Display in columns (up to 5)
        if i < 5:
            col = st.columns(5)[i]
            with col:
                emoji = "🌟" if name == "Random Forest" else "🌲" if name == "Decision Tree" else "📊" if name == "Logistic Regression" else "🔸" if name == "SVM" else "📍"
                if status_pred == 'Open':
                    st.success(f"### {emoji} {name}\n### {status_pred}")
                else:
                    st.error(f"### {emoji} {name}\n### {status_pred}")
    
    # Final prediction with majority voting
    from collections import Counter
    final_prediction = Counter(predictions_list).most_common(1)[0][0]
    confidence = Counter(predictions_list).most_common(1)[0][1] / len(predictions_list) * 100
    
    st.markdown("---")
    if final_prediction == 'Open':
        st.balloons()
        st.success(f"""
        ### 🎯 FINAL PREDICTION: {final_prediction}
        #### ✅ Confidence: {confidence:.0f}%
        #### 💡 Advice: The place is open! You can visit.
        """)
    else:
        st.error(f"""
        ### 🎯 FINAL PREDICTION: {final_prediction}
        #### ❌ Confidence: {confidence:.0f}%
        #### 💡 Advice: The place is closed. Check another time.
        """)

# -------------------------------
# DATA EXPLORATION
# -------------------------------
st.markdown("---")
with st.expander("📊 Explore Raw Data"):
    st.dataframe(df, use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Statistical Summary")
        st.dataframe(df.describe())
    with col2:
        st.subheader("Data Info")
        st.dataframe(pd.DataFrame({'Column': df.columns, 'Data Type': df.dtypes.values}))

st.markdown("---")
st.markdown("### 🚀 Built with Streamlit | Machine Learning | Smart Queue System")