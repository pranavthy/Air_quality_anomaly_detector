import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, roc_auc_score
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from utils.preprocessing import clean_data
from utils.visualization import plot_confusion
from utils.evaluation import accuracy, metrics

from algorithms.svm_classifier import SVMManual
from algorithms.knn_classifier import KNNManual


# Set page configuration
st.set_page_config(
    page_title="Air Quality Anomaly Detector", 
    layout="wide",
    page_icon="🌿"
)

# Main title
st.title("🌿 Air Quality Anomaly Detector")

# Sidebar navigation
st.sidebar.header("Navigation")
section = st.sidebar.radio("Go to", [
    "Upload Data", 
    "Anomaly Detection", 
    "Model Training", 
    "Prediction Demo"
])

# Global session state for data persistence
if "data" not in st.session_state:
    st.session_state.data = None
if "model" not in st.session_state:
    st.session_state.model = None
if "model_name" not in st.session_state:
    st.session_state.model_name = None
if "prediction_inputs" not in st.session_state:
    st.session_state.prediction_inputs = {}

# ----------------------------------------
# 1️⃣ UPLOAD DATA SECTION
# ----------------------------------------
if section == "Upload Data":
    st.header("📂 Upload your Air Quality Dataset")
    st.info("📌 Upload a CSV file with air quality sensor data")
    
    # File uploader
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Try different delimiters
            try:
                df = pd.read_csv(uploaded_file, sep=';', on_bad_lines='skip')
                st.success("✅ File loaded with semicolon delimiter")
            except:
                df = pd.read_csv(uploaded_file, sep=',', on_bad_lines='skip')
                st.success("✅ File loaded with comma delimiter")
            
            # Clean the data
            with st.spinner("Cleaning and processing data..."):
                df = clean_data(df)
                st.session_state.data = df
            
            st.success("✅ Data cleaned and processed successfully!")
            
            # Data preview
            st.subheader("📊 Data Preview")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Rows", df.shape[0])
            with col2:
                st.metric("Total Columns", df.shape[1])
            with col3:
                numeric_cols = len(df.select_dtypes(include=np.number).columns)
                st.metric("Numeric Columns", numeric_cols)
            
            # Show first 10 rows
            st.dataframe(df.head(10))
            
            # Data information
            col1, col2 = st.columns(2)
            
            with col1:
                if st.checkbox("Show summary statistics"):
                    st.subheader("Summary Statistics")
                    st.write(df.describe())
            
            with col2:
                if st.checkbox("Show data types"):
                    st.subheader("Data Types")
                    dtype_df = pd.DataFrame(df.dtypes, columns=['Data Type'])
                    st.write(dtype_df)
            
            # Check for anomaly column
            anomaly_cols = [col for col in df.columns if 'anomaly' in col.lower() or 'label' in col.lower() or 'target' in col.lower()]
            if anomaly_cols:
                st.success(f"🎯 Anomaly/Label column detected: **{anomaly_cols[0]}**")
                anomaly_counts = df[anomaly_cols[0]].value_counts()
                st.write("Class distribution:")
                st.write(anomaly_counts)
            else:
                st.info("ℹ️ No label column found. Anomaly detection will use unsupervised methods.")
                
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")
            st.info("💡 Tip: Make sure your CSV file uses either semicolon (;) or comma (,) as delimiter")
    else:
        st.info("👆 Please upload a CSV file to get started")

# ----------------------------------------
# 2️⃣ ANOMALY DETECTION SECTION
# ----------------------------------------
elif section == "Anomaly Detection":
    st.header("🔍 Unsupervised Anomaly Detection")
    st.info("Detects anomalies using Z-score and IQR methods")
    
    df = st.session_state.data
    if df is None:
        st.warning("⚠️ Please upload data first in the 'Upload Data' section.")
    else:
        # Get numeric columns only
        numeric_df = df.select_dtypes(include=np.number)
        
        if numeric_df.empty:
            st.error("❌ No numeric columns found in dataset!")
        else:
            st.write(f"**Numeric columns found:** {len(numeric_df.columns)}")
            
            with st.expander("View numeric column names"):
                st.write(numeric_df.columns.tolist())
            
            # Anomaly detection methods
            st.subheader("Anomaly Detection Settings")
            
            col1, col2 = st.columns(2)
            
            with col1:
                z_threshold = st.slider(
                    "Z-score threshold", 
                    min_value=1.0, 
                    max_value=5.0, 
                    value=3.0, 
                    step=0.1,
                    help="Lower threshold = more sensitive (more anomalies detected)"
                )
            
            with col2:
                iqr_multiplier = st.slider(
                    "IQR multiplier", 
                    min_value=1.0, 
                    max_value=3.0, 
                    value=1.5, 
                    step=0.1,
                    help="Lower multiplier = more sensitive (more anomalies detected)"
                )
            
            # Calculate anomalies
            with st.spinner("Detecting anomalies..."):
                # Z-score method
                z_scores = np.abs((numeric_df - numeric_df.mean()) / numeric_df.std())
                anomalies_z = (z_scores > z_threshold).any(axis=1)
                
                # IQR method
                Q1 = numeric_df.quantile(0.25)
                Q3 = numeric_df.quantile(0.75)
                IQR = Q3 - Q1
                anomalies_iqr = ((numeric_df < (Q1 - iqr_multiplier * IQR)) | 
                                (numeric_df > (Q3 + iqr_multiplier * IQR))).any(axis=1)
                
                # Combined anomalies
                combined_anomalies = anomalies_z | anomalies_iqr
                df_analysis = df.copy()
                df_analysis["Anomaly_Flag"] = combined_anomalies
                # Method agreement
                agreement = (anomalies_z == anomalies_iqr).mean() * 100
            
            # Display results
            st.subheader("📈 Detection Results")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Records", len(df))
            
            with col2:
                st.metric("Z-score Anomalies", anomalies_z.sum())
            
            with col3:
                st.metric("IQR Anomalies", anomalies_iqr.sum())
            
            with col4:
                st.metric("Combined Anomalies", combined_anomalies.sum())
            
            # Agreement between methods
            st.info(f"🔍 Method Agreement: {agreement:.1f}% of records classified the same by both methods")
            
            # Anomaly percentage
            anomaly_pct = (combined_anomalies.sum() / len(df)) * 100
            st.metric("Anomaly Percentage", f"{anomaly_pct:.1f}%")
            
            # Show anomalous records
            if combined_anomalies.sum() > 0:
                st.subheader("🚨 Anomalous Records")
                st.dataframe(df_analysis[combined_anomalies].head(10))
                
                # Download option
                csv = df_analysis[combined_anomalies].to_csv(index=False)
                st.download_button(
                    label="📥 Download Anomalous Records as CSV",
                    data=csv,
                    file_name="anomalous_records.csv",
                    mime="text/csv",
                )
            else:
                st.info("ℹ️ No anomalies detected with current threshold. Try lowering the threshold!")
            
            # Visualization
            st.subheader("📊 Visualization")
            
            if st.checkbox("Show anomaly scatter plot"):
                if len(numeric_df.columns) < 2:
                    st.warning("Need at least 2 numeric columns for scatter plot")
                else:
                    col_list = numeric_df.columns.tolist()
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        feature_x = st.selectbox("X-axis feature", col_list, key="x_axis")
                    
                    with col2:
                        # Default to second column if available, else first
                        default_y_index = 1 if len(col_list) > 1 else 0
                        feature_y = st.selectbox("Y-axis feature", col_list, index=default_y_index, key="y_axis")
                    
                    # Create scatter plot
                    fig, ax = plt.subplots(figsize=(10, 6))
                    
                    # Plot normal points
                    normal_points = df_analysis[~combined_anomalies]
                    ax.scatter(normal_points[feature_x], normal_points[feature_y], 
                              c='blue', alpha=0.6, s=30, label='Normal')
                    
                    # Plot anomaly points
                    anomaly_points = df_analysis[combined_anomalies]
                    ax.scatter(anomaly_points[feature_x], anomaly_points[feature_y], 
                              c='red', alpha=0.8, s=50, label='Anomaly')
                    
                    ax.set_xlabel(feature_x, fontsize=12)
                    ax.set_ylabel(feature_y, fontsize=12)
                    ax.set_title("Anomaly Detection Scatter Plot", fontsize=14, fontweight='bold')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    
                    st.pyplot(fig)
            
            # Feature-wise anomaly analysis
            if st.checkbox("Show feature-wise anomaly analysis"):
                st.subheader("Feature-wise Anomaly Count")
                
                # Calculate anomalies per feature
                feature_anomalies = {}
                for col in numeric_df.columns:
                    z_anomalies = (np.abs((numeric_df[col] - numeric_df[col].mean()) / numeric_df[col].std()) > z_threshold).sum()
                    iqr_anomalies = ((numeric_df[col] < (Q1[col] - iqr_multiplier * IQR[col])) | 
                                    (numeric_df[col] > (Q3[col] + iqr_multiplier * IQR[col]))).sum()
                    feature_anomalies[col] = {
                        'Z-score Anomalies': z_anomalies,
                        'IQR Anomalies': iqr_anomalies
                    }
                
                feature_df = pd.DataFrame(feature_anomalies).T
                st.dataframe(feature_df)

# ----------------------------------------
# 3️⃣ MODEL TRAINING SECTION
# ----------------------------------------
elif section == "Model Training":
    st.header("🧠 Train Supervised Models")
    st.info("Train ML models to predict anomalies using custom implementations")
    
    df = st.session_state.data
    if df is None:
        st.warning("⚠️ Please upload data first in the 'Upload Data' section.")
    else:
        # Find label column
        label_cols = [col for col in df.columns if col.lower() in ["label", "target", "anomaly", "is_anomaly", "outlier"]]
        
        if not label_cols:
            st.error("❌ No label column found in the dataset!")
            st.info("""
            To train supervised models, your data should contain a label column with one of these names:
            - `label`
            - `target` 
            - `anomaly`
            - `is_anomaly`
            - `outlier`
            
            If you don't have labels, use the 'Anomaly Detection' section to generate them automatically.
            """)
        else:
            label_col = label_cols[0]
            st.success(f"✅ Using target column: **{label_col}**")
            
            # Prepare features and target
            X = df.drop(columns=[label_col])
            y = df[label_col]
            
            # Check if y is binary
            unique_classes = y.unique()
            if len(unique_classes) != 2:
                st.warning(f"⚠️ Target column has {len(unique_classes)} unique values. Expected 2 for binary classification.")
                st.write("Unique values:", unique_classes)
            else:
                st.success(f"✅ Binary classification detected: Classes {unique_classes}")
            
            # Class distribution
            st.subheader("📊 Class Distribution")
            col1, col2 = st.columns(2)
            
            with col1:
                normal_count = (y == 0).sum() if 0 in y.values else (y == unique_classes[0]).sum()
                st.metric("Class 0 (Normal)", normal_count)
            
            with col2:
                anomaly_count = (y == 1).sum() if 1 in y.values else (y == unique_classes[1]).sum()
                st.metric("Class 1 (Anomaly)", anomaly_count)
            
            # Model selection and configuration
            st.subheader("⚙️ Model Configuration")
            
            col1, col2 = st.columns(2)
            
            with col1:
                model_name = st.selectbox(
                "Choose a model:",
                    ["SVM", "KNN"]
                )

            
            with col2:
                test_size = st.slider(
                    "Test set size (%)",
                    min_value=10,
                    max_value=40,
                    value=20,
                    step=5,
                    help="Percentage of data to use for testing"
                )
            
            # Model-specific parameters
            st.subheader("🔧 Model Parameters")
            
            if model_name == "SVM":
                col1, col2 = st.columns(2)
                with col1:
                    kernel = st.selectbox("Kernel", ["linear", "poly", "rbf", "sigmoid"], index=2)
                with col2:
                    C_value = st.slider("Regularization (C)", 0.1, 10.0, 1.0, 0.1)

            elif model_name == "KNN":
                col1, col2 = st.columns(2)
                with col1:
                    n_neighbors = st.slider("Number of Neighbors (k)", 1, 20, 5)
                with col2:
                    weight_option = st.selectbox("Weight Type", ["uniform", "distance"])

            
            # Train model button
            if st.button("🚀 Train Model", type="primary", use_container_width=True):
                with st.spinner("Training model... This may take a few moments"):
                    try:
                        # Split the data
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, 
                            test_size=test_size/100, 
                            random_state=42,
                            stratify=y
                        )
                        
                        st.success(f"✅ Data split: {len(X_train)} training, {len(X_test)} test samples")
                        
                        # Initialize and train model
                        if model_name == "SVM":
                            model = SVMManual(kernel=kernel, C=C_value)
                        elif model_name == "KNN":
                            model = KNNManual(n_neighbors=n_neighbors, weights=weight_option)

                        
                        # Train model
                        model.fit(X_train.values, y_train.values)
                        
                        # Make predictions
                        y_pred = model.predict(X_test.values)
                        
                        # Store model in session state
                        st.session_state.model = model
                        st.session_state.model_name = model_name
                        
                        # Calculate metrics
                        accuracy_score = accuracy(y_test.values, y_pred)
                        model_metrics = metrics(y_test.values, y_pred)
                        
                        # Display results
                        st.success("✅ Model trained successfully!")
                        
                        # Performance metrics
                        st.subheader("🎯 Performance Metrics")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Accuracy", f"{model_metrics['accuracy']:.2%}")
                        
                        with col2:
                            st.metric("Precision", f"{model_metrics['precision']:.2%}")
                        
                        with col3:
                            st.metric("Recall", f"{model_metrics['recall']:.2%}")
                        
                        with col4:
                            st.metric("F1-Score", f"{model_metrics['f1']:.2%}")
                        
                        # Detailed classification report
                        st.subheader("📊 Detailed Classification Report")
                        st.text(classification_report(y_test, y_pred, target_names=['Normal', 'Anomaly']))
                        
                        # Confusion matrix
                        st.subheader("🔲 Confusion Matrix")
                        cm = confusion_matrix(y_test, y_pred)
                        cm_fig = plot_confusion(cm, labels=["Normal", "Anomaly"])
                        st.pyplot(cm_fig)

                        # --- ROC Curve and AUC ---
                        try:
                            if hasattr(model, "predict_proba"):
                                y_prob = model.predict_proba(X_test)[:, 1]
                            elif hasattr(model, "decision_function"):
                                y_prob = model.decision_function(X_test)
                                # Normalize to [0, 1]
                                y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min())
                            else:
                                y_prob = None

                            if y_prob is not None:
                                fpr, tpr, _ = roc_curve(y_test, y_prob)
                                roc_auc = auc(fpr, tpr)

                                st.subheader("📈 ROC Curve and AUC Score")
                                fig, ax = plt.subplots()
                                ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
                                ax.plot([0, 1], [0, 1], "k--")
                                ax.set_xlabel("False Positive Rate")
                                ax.set_ylabel("True Positive Rate")
                                ax.set_title(f"ROC Curve for {model_name}")
                                ax.legend(loc="lower right")
                                st.pyplot(fig)

                                st.success(f"**AUC Score:** {roc_auc:.3f}")
                            else:
                                st.info("⚠️ ROC Curve not available for this model (no probability output).")
                        except Exception as e:
                            st.warning(f"ROC/AUC calculation skipped: {e}")

                        
                        # Model information
                        st.subheader("ℹ️ Model Information")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.info(f"""
                            **Model Type:** {model_name}
                            **Training Samples:** {len(X_train):,}
                            **Test Samples:** {len(X_test):,}
                            **Number of Features:** {X_train.shape[1]}
                            """)
                        
                        with col2:
                            st.info(f"""
                            **Class 0 (Normal):** {normal_count:,}
                            **Class 1 (Anomaly):** {anomaly_count:,}
                            **Test Size:** {test_size}%
                            **Random State:** 42
                            """)
                        
                    except Exception as e:
                        st.error(f"❌ Error during model training: {str(e)}")
                        st.info("💡 Tip: Make sure your target column contains only two classes (0 and 1)")

# ----------------------------------------
# 4️⃣ PREDICTION DEMO SECTION
# ----------------------------------------
elif section == "Prediction Demo":
    st.header("🔮 Real-time Anomaly Prediction")
    st.info("Enter sensor values to check if the reading is anomalous using the trained model")
    
    df = st.session_state.data
    model = st.session_state.model
    model_name = st.session_state.model_name
    
    if df is None:
        st.warning("⚠️ Please upload data first in the 'Upload Data' section.")
    elif model is None:
        st.warning("⚠️ Please train a model first in the 'Model Training' section.")
    else:
        st.success(f"✅ Using trained model: **{model_name}**")
        
        # Get numeric columns for input
        numeric_df = df.select_dtypes(include=np.number)
        
        if numeric_df.empty:
            st.error("❌ No numeric columns found in dataset!")
        else:
            # Remove label column if present
            label_cols = [col for col in numeric_df.columns if col.lower() in ["label", "target", "anomaly", "is_anomaly", "outlier"]]
            if label_cols:
                feature_cols = [col for col in numeric_df.columns if col not in label_cols]
            else:
                feature_cols = numeric_df.columns.tolist()
            
            st.subheader("📝 Enter Sensor Values")
            st.info("Fill in the values for each sensor measurement")
            
            # Initialize session state for input values if not exists
            if "prediction_inputs" not in st.session_state:
                st.session_state.prediction_inputs = {}
                # Initialize with mean values
                for col_name in feature_cols:
                    st.session_state.prediction_inputs[col_name] = float(numeric_df[col_name].mean())
            
            # Create input form in columns
            input_values = {}
            cols = st.columns(3)
            
            for idx, col_name in enumerate(feature_cols):
                col_idx = idx % 3
                with cols[col_idx]:
                    # Get column statistics for guidance
                    col_min = float(numeric_df[col_name].min())
                    col_max = float(numeric_df[col_name].max())
                    col_mean = float(numeric_df[col_name].mean())
                    col_std = float(numeric_df[col_name].std())
                    
                    # Use a unique key for each input and store in session state
                    input_value = st.number_input(
                        label=f"{col_name}",
                        min_value=float(col_min),
                        max_value=float(col_max),
                        value=float(st.session_state.prediction_inputs.get(col_name, col_mean)),
                        step=float(max(col_std/10, 0.1)),
                        help=f"Range: {col_min:.2f} to {col_max:.2f}, Mean: {col_mean:.2f}",
                        key=f"pred_{col_name}"  # Unique key for each input
                    )
                    
                    # Store the current value
                    input_values[col_name] = input_value
                    st.session_state.prediction_inputs[col_name] = input_value
            
            # Display input summary
            st.subheader("📋 Input Summary")
            input_df = pd.DataFrame([input_values])
            st.dataframe(input_df.style.format("{:.2f}"))
            
            # Prediction button
            if st.button("🔍 Detect Anomaly", type="primary", use_container_width=True):
                with st.spinner("Analyzing sensor data..."):
                    try:
                        # Prepare input for prediction - ensure correct order
                        input_features = []
                        for col_name in feature_cols:
                            input_features.append(input_values[col_name])
                        
                        input_array = np.array([input_features])
                        
                        # Make prediction
                        prediction = model.predict(input_array)[0]
                        
                        # Additional statistical check
                        feature_means = numeric_df[feature_cols].mean().values
                        feature_stds = numeric_df[feature_cols].std().values
                        z_scores = np.abs((input_array - feature_means) / feature_stds)
                        statistical_anomaly = (z_scores > 3).any()
                        
                        # Display results
                        st.subheader("🎯 Prediction Results")
                        
                        if prediction == 1 or statistical_anomaly:
                            st.error("🚨 **ANOMALY DETECTED!**")
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.warning("""
                                **Possible causes:**
                                - Sensor malfunction
                                - Pollution spike
                                - Environmental incident
                                - Data collection error
                                """)
                            
                            with col2:
                                st.info("""
                                **Recommended actions:**
                                - Verify sensor calibration
                                - Check for external factors
                                - Review recent maintenance
                                - Contact environmental agency if needed
                                """)
                            
                            # Show which features are anomalous
                            anomalous_features = []
                            for i, col in enumerate(feature_cols):
                                if z_scores[0][i] > 2:  # > 2 standard deviations
                                    anomalous_features.append(f"{col} (z-score: {z_scores[0][i]:.2f})")
                            
                            if anomalous_features:
                                st.write("**Most anomalous features:**")
                                for feature in anomalous_features[:5]:  # Show top 5
                                    st.write(f"- {feature}")
                                    
                        else:
                            st.success("✅ **NORMAL READING**")
                            st.info("All sensor values appear to be within normal operating ranges.")
                        
                        # Additional information
                        with st.expander("📊 Technical Details"):
                            st.write("**Model Prediction:**", "Anomaly" if prediction == 1 else "Normal")
                            st.write("**Statistical Check:**", "Anomaly" if statistical_anomaly else "Normal")
                            st.write("**Z-score Analysis:**")
                            z_df = pd.DataFrame({
                                'Feature': feature_cols,
                                'Value': input_features,
                                'Z-score': z_scores[0],
                                'Status': ['⚠️ Anomalous' if z > 2 else '✅ Normal' for z in z_scores[0]]
                            })
                            st.dataframe(z_df.style.format({"Value": "{:.2f}", "Z-score": "{:.2f}"}))
                            
                    except Exception as e:
                        st.error(f"❌ Error during prediction: {str(e)}")
                        st.info("This might be due to feature mismatch. Please retrain the model with current data.")
            
            # Quick test buttons
            st.subheader("🧪 Quick Tests")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("🧪 Test Normal Values", use_container_width=True):
                    # Set all values to mean
                    for col_name in feature_cols:
                        st.session_state.prediction_inputs[col_name] = float(numeric_df[col_name].mean())
                    st.rerun()
            
            with col2:
                if st.button("⚠️ Test Mild Anomaly", use_container_width=True):
                    # Set one value to mean + 2std
                    for i, col_name in enumerate(feature_cols):
                        if i == 0:  # First feature
                            st.session_state.prediction_inputs[col_name] = float(numeric_df[col_name].mean() + 2 * numeric_df[col_name].std())
                        else:
                            st.session_state.prediction_inputs[col_name] = float(numeric_df[col_name].mean())
                    st.rerun()
            
            with col3:
                if st.button("🚨 Test Extreme Anomaly", use_container_width=True):
                    # Set one value to mean + 4std
                    for i, col_name in enumerate(feature_cols):
                        if i == 0:  # First feature
                            st.session_state.prediction_inputs[col_name] = float(numeric_df[col_name].mean() + 4 * numeric_df[col_name].std())
                        else:
                            st.session_state.prediction_inputs[col_name] = float(numeric_df[col_name].mean())
                    st.rerun()

            # Reset button
            if st.button("🔄 Reset All Inputs", use_container_width=True):
                for col_name in feature_cols:
                    st.session_state.prediction_inputs[col_name] = float(numeric_df[col_name].mean())
                st.rerun()

# Footer
st.sidebar.markdown("---")
st.sidebar.info(
    "🌿 **Air Quality Anomaly Detector**\n\n"
)