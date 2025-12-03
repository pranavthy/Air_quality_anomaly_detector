import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def clean_data(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            except:
                pass
    
    df = df.fillna(method='ffill')
    df = df.fillna(0)
    
    if 'label' not in df.columns and 'anomaly' not in df.columns and 'is_anomaly' not in df.columns:
        numeric_df = df.select_dtypes(include=np.number)
        if not numeric_df.empty:
            z_scores = np.abs((numeric_df - numeric_df.mean()) / numeric_df.std())
            anomalies = (z_scores > 3).any(axis=1)
            df['anomaly'] = anomalies.astype(int)
    
    return df

def encode_scale_fit(X_train, X_test):
    encoders = {}
    for col in X_train.columns:
        if X_train[col].dtype == object or X_train[col].dtype.name == 'category':
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col].astype(str))
            X_test[col] = le.transform(X_test[col].astype(str))
            encoders[col] = le

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    if numeric_cols:
        X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
        X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    return X_train, X_test, encoders, scaler