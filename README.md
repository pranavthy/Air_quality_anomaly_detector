# Air Quality Anomaly Detector

Run the Streamlit app:

```
pip install -r requirements.txt
streamlit run app_air_quality_anomaly_detector.py
```

This project supports both unsupervised anomaly detection (Z-score, IQR, Mahalanobis)
and supervised classification if your CSV contains a binary label column named:
`anomaly`, `is_anomaly`, `label`, `target`, or `outlier`.

Manual algorithms are included in `algorithms/`.
