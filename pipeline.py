import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

REQUIRED_COLUMNS = [
    "Customer ID", "Age", "Loyalty Member", "Product Type",
    "Rating", "Order Status", "Total Price", "Purchase Date", "Add-on Total"
]

def run_customer_pipeline(df: pd.DataFrame, churn_threshold_days: int = 90, optimal_k: int = 4):
    # 1. Validate Schema
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Uploaded file is missing required columns: {missing_cols}")

    df = df.copy()
    df["Purchase Date"] = pd.to_datetime(df["Purchase Date"], errors="coerce")
    numeric_cols = ["Total Price", "Unit Price", "Quantity", "Rating", "Add-on Total", "Age"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop invalid rows
    valid_tx_df = df.dropna(subset=["Customer ID", "Purchase Date", "Total Price"]).copy()
    valid_tx_df = valid_tx_df[valid_tx_df["Total Price"] >= 0]
    snapshot_date = valid_tx_df["Purchase Date"].max() + pd.Timedelta(days=1)

    # 2. Aggregate to Customer Level (RFM + Behavior)
    customer_df = (
        valid_tx_df.groupby("Customer ID")
        .agg(
            Recency=("Purchase Date", lambda x: (snapshot_date - x.max()).days),
            Frequency=("Purchase Date", "count"),
            Product_Spend=("Total Price", "sum"),
            Addon_Spend=("Add-on Total", "sum"),
            Avg_Rating=("Rating", "mean"),
            Age=("Age", "first"),
            Loyalty_Member=(
                "Loyalty Member",
                lambda x: 1 if str(x.iloc[0]).strip().lower() in ["yes", "true", "1"] else 0,
            ),
            Cancelled_Orders=(
                "Order Status",
                lambda x: x.astype(str).str.lower().isin(["cancelled", "returned"]).sum(),
            ),
        )
        .reset_index()
    )

    customer_df["Monetary"] = customer_df["Product_Spend"] + customer_df["Addon_Spend"]
    customer_df["Cancellation_Rate"] = customer_df["Cancelled_Orders"] / customer_df["Frequency"]
    customer_df["Avg_Rating"] = customer_df["Avg_Rating"].fillna(customer_df["Avg_Rating"].median())
    customer_df["Churned"] = (customer_df["Recency"] > churn_threshold_days).astype(int)

    # Add-on attachment & primary product type
    valid_tx_df["Has_Addon"] = (valid_tx_df["Add-on Total"].fillna(0) > 0).astype(int)
    primary_prod = (
        valid_tx_df.groupby("Customer ID")["Product Type"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown")
        .reset_index()
        .rename(columns={"Product Type": "Primary_Product_Type"})
    )
    addon_stats = (
        valid_tx_df.groupby("Customer ID")["Has_Addon"]
        .mean()
        .reset_index()
        .rename(columns={"Has_Addon": "Addon_Attachment_Rate"})
    )
    customer_df = customer_df.merge(primary_prod, on="Customer ID", how="left")
    customer_df = customer_df.merge(addon_stats, on="Customer ID", how="left")
    customer_df["Addon_Attachment_Rate"] = customer_df["Addon_Attachment_Rate"].fillna(0.0)

    # 3. Customer Segmentation (K-Means & PCA)
    seg_features = [
        "Recency", "Frequency", "Monetary", "Avg_Rating",
        "Age", "Loyalty_Member", "Cancellation_Rate"
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customer_df[seg_features])

    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    customer_df["Segment"] = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)
    customer_df["PCA1"] = pca_coords[:, 0]
    customer_df["PCA2"] = pca_coords[:, 1]

    # 4. Predictive Churn Modeling (Random Forest)
    churn_features = [
        "Frequency", "Monetary", "Avg_Rating", "Age",
        "Loyalty_Member", "Cancellation_Rate", "Segment"
    ]
    X_churn = pd.get_dummies(customer_df[churn_features], columns=["Segment"], drop_first=True)
    y_churn = customer_df["Churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_churn, y_churn, test_size=0.25, random_state=42, stratify=y_churn
    )
    rf_classifier = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf_classifier.fit(X_train, y_train)

    y_prob = rf_classifier.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_prob)
    customer_df["Churn_Risk_Score"] = rf_classifier.predict_proba(X_churn)[:, 1]

    metrics = {
        "total_customers": len(customer_df),
        "churn_rate": customer_df["Churned"].mean(),
        "roc_auc": roc_auc
    }
    return customer_df, metrics