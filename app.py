import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -------------------------------
# App Title
# -------------------------------
st.set_page_config(page_title="K-Means Clustering App", layout="centered")
st.title("📊 K-Means Clustering Application")

# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("kmeans.csv")

try:
    df = load_data()
    st.success("Dataset loaded successfully")
except FileNotFoundError:
    st.error("❌ kmeans.csv file not found. Please place it in the same folder as app.py")
    st.stop()

# -------------------------------
# Show Dataset
# -------------------------------
st.subheader("Dataset Preview")
st.dataframe(df.head())

# -------------------------------
# Select Numeric Columns
# -------------------------------
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

if len(numeric_cols) < 2:
    st.error("❌ Dataset must contain at least two numeric columns")
    st.stop()

st.subheader("Select Features for Clustering")
features = st.multiselect(
    "Choose columns",
    numeric_cols,
    default=numeric_cols[:2]
)

if len(features) < 2:
    st.warning("⚠️ Please select at least two features")
    st.stop()

X = df[features]

# -------------------------------
# Feature Scaling
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------
# Select Number of Clusters
# -------------------------------
st.subheader("K-Means Settings")
k = st.slider("Select number of clusters (K)", min_value=2, max_value=10, value=3)

# -------------------------------
# Apply K-Means
# -------------------------------
kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

# -------------------------------
# Display Clustered Data
# -------------------------------
st.subheader("Clustered Dataset")
st.dataframe(df)

# -------------------------------
# Visualization
# -------------------------------
st.subheader("Cluster Visualization")

fig, ax = plt.subplots()
scatter = ax.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=clusters
)

ax.set_xlabel(features[0])
ax.set_ylabel(features[1])
ax.set_title("K-Means Clustering Result")

st.pyplot(fig)

# -------------------------------
# Download Result
# -------------------------------
st.subheader("Download Result")
csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download Clustered CSV",
    csv,
    "kmeans_clustered_output.csv",
    "text/csv"
)
