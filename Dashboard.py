import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import plotly.express as px
from sklearn.preprocessing import LabelEncoder

# ----------------------------
# Load dataset
# ----------------------------
data = pd.read_csv("c:\\Users\\Lenovo\\Downloads\\loan_default_prediction.csv")

# Encode employment_status for correlation heatmap
le = LabelEncoder()
data['employment_status'] = le.fit_transform(data['employment_status'])

# ----------------------------
# Streamlit Dashboard
# ----------------------------
st.title("📊 Loan Default Prediction Dashboard")

# Show raw data
st.subheader("Dataset Preview")
st.write(f"Total Records: {len(data)}")   # shows row count
st.dataframe(data)   # interactive table with scroll/search

# ----------------------------
# Distributions with custom colors
# ----------------------------
fig_income = px.histogram(
    data,
    x="income",
    nbins=30,
    title="Income Distribution",
    color_discrete_sequence=["#2ecc71"]  # green
)
st.plotly_chart(fig_income)

fig_loan = px.histogram(
    data,
    x="loan_amount",
    nbins=30,
    title="Loan Amount Distribution",
    color_discrete_sequence=["#3498db"]  # blue
)
st.plotly_chart(fig_loan)

# Employment status count with distinct colors per category
fig_emp = px.histogram(
    data,
    x="employment_status",
    color="employment_status",   # color by category
    title="Employment Status Count",
    color_discrete_sequence=px.colors.qualitative.Set2
)
st.plotly_chart(fig_emp)

# Loan default count with distinct colors for 0 vs 1
fig_default = px.histogram(
    data,
    x="default",
    color="default",   # color by default status
    title="Loan Default Count",
    color_discrete_sequence=["#2ecc71", "#e74c3c"]  # green vs red
)
st.plotly_chart(fig_default)

# ----------------------------
# Correlation Heatmap with new palette
# ----------------------------
st.subheader("Correlation Heatmap")
corr = data[['income','loan_amount','employment_status','default']].corr()
fig_heatmap = px.imshow(
    corr,
    text_auto=True,
    color_continuous_scale="Viridis",  # smoother gradient
    title="Correlation Heatmap"
)
st.plotly_chart(fig_heatmap)

# ----------------------------
# Interactive Filters
# ----------------------------
st.subheader("Interactive Filters")

# Filter by income range
income_range = st.slider(
    "Select Income Range",
    int(data['income'].min()),
    int(data['income'].max()),
    (10000, 50000)
)

filtered_data = data[(data['income'] >= income_range[0]) & (data['income'] <= income_range[1])]

st.write(f"Filtered Records: {len(filtered_data)}")
st.dataframe(filtered_data)   # show complete filtered dataset

fig_filtered = px.histogram(
    filtered_data,
    x="default",
    color="default",
    title="Default Count (Filtered by Income Range)",
    color_discrete_sequence=["#2ecc71", "#e74c3c"]
)
st.plotly_chart(fig_filtered)

# ----------------------------
# Download Option
# ----------------------------
st.subheader("Download Filtered Data")
csv = filtered_data.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download filtered data as CSV",
    data=csv,
    file_name="filtered_loan_data.csv",
    mime="text/csv",
)