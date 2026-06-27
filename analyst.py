import pandas as pd
from groq import Groq
import plotly.express as px

# Connect to Groq
client = Groq(api_key="your_groq_api_key_here")

# Load CSV
df = pd.read_csv("superstore.csv", encoding="latin1")
print("CSV loaded successfully!")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

# ---- CHART 1: Sales by Region (Bar Chart) ----
region_sales = df.groupby("Region")["Sales"].sum().reset_index()
fig1 = px.bar(
    region_sales,
    x="Region",
    y="Sales",
    title="Total Sales by Region",
    color="Region"
)
fig1.show()

# ---- CHART 2: Sales over Time (Line Chart) ----
df["Order Date"] = pd.to_datetime(df["Order Date"])
df["Month"] = df["Order Date"].dt.to_period("M").astype(str)
monthly_sales = df.groupby("Month")["Sales"].sum().reset_index()
fig2 = px.line(
    monthly_sales,
    x="Month",
    y="Sales",
    title="Monthly Sales Trend"
)
fig2.show()

# ---- CHART 3: Sales by Category (Bar Chart) ----
category_sales = df.groupby("Category")["Sales"].sum().reset_index()
fig3 = px.bar(
    category_sales,
    x="Category",
    y="Sales",
    title="Sales by Product Category",
    color="Category"
)
fig3.show()

# ---- AI ANALYSIS ----
sample_data = df.head(50).to_string()
question = "Which region has the highest sales and what is the trend?"

prompt = f"""
You are a data analyst. Here is a sample of a dataset:

{sample_data}

Answer this question in simple English in 3-4 lines:
{question}
"""

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": prompt}]
)

print("\n--- AI Answer ---")
print(response.choices[0].message.content)