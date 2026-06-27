import streamlit as st
import pandas as pd
from groq import Groq
import plotly.express as px

# ---- PAGE SETUP ----
st.set_page_config(
    page_title="AI CSV Data Analyst",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI CSV Data Analyst")
st.write("Upload any CSV file, ask a question, and get AI insights with charts!")

# ---- SIDEBAR ----
st.sidebar.title("⚙️ Settings")
api_key = st.sidebar.text_input("Enter your Groq API Key", type="password")
st.sidebar.markdown("Get free key at **console.groq.com**")

# ---- FILE UPLOAD ----
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    # Load CSV
    df = pd.read_csv(uploaded_file, encoding="latin1")

    st.success(f"✅ File loaded! {df.shape[0]} rows and {df.shape[1]} columns found.")

    # Show preview
    st.subheader("📋 Data Preview")
    st.dataframe(df.head(10))

    # ---- QUESTION BOX ----
    st.subheader("💬 Ask a Question")
    question = st.text_input("Type your question about the data",
                             placeholder="e.g. Which region has highest sales?")

    if st.button("🔍 Analyse"):

        if not api_key:
            st.error("Please enter your Groq API key in the sidebar!")

        elif not question:
            st.error("Please type a question first!")

        else:
            # ---- AI ANSWER ----
            with st.spinner("🤖 AI is thinking..."):
                client = Groq(api_key=api_key)
                sample_data = df.head(50).to_string()

                prompt = f"""
                You are a data analyst. Here is a sample of a dataset:

                {sample_data}

                Answer this question in simple English in 4-5 lines:
                {question}
                """

                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": prompt}]
                )

                answer = response.choices[0].message.content

            st.subheader("🧠 AI Answer")
            st.info(answer)

            # ---- AUTO CHARTS ----
            st.subheader("📊 Auto Generated Charts")

            numeric_cols = df.select_dtypes(include="number").columns.tolist()
            categorical_cols = df.select_dtypes(include="object").columns.tolist()

            if len(categorical_cols) > 0 and len(numeric_cols) > 0:
                cat_col = categorical_cols[0]
                num_col = numeric_cols[0]

                # Chart 1 - Bar chart
                col1, col2 = st.columns(2)

                with col1:
                    grouped = df.groupby(cat_col)[num_col].sum().reset_index()
                    fig1 = px.bar(
                        grouped,
                        x=cat_col,
                        y=num_col,
                        title=f"{num_col} by {cat_col}",
                        color=cat_col
                    )
                    st.plotly_chart(fig1, use_container_width=True)

                # Chart 2 - if date column exists show line chart
                with col2:
                    date_cols = [c for c in df.columns if "date" in c.lower()]
                    if date_cols:
                        df[date_cols[0]] = pd.to_datetime(df[date_cols[0]])
                        df["Month"] = df[date_cols[0]].dt.to_period("M").astype(str)
                        monthly = df.groupby("Month")[num_col].sum().reset_index()
                        fig2 = px.line(
                            monthly,
                            x="Month",
                            y=num_col,
                            title=f"{num_col} Over Time"
                        )
                        st.plotly_chart(fig2, use_container_width=True)
                    else:
                        fig2 = px.pie(
                            grouped,
                            names=cat_col,
                            values=num_col,
                            title=f"{num_col} Distribution"
                        )
                        st.plotly_chart(fig2, use_container_width=True)

                # Chart 3 - full width
                if len(numeric_cols) >= 2:
                    fig3 = px.scatter(
                        df,
                        x=numeric_cols[0],
                        y=numeric_cols[1],
                        title=f"{numeric_cols[0]} vs {numeric_cols[1]}",
                        color=categorical_cols[0] if categorical_cols else None
                    )
                    st.plotly_chart(fig3, use_container_width=True)

else:
    st.info("👆 Please upload a CSV file to get started!")