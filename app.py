# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    classification_report, confusion_matrix
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Data AI Assistant ", layout="wide")
st.title("Data  AI Assistant ")

# ----------------------------
# Helper functions
# ----------------------------
def fix_arrow_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make dataframe Arrow-friendly / Streamlit-friendly:
    - Convert pandas nullable integer types (Int64) to float64
    - Convert pandas extension types to standard numpy types
    - Ensure object columns are strings (not mixed types)
    """
    df = df.copy()
    # convert extension integer types to regular numeric types
    for col in df.columns:
        # If it's pandas nullable Int64 or other extension integer:
        if pd.api.types.is_integer_dtype(df[col].dtype) and getattr(df[col].dtype, "name", "").startswith("Int"):
            df[col] = df[col].astype("float64")
        # convert boolean extension to bool
        if getattr(df[col].dtype, "name", "") == "BooleanDtype":
            df[col] = df[col].astype(bool)
        # convert object-like mixed types to string to avoid Arrow inferring issues
        if df[col].dtype == "object":
            df[col] = df[col].astype("string").astype("str")
    # Try to infer objects to normal types where possible
    try:
        df = df.infer_objects()
    except Exception:
        pass
    return df

def evaluate_classification(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}

def evaluate_regression(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}

def plot_confusion_matrix(y_true, y_pred, labels=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=labels if labels is not None else True,
                yticklabels=labels if labels is not None else True)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return fig

# ----------------------------
# Sidebar navigation
# ----------------------------
page = st.sidebar.selectbox("Navigation", [
    "Home", "Upload Data", "Smart Insights", "Data Cleaning", "Chart Generator", "ML Trainer & Eval", "Download"
])

# ----------------------------
# HOME
# ----------------------------
if page == "Home":
    st.header(" Welcome to Data AI Assistant")
    st.markdown("""
    """)

# ----------------------------
# UPLOAD DATA
# ----------------------------
elif page == "Upload Data":
    st.header("Upload your dataset ")
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            # fix dtypes right away
            df = df.convert_dtypes()
            df = fix_arrow_types(df)
            st.session_state["df"] = df
            st.success("File loaded and dtypes fixed.")
            st.write("Preview (first 10 rows):")
            st.dataframe(df.head(10))
            st.write("Columns and dtypes:")
            st.dataframe(df.dtypes.rename("dtype"))
        except Exception as e:
            st.error(f"Failed to read file: {e}")

# ----------------------------
# SMART INSIGHTS
# ----------------------------
elif page == "Smart Insights":
    if "df" not in st.session_state:
        st.error("Upload data first on 'Upload Data' tab.")
    else:
        df = st.session_state["df"]
        st.header(" Smart Insights (Dataset Overview)")
        st.markdown(f"**Rows:** {df.shape[0]}  •  **Columns:** {df.shape[1]}")
        st.subheader("Missing values")
        st.dataframe(df.isna().sum().to_frame("missing_count"))

        st.subheader("Numeric summary")
        st.dataframe(df.describe().transpose())

        st.subheader("Categorical overview (top values)")
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        if cat_cols:
            for c in cat_cols:
                st.write(f"**{c}**")
                st.write(df[c].value_counts().head(8))
        else:
            st.info("No categorical columns detected.")

        if len(df.select_dtypes(include=np.number).columns) > 1:
            st.subheader("Correlation matrix")
            num_df = df.select_dtypes(include=np.number)
            fig, ax = plt.subplots(figsize=(8,6))
            sns.heatmap(num_df.corr(), annot=True, cmap="coolwarm", ax=ax)
            st.pyplot(fig, use_container_width=True)

# ----------------------------
# DATA CLEANING
# ----------------------------
elif page == "Data Cleaning":
    if "df" not in st.session_state:
        st.warning("Upload data first.")
    else:
        df = st.session_state["df"]
        st.header("🧹 Data Cleaning Tools")
        st.write("Preview:")
        st.dataframe(df.head())

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Remove duplicates"):
                df.drop_duplicates(inplace=True)
                st.session_state["df"] = df
                st.success("Duplicates removed")
        with col2:
            if st.button("Drop rows with any NA"):
                df.dropna(axis=0, how="any", inplace=True)
                st.session_state["df"] = df
                st.success("Rows with NA dropped")
        with col3:
            if st.button("Fill missing (auto)"):
                for col in df.columns:
                    if df[col].dtype == "object":
                        try:
                            mode = df[col].mode().iloc[0]
                            df[col].fillna(mode, inplace=True)
                        except Exception:
                            df[col].fillna("", inplace=True)
                    else:
                        try:
                            df[col].fillna(df[col].median(), inplace=True)
                        except Exception:
                            df[col].fillna(0, inplace=True)
                st.session_state["df"] = df
                st.success("Missing values filled (mode / median)")

        if st.button("Lowercase text columns"):
            for col in df.select_dtypes(include="object"):
                df[col] = df[col].astype("string").str.lower()
            st.session_state["df"] = df
            st.success("Lowercased text columns")

        st.markdown("### Column types after cleaning")
        # re-fix dtypes for Streamlit safety
        df = df.convert_dtypes()
        df = fix_arrow_types(df)
        st.session_state["df"] = df
        st.dataframe(df.dtypes.rename("dtype"))

# ----------------------------
# CHART GENERATOR
# ----------------------------
elif page == "Chart Generator":
    if "df" not in st.session_state:
        st.error("Upload data first.")
    else:
        df = st.session_state["df"]
        st.header(" Chart Generator — choose X and Y explicitly")

        # Choose chart
        chart = st.selectbox("Chart type", [
            "Bar", "Line", "Scatter", "Histogram", "Pie", "Box", "PairPlot", "Heatmap"
        ])

        # Choose X and Y (Y optional for some charts)
        x_col = st.selectbox("Select X column", df.columns, index=0)
        y_col = None
        if chart not in ["Pie", "PairPlot", "Heatmap"]:
            # for charts that need Y
            y_col = st.selectbox("Select Y column (numeric preferred)", df.columns, index=min(1, len(df.columns)-1))

        # color option
        color_col = None
        if st.checkbox("Color by column (optional)"):
            color_col = st.selectbox("Color column", df.columns)

        if st.button("Generate chart"):
            try:
                if chart == "Bar":
                    fig = px.bar(df, x=x_col, y=y_col, color=color_col, title=f"{y_col} by {x_col}", color_discrete_sequence=px.colors.qualitative.Set2)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart == "Line":
                    fig = px.line(df, x=x_col, y=y_col, color=color_col, title=f"{y_col} over {x_col}", color_discrete_sequence=px.colors.sequential.Viridis)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart == "Scatter":
                    fig = px.scatter(df, x=x_col, y=y_col, color=color_col, title=f"{y_col} vs {x_col}", color_discrete_sequence=px.colors.qualitative.Bold)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart == "Histogram":
                    fig = px.histogram(df, x=x_col, color=color_col, title=f"Histogram of {x_col}", color_discrete_sequence=px.colors.sequential.Plasma)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart == "Pie":
                    fig = px.pie(df, names=x_col, title=f"Pie of {x_col}", color_discrete_sequence=px.colors.qualitative.Set3)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart == "Box":
                    fig = px.box(df, x=x_col, y=y_col, color=color_col, title=f"Box plot {y_col} by {x_col}", color_discrete_sequence=px.colors.qualitative.Pastel)
                    st.plotly_chart(fig, use_container_width=True)

                elif chart == "PairPlot":
                    num_df = df.select_dtypes(include=np.number)
                    if num_df.shape[1] < 2:
                        st.error("Need at least 2 numeric columns for pairplot.")
                    else:
                        pair_fig = sns.pairplot(num_df)
                        st.pyplot(pair_fig)

                elif chart == "Heatmap":
                    num_df = df.select_dtypes(include=np.number)
                    if num_df.shape[1] < 2:
                        st.error("Need at least 2 numeric columns for heatmap.")
                    else:
                        fig, ax = plt.subplots(figsize=(8,6))
                        sns.heatmap(num_df.corr(), annot=True, cmap="vlag", ax=ax)
                        st.pyplot(fig)

            except Exception as e:
                st.error(f"Chart failed: {e}")

# ----------------------------
# ML TRAINER & EVALUATION
# ----------------------------
elif page == "ML Trainer & Eval" or page == "ML Trainer & Eval".replace("ML Trainer & Eval", "ML Trainer & Eval"):
    # Accept users who keep older label "ML Preview" — but sidebar must match case
    if "df" not in st.session_state:
        st.error("Upload data first.")
    else:
        df = st.session_state["df"]
        st.header("ML Trainer & Evaluation ")

        # Let user pick target
        target = st.selectbox("Select target column", df.columns, index=len(df.columns)-1)

        # Prepare X,y with safe conversions
        X = df.drop(columns=[target]).copy()
        y = df[target].copy()

        # Simple encoding for target if needed
        is_classification = False
        if y.dtype == "object" or y.nunique() <= 15:
            is_classification = True
            le = LabelEncoder()
            try:
                y_enc = le.fit_transform(y.astype(str))
            except Exception:
                y_enc = le.fit_transform(y.fillna("NA").astype(str))
            y_used = y_enc
        else:
            # numeric regression target
            y_used = pd.to_numeric(y, errors="coerce")
            # drop rows with NaN target
            valid_idx = ~y_used.isna()
            X = X.loc[valid_idx]
            y_used = y_used.loc[valid_idx]

        # Prepare X: one-hot categorical features
        X_pre = pd.get_dummies(X.astype(str), drop_first=True)

        st.write(f"Features: {X_pre.shape[1]} columns after encoding. Samples: {X_pre.shape[0]}")

        # Train/test split
        test_size = st.slider("Test size (fraction)", 0.1, 0.5, 0.25)
        random_state = st.number_input("Random state (seed)", min_value=0, max_value=9999, value=42)

        X_train, X_test, y_train, y_test = train_test_split(X_pre, y_used, test_size=test_size, random_state=random_state)

        st.write("### Models to train (you can toggle)")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            use_logreg = st.checkbox("Logistic Regression / Linear Regression", value=True)
        with col_b:
            use_dt = st.checkbox("Decision Tree", value=True)
        with col_c:
            use_rf = st.checkbox("Random Forest", value=True)

        # Instantiate models
        models = {}
        if is_classification:
            if use_logreg:
                models["Logistic Regression"] = LogisticRegression(max_iter=2000)
            if use_dt:
                models["Decision Tree"] = DecisionTreeClassifier()
            if use_rf:
                models["Random Forest"] = RandomForestClassifier()
        else:
            if use_logreg:
                models["Linear Regression"] = LinearRegression()
            if use_dt:
                models["Decision Tree"] = DecisionTreeRegressor()
            if use_rf:
                models["Random Forest"] = RandomForestRegressor()

        if st.button("Train and Evaluate"):
            st.info("Training models... this may take a few seconds depending on data size.")
            results = []
            trained_models = {}

            for name, model in models.items():
                try:
                    model.fit(X_train, y_train)
                    preds_test = model.predict(X_test)

                    # Evaluate on test set
                    if is_classification:
                        metrics_test = evaluate_classification(y_test, preds_test)
                        # cross-validated predictions on whole dataset
                        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
                        y_cv_pred = cross_val_predict(model, X_pre, y_used, cv=cv)
                        metrics_cv = evaluate_classification(y_used, y_cv_pred)
                        # collect
                        results.append({
                            "Model": name,
                            "Eval (test)": metrics_test,
                            "Eval (cv whole dataset)": metrics_cv
                        })
                    else:
                        metrics_test = evaluate_regression(y_test, preds_test)
                        cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
                        y_cv_pred = cross_val_predict(model, X_pre, y_used, cv=cv)
                        metrics_cv = evaluate_regression(y_used, y_cv_pred)
                        results.append({
                            "Model": name,
                            "Eval (test)": metrics_test,
                            "Eval (cv whole dataset)": metrics_cv
                        })

                    trained_models[name] = model
                except Exception as e:
                    st.error(f"Model {name} failed: {e}")

            # Display results
            st.write("###  Results Summary")
            # Build readable table for test metrics (flattened)
            rows = []
            for r in results:
                name = r["Model"]
                row = {"Model": name}
                test_metrics = r["Eval (test)"]
                cv_metrics = r["Eval (cv whole dataset)"]
                # flatten metrics
                for k, v in test_metrics.items():
                    row[f"test_{k}"] = v
                for k, v in cv_metrics.items():
                    row[f"cv_{k}"] = v
                rows.append(row)
            res_df = pd.DataFrame(rows).fillna("")
            st.dataframe(res_df)

            # Choose best model by primary metric
            if is_classification:
                # use cv_Accuracy as ranking if present
                if "cv_Accuracy" in res_df.columns:
                    best_idx = res_df["cv_Accuracy"].astype(float).idxmax()
                else:
                    best_idx = res_df["test_Accuracy"].astype(float).idxmax()
            else:
                # for regression use cv_R2
                if "cv_R2" in res_df.columns:
                    best_idx = res_df["cv_R2"].astype(float).idxmax()
                else:
                    best_idx = res_df["test_R2"].astype(float).idxmax()
            best_model_name = res_df.loc[best_idx, "Model"]
            st.success(f" Best model (by CV metric): {best_model_name}")

            # Show detailed metrics and reports for best model
            bm = trained_models.get(best_model_name)
            if bm is not None:
                st.write(f"### Detailed evaluation for **{best_model_name}**")
                preds_test = bm.predict(X_test)

                if is_classification:
                    st.write("**Test set metrics**")
                    cls_m = evaluate_classification(y_test, preds_test)
                    st.json(cls_m)

                    st.write("**Classification Report (test set)**")
                    st.text(classification_report(y_test, preds_test))

                    st.write("**Confusion Matrix (test set)**")
                    labels = None
                    try:
                        labels = le.classes_ if 'le' in locals() and hasattr(le, "classes_") else None
                    except Exception:
                        labels = None
                    fig_cm = plot_confusion_matrix(y_test, preds_test, labels=None)
                    st.pyplot(fig_cm)

                    # Cross-validated whole-dataset report
                    st.write("**Cross-validated whole-dataset metrics (CV predictions)**")
                    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
                    y_cv_pred = cross_val_predict(bm, X_pre, y_used, cv=cv)
                    st.json(evaluate_classification(y_used, y_cv_pred))

                else:
                    st.write("**Test set metrics**")
                    reg_m = evaluate_regression(y_test, preds_test)
                    st.json(reg_m)

                    st.write("**Cross-validated whole-dataset metrics (CV predictions)**")
                    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
                    y_cv_pred = cross_val_predict(bm, X_pre, y_used, cv=cv)
                    st.json(evaluate_regression(y_used, y_cv_pred))

            st.success("All done ")

# ----------------------------
# DOWNLOAD
# ----------------------------
elif page == "Download":
    if "df" in st.session_state:
        csv = st.session_state["df"].to_csv(index=False).encode()
        st.download_button("Download CSV", csv, "cleaned_dataset.csv")
    else:
        st.error("No data to download. Upload first.")
