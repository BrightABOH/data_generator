import io
import numpy as np
import pandas as pd
import streamlit as st

seed = 42

def read_table(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file type. Upload a CSV or Excel file.")


def make_synthetic(
    df: pd.DataFrame,
    n_samples: int,
    nan_cols,
    nan_percent: float,        # 0..100
    numeric_method: str = "bootstrap",  # "bootstrap" or "normal"
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    # Convert percent to rate 0..1
    nan_rate = float(nan_percent) / 100.0

    synthetic_cols = []
    synthetic_data = []

    for col in df.columns:  # preserves column order
        s = df[col]

        # Numeric columns
        if pd.api.types.is_numeric_dtype(s):
            clean = s.dropna()
            if clean.empty:
                synth = np.full(n_samples, np.nan)
            else:
                if numeric_method == "bootstrap":
                    synth = rng.choice(clean.to_numpy(), size=n_samples, replace=True).astype(float)
                elif numeric_method == "normal":
                    mu = float(clean.mean())
                    sigma = float(clean.std(ddof=1)) if clean.size > 1 else 0.0
                    if sigma == 0.0 or np.isnan(sigma):
                        synth = np.full(n_samples, mu, dtype=float)
                    else:
                        synth = rng.normal(mu, sigma, size=n_samples).astype(float)
                else:
                    raise ValueError("numeric_method must be 'bootstrap' or 'normal'")

        # Non-numeric columns
        else:
            clean = s.dropna()
            if clean.empty:
                synth = np.full(n_samples, np.nan, dtype=object)
            else:
                synth = rng.choice(clean.to_numpy(), size=n_samples, replace=True)

        synthetic_cols.append(col)
        synthetic_data.append(synth)

    synth_df = pd.DataFrame(
        {col: synthetic_data[i] for i, col in enumerate(synthetic_cols)},
        columns=synthetic_cols,  # enforce order
    )

    # Inject NaNs only in chosen columns
    if nan_rate > 0 and nan_cols:
        for col in nan_cols:
            if col in synth_df.columns:
                mask = rng.random(n_samples) < nan_rate
                synth_df.loc[mask, col] = np.nan

    return synth_df


def main():
    st.set_page_config(page_title="Data Generator", layout="wide")
    st.title("Data Generator (CSV / Excel → Generated Data )")

    uploaded = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])

    if uploaded is None:
        st.info("Upload a file to begin.")
        return

    try:
        df = read_table(uploaded)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        return

    if df.shape[1] == 0:
        st.error("Your file has no columns.")
        return

    st.subheader("Input preview")
    st.dataframe(df.head(30), use_container_width=True)
    st.caption(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")

    st.sidebar.header("Settings")

    n_samples = st.sidebar.number_input(
        "Sample size (number of rows)",
        min_value=1,
        value=500,
        step=50
    )

    nan_percent = st.sidebar.slider(
        "Percentage of NaNs (per selected column)",
        min_value=0.0,
        max_value=80.0,
        value=10.0,
        step=1.0
    )

    numeric_method = st.sidebar.selectbox(
        "Numeric generation method",
        options=["bootstrap", "normal"],
        index=0
    )

    # Default NaN columns: numeric columns (common)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    default_nan_cols = numeric_cols[:]
    nan_cols = st.sidebar.multiselect(
        "Columns that should contain NaNs",
        options=list(df.columns),
        default=default_nan_cols
    )
    

    #seed = st.sidebar.number_input("Random seed", min_value=0, value=42, step=1)

    if st.button("Generate  data", type="primary"):
        with st.spinner("Generating dataset from uploaded_file..."):
            synth = make_synthetic(
                df=df,
                n_samples=int(n_samples),
                nan_cols=nan_cols,
                nan_percent=float(nan_percent),
                numeric_method=numeric_method,
                random_state=int(seed),
            )

        st.success("data generation complete!")

        st.subheader("Data preview")
        st.dataframe(synth.head(50), use_container_width=True)

        st.subheader("Missingness check")
        miss = synth.isna().mean().to_frame("missing_rate")
        st.dataframe(miss, use_container_width=True)

        # Download as CSV
        csv_bytes = synth.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download  data",
            data=csv_bytes,
            file_name="generated_data.csv",
            mime="text/csv",
        )

        # Optional: show column-order check
        
        with st.expander("Data info"):
            st.write("Column order preserved:", list(df.columns) == list(synth.columns))
            st.write("Input dtypes:")
            st.write(df.dtypes.astype(str))
            st.write("Generated dtypes:")
            st.write(synth.dtypes.astype(str))
        

if __name__ == "__main__":
    main()
