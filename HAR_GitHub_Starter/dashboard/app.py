
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path

st.set_page_config(
    page_title="Human Activity Intelligence",
    layout="wide"
)

BASE = Path(__file__).resolve().parent
RESULTS = BASE.parent / "results"

@st.cache_data
def load_data():

    df = pd.read_csv(BASE / "predictions.csv")

    signals = np.load(BASE / "signals.npz")

    return (
        df,
        signals["signals"],
        signals["class_names"].tolist()
    )

df, signals, class_names = load_data()

st.title("Human Activity Intelligence")

st.caption(
    "Cross-Subject Generalization, "
    "Calibration and Model Reliability"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Model Comparison",
        "Subject Explorer",
        "Activity Explorer",
        "Reliability Analysis",
        "Decision System"
    ]
)

models = df["Model"].unique().tolist()

model = st.sidebar.selectbox(
    "Select Model",
    models
)

model_df = df[df["Model"] == model]

if page == "Model Comparison":

    st.header("Model Performance")

    performance = df.groupby("Model").agg(
        Accuracy=("Correct", "mean"),
        Mean_Confidence=("Confidence", "mean")
    ).reset_index()

    performance["Accuracy"] *= 100
    performance["Mean_Confidence"] *= 100

    st.dataframe(
        performance.round(2),
        use_container_width=True
    )

    fig = px.bar(
        performance,
        x="Model",
        y="Accuracy",
        color="Model"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Cross-Subject Robustness")

    robustness = pd.read_csv(
        RESULTS / "robustness_results.csv"
    )

    st.dataframe(robustness.round(4))

elif page == "Subject Explorer":

    st.header("Cross-Subject Generalization")

    subject = st.selectbox(
        "Select Subject",
        sorted(model_df["Subject"].unique())
    )

    subject_df = model_df[
        model_df["Subject"] == subject
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Accuracy",
        f"{subject_df['Correct'].mean():.2%}"
    )

    c2.metric(
        "Samples",
        len(subject_df)
    )

    c3.metric(
        "Errors",
        int((~subject_df["Correct"]).sum())
    )

    subject_perf = df.groupby(
        ["Subject", "Model"]
    )["Correct"].mean().reset_index()

    fig = px.bar(
        subject_perf,
        x="Subject",
        y="Correct",
        color="Model",
        barmode="group",
        title="Performance Across Subjects"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    cm = pd.crosstab(
        subject_df["Actual"],
        subject_df["Predicted"]
    ).reindex(
        index=class_names,
        columns=class_names,
        fill_value=0
    )

    st.plotly_chart(
        px.imshow(
            cm,
            text_auto=True,
            title="Subject Confusion Matrix"
        ),
        use_container_width=True
    )

elif page == "Activity Explorer":

    st.header("Individual Prediction Explorer")

    subject = st.selectbox(
        "Subject",
        sorted(model_df["Subject"].unique())
    )

    subset = model_df[
        model_df["Subject"] == subject
    ]

    errors_only = st.checkbox(
        "Show incorrect predictions only"
    )

    if errors_only:
        subset = subset[~subset["Correct"]]

    if subset.empty:
        st.info("No matching samples.")
        st.stop()

    sample_id = st.selectbox(
        "Sample ID",
        subset["Sample_ID"].tolist()
    )

    row = subset[
        subset["Sample_ID"] == sample_id
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Actual", row["Actual"])
    c2.metric("Prediction", row["Predicted"])

    c3.metric(
        "Confidence",
        f"{row['Confidence']:.2%}"
    )

    if row["Correct"]:
        st.success("Correct prediction")
    else:
        st.error("Incorrect prediction")

    signal = signals[int(sample_id)]

    sensor_type = st.selectbox(
        "Sensor",
        [
            "Body Acceleration",
            "Gyroscope",
            "Total Acceleration"
        ]
    )

    offset = {
        "Body Acceleration": 0,
        "Gyroscope": 3,
        "Total Acceleration": 6
    }[sensor_type]

    signal_df = pd.DataFrame(
        signal[:, offset:offset+3],
        columns=["X", "Y", "Z"]
    )

    signal_df["Time"] = np.arange(
        len(signal)
    ) / 50

    fig = px.line(
        signal_df,
        x="Time",
        y=["X", "Y", "Z"],
        title=sensor_type
    )

    fig.update_yaxes(
        title="rad/s" if offset == 3 else "g"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    prob_df = pd.DataFrame({
        "Activity": class_names,
        "Probability": [
            row[f"Prob_{c}"] for c in class_names
        ]
    })

    st.plotly_chart(
        px.bar(
            prob_df,
            x="Probability",
            y="Activity",
            orientation="h"
        ),
        use_container_width=True
    )

elif page == "Reliability Analysis":

    st.header("Calibration and Confidence")

    calibration = pd.read_csv(
        RESULTS / "calibration_results.csv"
    )

    st.plotly_chart(
        px.bar(
            calibration,
            x="Model",
            y="ECE (%)",
            color="Model"
        ),
        use_container_width=True
    )

    st.plotly_chart(
        px.box(
            df,
            x="Model",
            y="Confidence",
            color="Correct"
        ),
        use_container_width=True
    )

    st.subheader("High Confidence Errors")

    high_errors = model_df[
        (~model_df["Correct"]) &
        (model_df["Confidence"] >= 0.90)
    ]

    st.metric(
        "High Confidence Errors",
        len(high_errors)
    )

    st.dataframe(
        high_errors,
        use_container_width=True
    )

elif page == "Decision System":

    st.header("Confidence-Based Decision System")

    thresholds = pd.read_csv(
        RESULTS / "selected_thresholds.csv"
    )

    default = thresholds.loc[
        thresholds["Model"] == model,
        "Threshold"
    ].iloc[0]

    if pd.isna(default):
        default = 0.90
        st.warning(
            "No threshold met the validation target. "
            "The displayed threshold is exploratory."
        )

    threshold = st.slider(
        "Confidence Threshold",
        0.0, 1.0,
        float(default),
        0.005
    )

    accepted = model_df[
        model_df["Confidence"] >= threshold
    ]

    rejected = model_df[
        model_df["Confidence"] < threshold
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Coverage",
        f"{len(accepted)/len(model_df):.2%}"
    )

    c2.metric(
        "Accepted Accuracy",
        f"{accepted['Correct'].mean():.2%}"
        if len(accepted) else "N/A"
    )

    c3.metric(
        "Needs Review",
        len(rejected)
    )

    curves = pd.read_csv(
        RESULTS / "accuracy_coverage.csv"
    ).sort_values("Coverage")

    st.plotly_chart(
        px.line(
            curves,
            x="Coverage",
            y="Accepted Accuracy",
            color="Model",
            markers=True
        ),
        use_container_width=True
    )

    st.subheader("Samples Requiring Review")

    st.dataframe(
        rejected,
        use_container_width=True
    )

    st.caption(
        "Threshold exploration on held-out data "
        "is descriptive, not model tuning."
    )

st.sidebar.divider()

st.sidebar.caption(
    "Dataset: UCI Human Activity Recognition"
)

st.sidebar.caption(
    "Research prototype — not a medical device."
)
