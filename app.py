"""Streamlit dashboard for the CAYFFEIN capstone."""

import json
from html import escape
from textwrap import wrap

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from inference import ROOT, load_bundle, predict

ARTIFACTS = ROOT / "artifacts"
TARGET = "crash_risk_level"
SOURCE = "primary_caffeine_source"
CLASSES = {
    "Sustained / Negligible Crash": ("Sustained / negligible", "#42735A"),
    "Mild Afternoon Fatigue": ("Mild fatigue", "#786019"),
    "Moderate Crash & Lethargy": ("Moderate crash", "#A34F26"),
    "Severe Crash & Tachycardia": ("Severe crash", "#97394A"),
}
SHORT_CLASS = {name: short for name, (short, _) in CLASSES.items()}
CLASS_COLOR = {name: color for name, (_, color) in CLASSES.items()}
COFFEE = "#946443"
SAGE = "#719D85"
PAGES = (
    "Overview", "Data Explorer", "Model Evaluation Lab", "Autoencoder Research",
    "Live Prediction", "About & Methodology",
)
MANUAL = "Manual entry"
INPUT_GROUPS = {
    "Personal Profile": {
        "age": ("Age (years)", 1, "Age in completed years."),
        "gender": ("Gender category", None, "Category as recorded in the simulated dataset."),
        "cyp1a2_metabolizer_type": (
            "CYP1A2 metabolizer type", None, "Metabolizer category supplied by the simulated record."
        ),
    },
    "Baseline Lifestyle": {
        "caffeine_tolerance": ("Caffeine tolerance", None, "Recorded baseline tolerance category."),
        "baseline_anxiety_score": ("Baseline anxiety score", 0.1, "Baseline rating before consumption on a 0–10 scale."),
        "prior_sleep_hours": ("Prior sleep (hours)", 0.1, "Sleep duration before the caffeine event."),
        "daily_hydration_liters": ("Daily hydration (L)", 0.01, "Recorded daily water intake in liters."),
    },
    "Caffeine Consumption": {
        SOURCE: ("Primary caffeine source", None, "Primary drink or supplement category."),
        "caffeine_mg": ("Caffeine dose (mg)", 1, "Total caffeine consumed during the event."),
        "sugar_grams": ("Sugar (g)", 0.1, "Sugar consumed during the event."),
        "consumption_duration_min": ("Consumption duration (min)", 1, "Time spent consuming the source."),
    },
    "Post-Consumption Response": {
        "heart_rate_spike_bpm": (
            "Heart-rate increase (bpm)", 0.1, "Recorded increase relative to baseline after consumption."
        ),
        "jitters_intensity_score": (
            "Jitters intensity score", 0.1, "Recorded intensity of jitters after consumption on a 0–10 scale."
        ),
        "acute_anxiety_score": ("Acute anxiety score", 0.1, "Recorded anxiety rating after consumption on a 0–10 scale."),
    },
}
FIELD_LABELS = {key: item[0] for group in INPUT_GROUPS.values() for key, item in group.items()}
VALIDATION_VIEW = "Validation comparisons"
TEST_VIEW = "Reproduced held-out test"
VALIDATION_SORTS = {
    "Macro F1": "F1_macro",
    "Accuracy": "Accuracy",
    "Macro precision": "Precision_macro",
    "Macro recall": "Recall_macro",
    "Macro OvR AUC": "ROC_AUC_OVR",
}
CORRELATION_LABELS = {
    "age": "Age", "baseline_anxiety_score": "Base anxiety", "prior_sleep_hours": "Sleep",
    "daily_hydration_liters": "Hydration", "caffeine_mg": "Dose", "sugar_grams": "Sugar",
    "consumption_duration_min": "Duration", "heart_rate_spike_bpm": "HR increase",
    "jitters_intensity_score": "Jitters", "acute_anxiety_score": "Acute anxiety",
}
SHORT_CLASS_TICKS = ["<br>".join(wrap(name, 14)) for name in SHORT_CLASS.values()]


@st.cache_data(show_spinner=False)
def data():
    return pd.read_csv(ROOT / "data.csv")


@st.cache_resource
def bundle():
    return load_bundle()


@st.cache_data(show_spinner=False)
def table(name, index_col=None):
    return pd.read_csv(ARTIFACTS / name, index_col=index_col)


@st.cache_data(show_spinner=False)
def test_metrics():
    return json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))


def chart(fig, height=355, key=None):
    fig.update_layout(
        template="none",
        height=height,
        paper_bgcolor="#F7F3ED",
        plot_bgcolor="#FFFAF4",
        font={"family": "Arial, sans-serif", "size": 13, "color": "#201B18"},
        margin={"l": 12, "r": 20, "t": 20, "b": 12},
        legend={"orientation": "h", "y": 1.03, "yanchor": "bottom", "title_text": ""},
        hoverlabel={"bgcolor": "#FFFAF4"},
    )
    fig.update_xaxes(gridcolor="#E9DED3", automargin=True)
    fig.update_yaxes(gridcolor="#E9DED3", automargin=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=key)


def class_bars(frame, value, axis_label, *, probability=False):
    frame = frame.assign(Label=frame["Class"].map(SHORT_CLASS))
    fig = px.bar(
        frame, x=value, y="Label", orientation="h", color="Class", color_discrete_map=CLASS_COLOR,
        custom_data=["Class"], labels={"Label": "", value: axis_label},
        category_orders={"Label": list(SHORT_CLASS.values()), "Class": list(CLASSES)},
    )
    value_format = ".2%" if probability else ",d"
    fig.update_traces(hovertemplate=f"%{{customdata[0]}}<br>%{{x:{value_format}}}<extra></extra>")
    fig.update_layout(showlegend=False, bargap=0.35)
    fig.update_yaxes(
        categoryorder="array", categoryarray=list(reversed(SHORT_CLASS.values())),
        tickvals=list(SHORT_CLASS.values()), ticktext=SHORT_CLASS_TICKS,
    )
    if probability:
        fig.update_xaxes(range=[0, 1], tickformat=".0%", dtick=0.25)
    return fig


def scientific_table(frame, label, formats, *, stacked=True):
    """Render a read-only table with real headers and a narrow-screen row layout."""
    headings = [escape(str(column)) for column in frame.columns]
    formatters = [formats.get(column, str) for column in frame.columns]
    numeric_classes = [' class="cayffein-number"' if formatter is not str else "" for formatter in formatters]
    header = "".join(
        f'<th scope="col" role="columnheader"{kind}>{name}</th>'
        for name, kind in zip(headings, numeric_classes, strict=True)
    )
    rows = []
    for row in frame.itertuples(index=False, name=None):
        cells = [f'<th scope="row" role="rowheader">{escape(str(row[0]))}</th>']
        for heading, value, formatter, number in zip(
            headings[1:], row[1:], formatters[1:], numeric_classes[1:], strict=True
        ):
            cells.append(
                f'<td role="cell"{number}><span class="cayffein-cell-label" aria-hidden="true">{heading}</span>'
                f'{escape(formatter(value))}</td>'
            )
        rows.append('<tr role="row">' + "".join(cells) + "</tr>")
    layout = " cayffein-table--stacked" if stacked else ""
    st.html(
        f'<div class="cayffein-table-frame"><table class="cayffein-table{layout}" '
        f'role="table" aria-label="{escape(label)}"><thead role="rowgroup"><tr role="row">{header}</tr></thead>'
        f'<tbody role="rowgroup">{"".join(rows)}</tbody></table></div>'
    )


@st.cache_data(show_spinner=False)
def dataset_profile():
    df = data()
    numeric = [col for col in FIELD_LABELS if pd.api.types.is_numeric_dtype(df[col])]
    categories = [col for col in FIELD_LABELS if col not in numeric]
    return {
        "counts": df[TARGET].value_counts().rename_axis("Class").reset_index(name="Records"),
        "records": len(df), "missing": df.isna().sum().sum(), "duplicates": df.duplicated().sum(),
        "sources": sorted(df[SOURCE].unique()), "numeric": numeric, "categories": categories,
    }


def steps(items, emphasis=None):
    nodes = "".join(
        f'<li class="{"is-emphasized" if title == emphasis else ""}">'
        f"<strong>{escape(title)}</strong><small>{escape(detail)}</small></li>"
        for title, detail in items
    )
    st.html(f'<ol class="cayffein-steps">{nodes}</ol>')


def heading(title, description):
    st.title(title)
    st.write(description)


def metric_cards(metrics):
    a, b, c = st.columns(3)
    a.metric("Test accuracy", f"{metrics['accuracy']:.2%}", border=True)
    b.metric("Test macro F1", f"{metrics['macro_f1']:.4f}", border=True)
    c.metric("Test macro ROC-AUC", f"{metrics['auc']:.4f}", border=True, help="One-vs-rest macro average.")


def overview():
    profile = dataset_profile()
    st.html('''
        <section class="cayffein-hero">
          <p class="cayffein-kicker">Caffeine crash risk prediction</p>
          <h1>CAYFFEIN</h1>
          <p>How well can intake, baseline lifestyle, and post-consumption signals
          distinguish four caffeine crash outcomes in simulated records?</p>
        </section>
    ''')
    st.button("Open Live Prediction", type="primary", on_click=open_prediction)
    st.caption("Educational research with simulated data. Outputs describe post-consumption scenarios and have no clinical validation.")
    st.subheader("Held-out test performance")
    metric_cards(test_metrics())
    st.caption("Frozen Histogram Gradient Boosting classifier · 1,600 simulated test records.")

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.subheader("Class distribution")
        chart(class_bars(profile["counts"], "Records", "Simulated records"), height=275)
        st.caption(f"{profile['records']:,} records across four observed dataset classes.")
    with right:
        st.subheader("Research pipeline")
        steps([
            ("Split", "64% train · 16% validation · 20% test"),
            ("Preprocess", "14 raw inputs → 25 processed features"),
            ("Compare", "Rank original and latent features by macro F1"),
            ("Evaluate", "Refit the classifier and score the held-out test set"),
        ], emphasis="Evaluate")


def box_statistics(values):
    # Plotly's default linear quartiles interpolate at n*p - 0.5.
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="hazen")
    spread = 1.5 * (q3 - q1)
    inliers = values[(values >= q1 - spread) & (values <= q3 + spread)]
    return q1, median, q3, inliers.min(), inliers.max()


def compact_distributions(filtered, predictor):
    hist = go.Figure()
    box = go.Figure()
    edges = np.histogram_bin_edges(filtered[predictor], bins=28)
    intervals = np.column_stack((edges[:-1], edges[1:]))
    medians = {}
    for name in CLASSES:
        values = filtered.loc[filtered[TARGET] == name, predictor].to_numpy()
        if not values.size:
            continue
        counts, _ = np.histogram(values, bins=edges)
        hist.add_bar(
            name=name, x=intervals.mean(axis=1), y=counts, width=np.diff(edges),
            customdata=intervals, marker_color=CLASS_COLOR[name], opacity=0.65,
            hovertemplate="%{customdata[0]:.4g}–%{customdata[1]:.4g}<br>Records: %{y}",
        )
        q1, median, q3, low, high = box_statistics(values)
        medians[name] = median
        box.add_box(
            name=name, y=[SHORT_CLASS[name]], orientation="h", marker_color=CLASS_COLOR[name],
            q1=[q1], median=[median], q3=[q3], lowerfence=[low], upperfence=[high], boxpoints=False,
        )
    hist.update_layout(barmode="overlay", xaxis_title=FIELD_LABELS[predictor], yaxis_title="Records per bin")
    box.update_layout(showlegend=False, xaxis_title=FIELD_LABELS[predictor])
    box.update_yaxes(
        categoryorder="array", categoryarray=list(SHORT_CLASS.values()),
        tickvals=list(SHORT_CLASS.values()), ticktext=SHORT_CLASS_TICKS,
    )
    return hist, box, medians


@st.cache_data(max_entries=32, show_spinner=False)
def explorer_figures(classes, sources, predictor, category):
    df = data()
    profile = dataset_profile()
    filtered = df.loc[df[TARGET].isin(classes) & df[SOURCE].isin(sources or profile["sources"])]
    if filtered.empty:
        return None

    hist, box, medians = compact_distributions(filtered, predictor)
    grouped = filtered.groupby([category, TARGET]).size().reset_index(name="Records")
    categories = grouped[category].unique().tolist()
    categories_chart = px.bar(
        grouped, x="Records", y=category, color=TARGET, color_discrete_map=CLASS_COLOR,
        category_orders={TARGET: list(CLASSES)}, orientation="h", barmode="stack", labels={category: ""},
    )
    categories_chart.update_yaxes(
        tickvals=categories, ticktext=["<br>".join(wrap(item, 16)) for item in categories], tickfont_size=11,
    )
    corr = filtered[profile["numeric"]].rename(columns=FIELD_LABELS).corr()
    heatmap = px.imshow(
        corr, zmin=-1, zmax=1, aspect="auto", text_auto=".2f",
        color_continuous_scale=["#8D4C38", "#FFFAF4", "#4E8069"], labels={"color": "Pearson r"},
    )
    labels = [CORRELATION_LABELS[name] for name in profile["numeric"]]
    heatmap.update_traces(textfont_size=8)
    heatmap.update_xaxes(tickvals=list(corr.columns), ticktext=labels, tickangle=-55, tickfont_size=10)
    heatmap.update_yaxes(tickvals=list(corr.index), ticktext=labels, tickfont_size=10)
    heatmap.update_coloraxes(
        colorbar={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.26,
                  "yanchor": "top", "thickness": 10, "len": 0.78,
                  "tickvals": [-1, 0, 1], "tickangle": 0},
    )
    winner = max(medians, key=medians.get)
    return len(filtered), hist, categories_chart, box, heatmap, (winner, medians[winner])


def data_explorer():
    profile = dataset_profile()
    heading("Data Explorer", "Explore distributions and relationships in the simulated dataset.")
    left, right = st.columns(2)
    selected = left.multiselect("Observed crash classes", list(CLASSES), default=list(CLASSES))
    sources = right.multiselect("Caffeine sources", profile["sources"], placeholder="All caffeine sources")
    metrics = st.container()
    st.subheader("Feature distributions")
    left, right = st.columns(2, gap="large")
    numeric = profile["numeric"]
    categories = profile["categories"]
    predictor = left.selectbox(
        "Numerical predictor", numeric, index=numeric.index("caffeine_mg"), format_func=FIELD_LABELS.get,
    )
    category = right.selectbox(
        "Categorical predictor", categories, index=categories.index(SOURCE), format_func=FIELD_LABELS.get,
    )
    figures = explorer_figures(tuple(selected), tuple(sources), predictor, category)
    matching = figures[0] if figures else 0
    with metrics:
        a, b, c = st.columns(3)
        a.metric("Matching records", f"{matching:,} / {profile['records']:,}", border=True)
        b.metric("Missing cells", f"{profile['missing']:,}", border=True, help="Full dataset.")
        c.metric("Duplicate rows", f"{profile['duplicates']:,}", border=True, help="Full dataset.")
    if figures is None:
        st.info("Adjust the filters to view matching records.")
        return

    _, hist, categories_chart, box, heatmap, (winner, median) = figures
    with left:
        chart(hist)
    with right:
        chart(categories_chart)
    st.subheader("Numerical relationships")
    chart(box, height=305)
    st.caption(f"In this selection, {winner} has the highest median for {FIELD_LABELS[predictor].lower()} ({median:g}). These are descriptive associations in simulated records.")
    st.subheader("Predictor correlation")
    chart(heatmap, height=485)
    st.caption("Pearson correlation describes linear association in the filtered records. Constant or insufficient observations leave cells blank.")


def validation_table():
    return table("notebook_validation.csv", index_col=0)


@st.cache_data(show_spinner=False)
def validation_chart():
    results = validation_table().replace({"Features": {"Original": "Original Features"}})
    models = results.Model.unique().tolist()
    return px.bar(
        results, y="Model", x="F1_macro", color="Features", barmode="group", orientation="h",
        labels={"F1_macro": "Validation macro F1", "Model": ""},
        category_orders={"Model": models},
        color_discrete_map={"Original Features": COFFEE, "Autoencoder": SAGE},
    ).update_xaxes(range=[0, 1]).update_yaxes(
        autorange="reversed", tickvals=models, ticktext=["<br>".join(wrap(name, 16)) for name in models],
    )


@st.fragment
def validation_leaderboard():
    order = st.selectbox("Sort validation by", list(VALIDATION_SORTS), key="validation_order")
    results = validation_table().sort_values(VALIDATION_SORTS[order], ascending=False, kind="stable")
    results = results.replace({"Features": {"Original": "Original Features"}}).rename(columns={
        "Features": "Representation",
        **{key: heading for heading, key in VALIDATION_SORTS.items()},
    })
    scientific_table(
        results, "Archived validation leaderboard",
        {heading: lambda value: f"{value:.4f}" for heading in VALIDATION_SORTS},
    )


def validation_comparisons():
    st.subheader("Archived Original Features vs. Autoencoder")
    st.caption("Original team notebook · 1,280 validation records · ranked by macro F1, with macro OvR AUC as tie-breaker.")
    chart(validation_chart(), height=330)
    validation_leaderboard()
    results = validation_table()
    winner = results.iloc[0]
    runner = results.iloc[1]
    st.write(f"Histogram Gradient Boosting on original features led by validation macro F1 "
             f"({winner.F1_macro:.4f} versus {runner.F1_macro:.4f} for the runner-up). "
             "The selected classifier was then refit on the transformed training and validation rows.")
    st.subheader("Eight-component PCA baseline")
    st.caption("Separate experiment · same 1,280 validation records · macro F1 for both representations.")
    if (ARTIFACTS / "pca_validation.csv").is_file():
        scientific_table(
            table("pca_validation.csv"), "PCA validation comparison",
            {name: lambda value: f"{value:.8f}" for name in ("Original Features", "PCA (8 components)")},
        )
        st.write("The preprocessing and PCA fits used the 5,120 training records. "
                 "Only Histogram Gradient Boosting and Logistic Regression were compared in this experiment. "
                 "The PCA experiment left the held-out test set untouched.")
    else:
        st.info("The saved PCA comparison is unavailable.")


@st.cache_data(show_spinner=False)
def held_out_charts():
    confusion = table("confusion.csv", index_col=0).loc[list(CLASSES), list(CLASSES)]
    confusion = confusion.rename(index=SHORT_CLASS, columns=SHORT_CLASS)
    matrix = px.imshow(
        confusion, text_auto=True, aspect="auto", labels={"x": "Predicted", "y": "Observed", "color": "Count"},
        color_continuous_scale=["#FFFAF4", "#D9AE82", "#805035"],
    )
    labels = list(SHORT_CLASS.values())
    ticks = ["<br>".join(wrap(name, 10)) for name in labels]
    matrix.update_xaxes(tickvals=labels, ticktext=ticks, tickangle=0, tickfont_size=10)
    matrix.update_yaxes(tickvals=labels, ticktext=SHORT_CLASS_TICKS, tickfont_size=10)
    matrix.update_coloraxes(
        colorbar={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.24,
                  "yanchor": "top", "thickness": 10, "len": 0.75,
                  "tickvals": [0, 150, 300], "tickangle": 0},
    )
    roc = table("roc.csv").assign(Outcome=lambda df: df["Class"].map(SHORT_CLASS))
    curves = px.line(
        roc, x="FPR", y="TPR", color="Outcome", labels={"FPR": "False positive rate", "TPR": "True positive rate"},
        color_discrete_map={SHORT_CLASS[name]: color for name, color in CLASS_COLOR.items()},
    )
    curves.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line={"dash": "dash", "color": "#8B7770"})
    importance = table("importance.csv").head(10).sort_values("importance")
    bars = px.bar(
        importance, y="feature", x="importance", orientation="h", color_discrete_sequence=[COFFEE],
        labels={"feature": "", "importance": "Mean test<br>macro F1 drop"},
    ).update_yaxes(
        tickvals=importance.feature.tolist(),
        ticktext=["<br>".join(wrap(name.replace("_", " "), 20)) for name in importance.feature],
        tickfont_size=11,
    )
    return matrix, curves, bars


def held_out_test():
    matrix, curves, bars = held_out_charts()
    st.subheader("Held-out test performance")
    metric_cards(test_metrics())
    st.caption("Reproduced with the original-feature classifier · 1,600 held-out records.")
    st.subheader("Confusion matrix")
    chart(matrix, height=390)
    st.subheader("Per-class metrics")
    report = table("report.csv", index_col=0).loc[list(CLASSES)].reset_index(names="Class")
    report = report.rename(columns={"precision": "Precision", "recall": "Recall", "f1-score": "F1",
                                    "support": "Test records"})
    scientific_table(report, "Held-out per-class metrics", {
        "Precision": lambda value: f"{value:.3f}", "Recall": lambda value: f"{value:.3f}",
        "F1": lambda value: f"{value:.3f}", "Test records": lambda value: f"{value:,.0f}",
    })
    st.subheader("One-vs-rest ROC curves")
    chart(curves, height=380)
    st.subheader("Permutation importance")
    chart(bars, height=365)
    st.caption("Top 10 processed features · eight shuffles per feature · seed 42. This measures model reliance under shuffling. It does not establish causal effects or explain a single prediction.")


def model_evaluation():
    heading("Model Evaluation Lab", "Compare the selection evidence with diagnostics from the frozen classifier.")
    view = st.radio("Evaluation view", [VALIDATION_VIEW, TEST_VIEW], horizontal=True,
                    label_visibility="collapsed", key="evaluation_view")
    if view == VALIDATION_VIEW:
        validation_comparisons()
    else:
        held_out_test()


def autoencoder_research():
    heading("Autoencoder Research", "A reconstruction experiment compressed 25 processed features into an eight-dimensional representation.")
    st.subheader("Encoder and decoder")
    steps([
        ("25 inputs", "Processed features"), ("64 units", "ReLU · batch norm · 10% dropout"),
        ("32 units", "ReLU"), ("8 latent units", "Linear bottleneck"),
        ("32 decoder units", "ReLU"), ("64 decoder units", "ReLU"),
        ("25 outputs", "Linear reconstruction"),
    ], emphasis="8 latent units")
    st.caption("Adam optimizer · mean squared error (MSE) · early stopping monitored validation loss.")
    st.subheader("Archived learning curves")
    if (ARTIFACTS / "notebook_loss.csv").is_file():
        loss = table("notebook_loss.csv").rename(columns={"loss": "Training", "val_loss": "Validation"})
        chart(px.line(loss, x="epoch", y=["Training", "Validation"], log_y=True,
                      labels={"epoch": "Epoch", "value": "Reconstruction MSE"},
                      color_discrete_sequence=[COFFEE, SAGE]))
        st.caption("Saved epoch values from the original notebook. The MSE axis uses a log scale.")
    else:
        st.info("The archived training log is unavailable.")
    results = validation_table()
    scores = results[results.Model == "Hist Gradient Boosting"].set_index("Features").F1_macro
    st.subheader("Classification trade-off")
    st.write(f"Histogram Gradient Boosting scored **{scores['Original']:.4f}** on original features and "
             f"**{scores['Autoencoder']:.4f}** on latent features in archived validation. "
             "The autoencoder minimized reconstruction error. Its loss did not use class labels, so "
             "accurate reconstruction could still discard information relevant to class separation.")


def open_prediction():
    st.session_state["page"] = "Live Prediction"


def clear_prediction():
    for key in FIELD_LABELS:
        st.session_state.pop(f"input_{key}", None)
    st.session_state.pop("prediction_result", None)


def reset_prediction():
    st.session_state["scenario"] = MANUAL
    clear_prediction()


def clear_departed_prediction():
    if st.session_state["page"] != "Live Prediction":
        st.session_state.pop("prediction_result", None)


@st.cache_data(max_entries=4, show_spinner=False)
def scenario_inputs(scenario, columns):
    df = data()
    return df.loc[df[TARGET] == scenario, list(columns)].iloc[0].to_dict()


def prediction_field(key, label, step, description, rules, default):
    widget_key = f"input_{key}"
    if "choices" in rules:
        options = rules["choices"]
        return st.selectbox(label, options, index=None if default is None else options.index(default),
                            key=widget_key, help=description)
    convert = int if step == 1 else float
    lo, hi = rules["min"], rules["max"]
    return st.number_input(label, min_value=convert(lo), max_value=convert(hi),
                           value=None if default is None else convert(default), step=step,
                           key=widget_key, help=f"{description} Observed dataset range: {lo:g}–{hi:g}.")


def show_prediction(result, probabilities, observed):
    top = probabilities.loc[probabilities["Class"] == result, "Probability"].iloc[0]
    st.html(f'''
        <section class="cayffein-result" style="--class-color:{CLASS_COLOR[result]}" aria-label="Model result">
          <div class="cayffein-kicker">Latest submitted prediction</div>
          <h3>{escape(result)}</h3>
          <p><strong>{top:.2%}</strong> model probability for the predicted class</p>
        </section>
    ''')
    if observed:
        st.caption(f"Observed label of the selected simulated record: {observed}. The prediction uses the submitted inputs, which may have been edited.")
    chart(class_bars(probabilities, "Probability", "Model probability", probability=True), height=270)
    with st.expander("All four model probabilities"):
        scores = probabilities.rename(columns={"Probability": "Model probability"})
        scientific_table(
            scores, "Model probabilities",
            {"Model probability": lambda value: f"{value:.6%}" if value == 0 or value >= 1e-8 else f"{100 * value:.3e}%"},
            stacked=False,
        )
    st.caption("The classifier selects the class with the highest output probability. These outputs are conditional on post-consumption measurements and lack clinical calibration.")


def live_prediction():
    heading("Live Prediction", "Run the trained classifier with a simulated case or enter all 14 inputs.")
    st.info("This educational demo uses post-consumption heart-rate increase, jitters, and acute anxiety. Use a simulated case to see the full workflow.")
    model_bundle = bundle()
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    scenario = left.selectbox("Scenario", [MANUAL, *CLASSES], key="scenario", on_change=clear_prediction,
                              format_func=lambda value: value if value == MANUAL else f"Simulated case · {value}")
    right.button("Reset inputs", on_click=reset_prediction)
    sample = {} if scenario == MANUAL else scenario_inputs(scenario, tuple(model_bundle["columns"]))

    with st.form("prediction"):
        values = {}
        for group, fields in INPUT_GROUPS.items():
            st.subheader(group)
            items = list(fields.items())
            for start in range(0, len(items), 2):
                for column, (key, (label, step, description)) in zip(st.columns(2), items[start:start + 2]):
                    with column:
                        values[key] = prediction_field(
                            key, label, step, description, model_bundle["schema"][key], sample.get(key)
                        )
        submitted = st.form_submit_button("Predict crash class", type="primary")

    if submitted:
        st.session_state.pop("prediction_result", None)
        missing = [FIELD_LABELS[key] for key, value in values.items() if value is None]
        if missing:
            st.error(f"Complete all 14 inputs. Missing: {', '.join(missing)}.")
            return
        try:
            result, probabilities = predict(model_bundle, values)
        except ValueError as error:
            st.error(str(error))
            return
        st.session_state["prediction_result"] = (result, probabilities, scenario if sample else None)

    if "prediction_result" in st.session_state:
        show_prediction(*st.session_state["prediction_result"])
    st.caption("The sample ranges describe simulated records. This dashboard is for education and has no clinical validation.")


def methodology():
    heading("About & Methodology", "Samsung Innovation Campus AI 2026 · Group 26")
    st.subheader("Dataset and leakage prevention")
    st.write("The study uses 8,000 simulated records from the team’s local copy of the Caffeine Crash & Jitters Kaggle dataset. "
             "The target is the observed crash class. The model excludes user ID, crash severity score, crash onset hours, "
             "and the target itself. Severity defines the label, and onset records outcome timing.")
    st.caption("[Original Kaggle listing](https://www.kaggle.com/datasets/samartalwar/caffeine-crash-and-jitters-energy-drinks-and-anxiety)")
    st.subheader("Model selection and evaluation")
    st.write("The team used a stratified 64% training, 16% validation, and 20% test split with seed 42. "
             "Training-only preprocessing used median imputation and standard scaling for numbers, plus most-frequent "
             "imputation and one-hot encoding for categories. It transformed 14 inputs into 25 processed features. "
             "Validation macro F1 selected Histogram Gradient Boosting on original features. The classifier was refit on "
             "transformed training and validation rows and evaluated on the held-out test set.")
    st.subheader("Limitations and future work")
    st.write("The synthetic dataset supports model comparison within the simulation. The classifier depends on three "
             "post-consumption inputs and lacks real-world validation and clinical calibration. Future work could test external "
             "validity, assess calibration and subgroup performance, and evaluate a separate pre-consumption model.")
    st.subheader("Contributions")
    st.write("Group 26 produced the original research notebooks, model comparison, and presentation. "
             "Ibrahem Alhuossien's assigned scope covered evaluation, comparison, visualization, "
             "interpretation, and the interactive demo. The Streamlit application development and "
             "the additional PCA evaluation were AI-assisted. The PCA experiment is reported separately "
             "from the original team research.")


def main():
    st.set_page_config(page_title="CAYFFEIN", page_icon="☕", layout="wide")
    st.html(ROOT / "dashboard.css")
    st.sidebar.html('<div class="cayffein-brand"><strong>CAYFFEIN</strong><small>Group 26 · Samsung Innovation Campus AI 2026</small></div>')
    page = st.sidebar.radio("Research workspace", PAGES, key="page", on_change=clear_departed_prediction)
    views = dict(zip(PAGES, (overview, data_explorer, model_evaluation, autoencoder_research, live_prediction, methodology)))
    try:
        views[page]()
    except (OSError, ValueError, ImportError):
        st.error("This page could not load its local project assets. Check the setup and artifact instructions in the README.")


if __name__ == "__main__":
    main()
