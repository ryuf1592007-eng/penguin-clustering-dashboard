import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from dash import Dash, html, dcc, Input, Output

# Prepare data for Dash app
dash_df = pd.read_csv("penguins_cleaned.csv")
dash_encoded = pd.get_dummies(dash_df, columns=["sex"], drop_first=True)
dash_scaler = StandardScaler()
X_dash_scaled = dash_scaler.fit_transform(dash_encoded)

FEATURE_LABELS = {
    "body_mass_g": "Body Mass (g)",
    "flipper_length_mm": "Flipper Length (mm)",
    "culmen_length_mm": "Culmen Length (mm)",
    "culmen_depth_mm": "Culmen Depth (mm)"
}

feature_options = [
    {"label": label, "value": col}
    for col, label in FEATURE_LABELS.items()
]

app = Dash(__name__)
server = app.server

card_style = {
    "backgroundColor": "#ffffff",
    "padding": "16px 20px",
    "borderRadius": "10px",
    "textAlign": "center",
    "boxShadow": "0 2px 6px rgba(0,0,0,0.08)",
    "border": "1px solid #e6ecf2"
}

panel_style = {
    "backgroundColor": "#ffffff",
    "padding": "20px",
    "borderRadius": "10px",
    "boxShadow": "0 2px 6px rgba(0,0,0,0.08)",
    "border": "1px solid #e6ecf2"
}

app.layout = html.Div([
    html.H1("Antarctic Penguin Clustering Dashboard", style={"textAlign": "center", "color": "#17324D"}),
    html.P("Interactive K-Means Clustering & Feature Exploration (Track B)", style={"textAlign": "center"}),

    # Top Section: Controls on Left + Metrics Cards on Right
    html.Div([
        # Left Controls
        html.Div([
            html.H3("Dashboard Controls", style={"marginTop": "0", "color": "#17324D"}),

            # Control 1: Sex Dropdown
            html.Label("Select Sex", style={"fontWeight": "bold"}),
            dcc.Dropdown(
                id="sex-filter",
                options=[{"label": "All Sexes", "value": "All"}] + [{"label": s.title(), "value": s} for s in sorted(dash_df["sex"].unique())],
                value="All",
                clearable=False
            ),

            # Control 2: Number of Clusters (K) Slider
            html.Label("Select Number of Clusters (K)", style={"marginTop": "20px", "display": "block", "fontWeight": "bold"}),
            dcc.Slider(id="k-filter", min=2, max=6, step=1, value=3, marks={i: f"K={i}" for i in range(2, 7)}),

            # Control 3: Feature Dropdown
            html.Label("Select Primary Feature", style={"marginTop": "20px", "display": "block", "fontWeight": "bold"}),
            dcc.Dropdown(id="feature-filter", options=feature_options, value="body_mass_g", clearable=False)
        ], style={**panel_style, "flex": "2"}),

        # Right: Metrics Title & Side Cards
        html.Div([
            html.H3("Clustering Metrics", style={"marginTop": "0", "color": "#17324D", "textAlign": "center"}),
            html.Div(id="metrics-cards", style={"display": "flex", "flexDirection": "column", "gap": "14px"})
        ], style={**panel_style, "flex": "1", "backgroundColor": "#eef3f8"})
    ], style={"display": "flex", "gap": "20px", "alignItems": "stretch", "marginBottom": "25px"}),

    # Cluster Summary Cards (Moved Up Right After Top Cards)
    html.H2("Cluster Interpretation", style={"color": "#17324D", "marginTop": "0"}),
    html.Div(id="analytics-results", style={"marginBottom": "25px"}),

    # Interactive Charts 1 & 2
    html.Div([
        dcc.Graph(id="bar-chart", style={"flex": "1", "minWidth": "0", **panel_style}),
        dcc.Graph(id="box-chart", style={"flex": "1", "minWidth": "0", **panel_style})
    ], style={"display": "flex", "gap": "15px", "marginTop": "25px"}),

    # Interactive Chart 3
    html.Div([
        dcc.Graph(id="scatter-chart")
    ], style={**panel_style, "marginTop": "20px"}),

    html.Hr(),
    html.P("Advanced Web Analytics - Final Project", style={"textAlign": "center", "color": "gray"})
], style={"backgroundColor": "#f4f6f9", "padding": "25px", "fontFamily": "Arial"})


def get_clustered_data(k_value, sex_value):
    kmeans = KMeans(n_clusters=k_value, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_dash_scaled)
    sil_score = silhouette_score(X_dash_scaled, labels)
    inertia_val = kmeans.inertia_

    temp_df = dash_df.copy()
    temp_df["Cluster"] = labels.astype(str)
    filtered_df = temp_df[temp_df["sex"] == sex_value].copy() if sex_value != "All" else temp_df.copy()
    return temp_df, filtered_df, sil_score, inertia_val


# Callback 1: Update Side Metrics Cards & Cluster Summary Cards
@app.callback(
    Output("metrics-cards", "children"),
    Output("analytics-results", "children"),
    Input("sex-filter", "value"),
    Input("k-filter", "value"),
    Input("feature-filter", "value")
)
def update_metrics_and_analytics(sex_value, k_value, selected_feature):
    clustered_df, filtered_df, sil_score, inertia_val = get_clustered_data(k_value, sex_value)
    feature_label = FEATURE_LABELS[selected_feature]

    cards = [
        html.Div([
            html.Div("Total Penguins", style={"fontSize": "14px", "color": "#555"}),
            html.Div(f"{len(filtered_df)}", style={"fontSize": "26px", "fontWeight": "bold", "color": "#17324D", "marginTop": "4px"})
        ], style=card_style),

        html.Div([
            html.Div("Silhouette Score", style={"fontSize": "14px", "color": "#555"}),
            html.Div(f"{sil_score:.3f}", style={"fontSize": "26px", "fontWeight": "bold", "color": "#2b7a78", "marginTop": "4px"})
        ], style=card_style),

        html.Div([
            html.Div("Inertia (WCSS)", style={"fontSize": "14px", "color": "#555"}),
            html.Div(f"{inertia_val:.1f}", style={"fontSize": "22px", "fontWeight": "bold", "color": "#3a506b", "marginTop": "4px"})
        ], style=card_style)
    ]

    if filtered_df.empty:
        return cards, html.Div("No matching records.", style=card_style)

    cluster_summary = (
        clustered_df.groupby("Cluster")[list(FEATURE_LABELS.keys())]
        .mean()
        .round(2)
    )

    cluster_cards = []
    for cluster_id, row in cluster_summary.iterrows():
        count_in_cluster = int((clustered_df["Cluster"] == cluster_id).sum())
        cluster_cards.append(
            html.Div([
                html.H4(f"Cluster {cluster_id}", style={"margin": "0 0 8px 0", "color": "#17324D"}),
                html.P(f"Count: {count_in_cluster}", style={"margin": "4px 0", "fontWeight": "bold", "color": "#2b7a78"}),
                html.P(f"Body Mass (g): {row['body_mass_g']}", style={"margin": "4px 0"}),
                html.P(f"Flipper Length (mm): {row['flipper_length_mm']}", style={"margin": "4px 0"}),
                html.P(f"Culmen Length (mm): {row['culmen_length_mm']}", style={"margin": "4px 0"}),
                html.P(f"Culmen Depth (mm): {row['culmen_depth_mm']}", style={"margin": "4px 0"})
            ], style={**card_style, "flex": "1", "minWidth": "200px", "textAlign": "left"})
        )

    results = html.Div([
        html.P(
            f"K-Means Clustering (K = {k_value}) | Overall Silhouette Score = {sil_score:.3f} | Focus: {feature_label}",
            style={"fontWeight": "bold", "marginBottom": "12px", "color": "#17324D"}
        ),
        html.Div(cluster_cards, style={"display": "flex", "flexWrap": "wrap", "gap": "15px"})
    ])

    return cards, results


# Callback 2: Update 3 Interactive Charts
@app.callback(
    Output("bar-chart", "figure"),
    Output("box-chart", "figure"),
    Output("scatter-chart", "figure"),
    Input("sex-filter", "value"),
    Input("k-filter", "value"),
    Input("feature-filter", "value")
)
def update_charts(sex_value, k_value, selected_feature):
    _, filtered_df, _, _ = get_clustered_data(k_value, sex_value)
    feature_label = FEATURE_LABELS[selected_feature]

    plot_df = filtered_df.rename(columns=FEATURE_LABELS).copy()
    plot_df["Sex"] = plot_df["sex"].str.title()

    summary = plot_df.groupby("Cluster", as_index=False)[feature_label].mean()
    bar_fig = px.bar(
        summary,
        x="Cluster",
        y=feature_label,
        color="Cluster",
        title=f"Average {feature_label} by Cluster",
        labels={"Cluster": "Cluster", feature_label: f"Average {feature_label}"}
    )
    box_fig = px.box(
        plot_df,
        x="Cluster",
        y=feature_label,
        color="Cluster",
        title=f"{feature_label} Distribution Across Clusters",
        labels={"Cluster": "Cluster", feature_label: feature_label}
    )
    scatter_fig = px.scatter(
        plot_df,
        x="Flipper Length (mm)",
        y=feature_label,
        color="Cluster",
        symbol="Sex",
        hover_data=["Culmen Length (mm)", "Culmen Depth (mm)", "Body Mass (g)"],
        title=f"Flipper Length (mm) vs {feature_label} by Cluster",
        labels={"Flipper Length (mm)": "Flipper Length (mm)", feature_label: feature_label}
    )

    for fig in [bar_fig, box_fig, scatter_fig]:
        fig.update_layout(template="plotly_white")

    return bar_fig, box_fig, scatter_fig


if __name__ == "__main__":
    app.run(debug=False)
