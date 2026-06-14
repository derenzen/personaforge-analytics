from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


APP_TITLE = "PersonaForge Analytics"
DATA_DIR = Path(__file__).parent / "data"

ASPECTS = {
    "Gameplay": {
        "sentiment": "gameplay_sentiment",
        "score": "gameplay_score",
    },
    "Graphics": {
        "sentiment": "graphics_sentiment",
        "score": "graphics_score",
    },
    "Performance": {
        "sentiment": "performance_sentiment",
        "score": "performance_score",
    },
    "Monetization": {
        "sentiment": "monetization_sentiment",
        "score": "monetization_score",
    },
    "Social": {
        "sentiment": "social_sentiment",
        "score": "social_score",
    },
    "Updates & Support": {
        "sentiment": "updates_support_sentiment",
        "score": "updates_support_score",
    },
}

SENTIMENT_COLS = [meta["sentiment"] for meta in ASPECTS.values()]
SCORE_COLS = [meta["score"] for meta in ASPECTS.values()]
BG = "rgba(0,0,0,0)"
GRID = "rgba(255,255,255,0.08)"
NEG = "#ef4444"
NEU = "#64748b"
POS = "#22c55e"


def streamlit_version_tuple() -> tuple[int, int]:
    parts = st.__version__.split(".")
    major = int(parts[0]) if parts and parts[0].isdigit() else 0
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    return major, minor


CONTAINER_KWARG = (
    {"width": "stretch"}
    if streamlit_version_tuple() >= (1, 50)
    else {"use_container_width": True}
)


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"] { font-size: 1.75rem; }
    [data-testid="stMetricDelta"] { font-size: 0.8rem; }
    .block-container { padding-top: 1.6rem; }
    .stDataFrame { border: 1px solid rgba(255,255,255,0.08); border-radius: 8px; }
    .kpi {
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 8px;
        padding: 0.85rem 0.95rem;
        background: rgba(255,255,255,0.03);
        min-height: 112px;
    }
    .kpi-label {
        color: rgba(248,250,252,0.72);
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.45rem;
    }
    .kpi-value {
        color: #f8fafc;
        font-size: 1.45rem;
        font-weight: 800;
        line-height: 1.15;
        overflow-wrap: anywhere;
    }
    .kpi-note {
        color: #22c55e;
        font-size: 0.78rem;
        margin-top: 0.45rem;
        line-height: 1.25;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_csv(name: str) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        st.error(f"Eksik veri dosyasi: {path}")
        st.stop()
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        encoding_errors="replace",
        on_bad_lines="skip",
    )


@st.cache_data(show_spinner="Veriler yukleniyor...")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reviews = read_csv("new_persona_labeled_reviews.csv")
    impact = read_csv("impact_score_global.csv")
    notebook_sample = read_csv("sample_labeled_son.csv")
    return clean_reviews(reviews), impact, clean_notebook_sample(notebook_sample)


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "review_id",
        "game_name",
        "category",
        "rating",
        "persona_name",
        *SENTIMENT_COLS,
        *SCORE_COLS,
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        st.error("Review verisinde eksik kolonlar var: " + ", ".join(missing))
        st.stop()

    out = df.copy()
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
    for col in SCORE_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ["game_name", "category", "persona_name", *SENTIMENT_COLS]:
        out[col] = out[col].astype(str).str.strip()
    out = out[~out["persona_name"].isin(["", "nan", "�"])]
    return out.dropna(subset=["rating"])


def clean_notebook_sample(df: pd.DataFrame) -> pd.DataFrame:
    required = {"review_id", "game_name", "category", "rating", "aspect", "sentiment"}
    missing = sorted(required.difference(df.columns))
    if missing:
        st.error("Notebook sample verisinde eksik kolonlar var: " + ", ".join(missing))
        st.stop()

    out = df.copy()
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
    for col in ["game_name", "category", "aspect", "sentiment"]:
        out[col] = out[col].astype(str).str.strip()
    return out.dropna(subset=["rating"])


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    with st.sidebar:
        st.header("PersonaForge")
        page = st.radio(
            "Sayfa",
            [
                "PersonaForge",
                "Aksiyon Plani",
                "Oyun Analizi",
                "Aspect Riskleri",
                "Impact Score",
                "Notebook Insight",
                "Veri Yukle",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("Filtreler")
        categories = st.multiselect(
            "Kategori",
            sorted(df["category"].dropna().unique()),
            default=sorted(df["category"].dropna().unique()),
        )
        games = st.multiselect(
            "Oyun",
            sorted(df["game_name"].dropna().unique()),
            default=sorted(df["game_name"].dropna().unique()),
        )
        personas = st.multiselect(
            "Persona",
            sorted(df["persona_name"].dropna().unique()),
            default=sorted(df["persona_name"].dropna().unique()),
        )
        rating_min, rating_max = st.slider(
            "Rating araligi",
            min_value=1,
            max_value=5,
            value=(1, 5),
        )

    filtered = df[
        df["category"].isin(categories)
        & df["game_name"].isin(games)
        & df["persona_name"].isin(personas)
        & df["rating"].between(rating_min, rating_max)
    ]
    return page, filtered


def active_reviews(default_df: pd.DataFrame) -> pd.DataFrame:
    uploaded = st.session_state.get("uploaded_reviews")
    if uploaded is None:
        return default_df
    return uploaded


def read_uploaded_reviews(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        raw = pd.read_csv(uploaded_file, encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip")
    elif name.endswith((".xlsx", ".xls")):
        raw = pd.read_excel(uploaded_file)
    else:
        raise ValueError("Desteklenen formatlar: CSV, XLSX, XLS")
    return clean_reviews(raw)


def pct(part: float, total: float) -> float:
    if total == 0 or pd.isna(total):
        return 0.0
    return round(part / total * 100, 1)


def kpi_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sentiment_distribution(series: pd.Series) -> tuple[float, float, float]:
    total = len(series)
    return (
        pct(series.eq("negative").sum(), total),
        pct(series.eq("neutral").sum(), total),
        pct(series.eq("positive").sum(), total),
    )


def stop_if_empty(df: pd.DataFrame, message: str = "Bu secimlerle gosterilecek veri bulunamadi.") -> None:
    if df.empty:
        st.warning(message)
        st.stop()


def aspect_sentiment_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for aspect, meta in ASPECTS.items():
        neg, neu, pos = sentiment_distribution(df[meta["sentiment"]])
        rows.append({"Aspect": aspect, "Negatif %": neg, "Notr %": neu, "Pozitif %": pos})
    return pd.DataFrame(rows)


def style_plot(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        plot_bgcolor=BG,
        paper_bgcolor=BG,
        font_color="white",
        height=height,
        margin=dict(t=46, b=18, l=18, r=18),
    )
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def stacked_sentiment_chart(df: pd.DataFrame, title: str) -> go.Figure:
    data = aspect_sentiment_table(df)
    fig = go.Figure()
    fig.add_bar(x=data["Aspect"], y=data["Negatif %"], name="Negatif", marker_color=NEG)
    fig.add_bar(x=data["Aspect"], y=data["Notr %"], name="Notr", marker_color=NEU)
    fig.add_bar(x=data["Aspect"], y=data["Pozitif %"], name="Pozitif", marker_color=POS)
    fig.update_layout(barmode="stack", title=title, legend=dict(orientation="h"))
    fig.update_yaxes(ticksuffix="%")
    return style_plot(fig)


def sentiment_page(df: pd.DataFrame) -> None:
    st.title("Sentiment")
    st.caption("Aspect dagilimlari ve oyun-aspect risk haritasi")
    stop_if_empty(df)

    table = aspect_sentiment_table(df)
    col1, col2 = st.columns([0.9, 1.1])
    with col1:
        st.dataframe(
            table,
            **CONTAINER_KWARG,
            hide_index=True,
        )
    with col2:
        fig = go.Figure(
            go.Scatterpolar(
                r=table["Negatif %"].tolist() + [table["Negatif %"].iloc[0]],
                theta=table["Aspect"].tolist() + [table["Aspect"].iloc[0]],
                fill="toself",
                name="Negatif %",
                line_color=NEG,
                fillcolor="rgba(239,68,68,0.16)",
            )
        )
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], gridcolor=GRID),
                angularaxis=dict(gridcolor=GRID),
            ),
            showlegend=False,
            title="Negatif sentiment radar",
        )
        st.plotly_chart(style_plot(fig, 330), **CONTAINER_KWARG)

    heat_data = {}
    game_sizes = df.groupby("game_name").size()
    for aspect, meta in ASPECTS.items():
        heat_data[aspect] = (
            df[df[meta["sentiment"]].eq("negative")].groupby("game_name").size()
            / game_sizes
            * 100
        ).round(1)

    heat_df = pd.DataFrame(heat_data).fillna(0).sort_values("Monetization", ascending=False)
    fig = go.Figure(
        go.Heatmap(
            z=heat_df.values,
            x=heat_df.columns,
            y=heat_df.index,
            colorscale=[[0, "#052e16"], [0.5, "#f59e0b"], [1, "#7f1d1d"]],
            text=heat_df.values.round(0).astype(int),
            texttemplate="%{text}%",
        )
    )
    fig.update_layout(title="Oyun x Aspect negatif orani")
    st.plotly_chart(style_plot(fig, 460), **CONTAINER_KWARG)


def game_page(df: pd.DataFrame) -> None:
    st.title("Oyun Analizi")
    stop_if_empty(df)

    game_options = sorted(df["game_name"].dropna().unique())
    if not game_options:
        st.warning("Oyun secimi icin veri bulunamadi.")
        return

    game = st.selectbox("Oyun sec", game_options)
    game_df = df[df["game_name"].eq(game)]
    stop_if_empty(game_df, "Secili oyun icin veri bulunamadi.")
    total = len(game_df)
    persona_counts = game_df["persona_name"].value_counts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Review", f"{total:,}")
    c2.metric("Ort. rating", f"{game_df['rating'].mean():.2f}")
    c3.metric("Dominant persona", persona_counts.index[0])
    c4.metric("Persona payi", f"%{pct(persona_counts.iloc[0], total):.1f}")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            stacked_sentiment_chart(game_df, f"{game} aspect sentiment"),
            **CONTAINER_KWARG,
        )
    with col2:
        rating_dist = game_df["rating"].value_counts().sort_index()
        fig = px.bar(
            x=rating_dist.index,
            y=rating_dist.values,
            labels={"x": "Rating", "y": "Review"},
            color=rating_dist.index,
            color_continuous_scale=["#ef4444", "#f59e0b", "#22c55e"],
            title="Rating dagilimi",
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plot(fig), **CONTAINER_KWARG)

    persona_share = (persona_counts / total * 100).round(1)
    fig = px.bar(
        x=persona_share.values,
        y=persona_share.index,
        orientation="h",
        labels={"x": "Pay %", "y": ""},
        color=persona_share.values,
        color_continuous_scale=["#38bdf8", "#8b5cf6", "#ef4444"],
        title=f"{game} persona dagilimi",
    )
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_plot(fig, 380), **CONTAINER_KWARG)


def persona_page(df: pd.DataFrame) -> None:
    st.title("PersonaForge")
    st.caption("Oyuncu segmentleri, risk alanlari ve persona bazli aksiyon oncelikleri")
    stop_if_empty(df)

    persona_counts = df["persona_name"].value_counts()
    profile = persona_summary(df)
    stop_if_empty(profile, "Persona ozeti icin veri bulunamadi.")
    largest = profile.iloc[0]
    riskiest = profile.sort_values("Negatif ort. %", ascending=False).iloc[0]
    best_rating = profile.sort_values("Avg rating", ascending=False).iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Persona sayisi", f"{df['persona_name'].nunique()}", f"{len(df):,} review")
    with c2:
        kpi_card("En buyuk segment", largest["Persona"], f"%{largest['Pay %']:.1f}")
    with c3:
        kpi_card("En riskli segment", riskiest["Persona"], f"%{riskiest['Negatif ort. %']:.1f} negatif")
    with c4:
        kpi_card("En memnun segment", best_rating["Persona"], f"{best_rating['Avg rating']:.2f} rating")

    col1, col2 = st.columns([0.9, 1.1])
    with col1:
        fig = go.Figure(
            go.Pie(
                labels=persona_counts.index,
                values=persona_counts.values,
                hole=0.55,
                textinfo="label+percent",
            )
        )
        fig.update_layout(showlegend=False, title="Persona paylari")
        st.plotly_chart(style_plot(fig, 390), **CONTAINER_KWARG)
    with col2:
        fig = px.scatter(
            profile,
            x="Avg rating",
            y="Negatif ort. %",
            size="Review",
            color="En negatif aspect",
            text="Persona",
            title="Segment risk haritasi",
            labels={"Avg rating": "Ortalama rating", "Negatif ort. %": "Ortalama negatif %"},
        )
        fig.update_traces(textposition="top center", textfont=dict(size=10))
        st.plotly_chart(style_plot(fig, 390), **CONTAINER_KWARG)

    persona_options = sorted(df["persona_name"].dropna().unique())
    if not persona_options:
        st.warning("Persona secimi icin veri bulunamadi.")
        return

    selected = st.selectbox("Persona sec", persona_options)
    selected_df = df[df["persona_name"].eq(selected)]
    stop_if_empty(selected_df, "Secili persona icin veri bulunamadi.")
    row = profile[profile["Persona"].eq(selected)].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Review", f"{int(row['Review']):,}", f"%{row['Pay %']:.1f}")
    c2.metric("Ort. rating", f"{row['Avg rating']:.2f}")
    c3.metric("En negatif aspect", row["En negatif aspect"])

    aspect_scores = (
        selected_df[SCORE_COLS]
        .mean()
        .rename(index={meta["score"]: aspect for aspect, meta in ASPECTS.items()})
    )
    colors = [POS if value >= 0 else NEG for value in aspect_scores.values]
    fig = go.Figure(
        go.Bar(
            x=aspect_scores.index,
            y=aspect_scores.values,
            marker_color=colors,
            text=[f"{value:+.2f}" for value in aspect_scores.values],
            textposition="outside",
        )
    )
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.20)")
    fig.update_yaxes(range=[-1.2, 1.2])
    fig.update_layout(title=f"{selected} aspect skor profili")
    st.plotly_chart(style_plot(fig, 340), **CONTAINER_KWARG)

    col1, col2 = st.columns(2)
    with col1:
        persona_games = selected_df["game_name"].value_counts().head(10)
        fig = px.bar(
            x=persona_games.values,
            y=persona_games.index,
            orientation="h",
            color=persona_games.values,
            color_continuous_scale=["#38bdf8", "#8b5cf6"],
            labels={"x": "Review", "y": ""},
            title=f"{selected} oyun yogunlugu",
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plot(fig, 360), **CONTAINER_KWARG)
    with col2:
        persona_aspect = aspect_sentiment_table(selected_df)
        fig = go.Figure()
        fig.add_bar(x=persona_aspect["Aspect"], y=persona_aspect["Negatif %"], name="Negatif", marker_color=NEG)
        fig.add_bar(x=persona_aspect["Aspect"], y=persona_aspect["Notr %"], name="Notr", marker_color=NEU)
        fig.add_bar(x=persona_aspect["Aspect"], y=persona_aspect["Pozitif %"], name="Pozitif", marker_color=POS)
        fig.update_layout(barmode="stack", title=f"{selected} sentiment dagilimi", legend=dict(orientation="h"))
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(style_plot(fig, 360), **CONTAINER_KWARG)

    st.subheader("Persona aksiyon tablosu")
    action_df = profile.copy()
    action_df["Aksiyon onceligi"] = action_df.apply(persona_action_label, axis=1)
    st.dataframe(
        action_df[
            [
                "Persona",
                "Review",
                "Pay %",
                "Avg rating",
                "En negatif aspect",
                "Negatif ort. %",
                "Aksiyon onceligi",
            ]
        ],
        **CONTAINER_KWARG,
        hide_index=True,
    )
    st.download_button(
        "Persona aksiyon tablosunu indir",
        data=action_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="persona_summary_actions.csv",
        mime="text/csv",
    )


def persona_summary(df: pd.DataFrame) -> pd.DataFrame:
    columns = ["Persona", "Review", "Pay %", "Avg rating", "En negatif aspect", "Negatif ort. %"]
    rows = []
    for persona, group in df.groupby("persona_name"):
        aspect_neg = {
            aspect: group[meta["sentiment"]].eq("negative").mean() * 100
            for aspect, meta in ASPECTS.items()
        }
        rows.append(
            {
                "Persona": persona,
                "Review": len(group),
                "Pay %": round(len(group) / len(df) * 100, 1),
                "Avg rating": round(group["rating"].mean(), 2),
                "En negatif aspect": max(aspect_neg, key=aspect_neg.get),
                "Negatif ort. %": round(sum(aspect_neg.values()) / len(aspect_neg), 1),
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows).sort_values("Review", ascending=False)


def persona_action_label(row: pd.Series) -> str:
    aspect = row["En negatif aspect"]
    if aspect == "Monetization":
        return "Fiyatlandirma / reward economy testi"
    if aspect == "Performance":
        return "Stabilite ve cihaz performansi iyilestirme"
    if aspect == "Gameplay":
        return "Core loop, difficulty ve level design incelemesi"
    if aspect == "Updates & Support":
        return "Update kalitesi ve destek iletisim plani"
    if aspect == "Social":
        return "Clan, matchmaking ve sosyal baglilik deneyi"
    return "Gorsel kalite ve polish backlog'u"


def action_plan_page(df: pd.DataFrame) -> None:
    st.title("Aksiyon Plani")
    st.caption("Persona, aspect ve oyun secerek odakli iyilestirme onerisi uret")
    stop_if_empty(df)

    plan = persona_aspect_priorities(df)
    stop_if_empty(plan, "Aksiyon plani icin yeterli veri bulunamadi.")

    control1, control2, control3 = st.columns(3)
    with control1:
        persona_options = ["Otomatik oner"] + sorted(df["persona_name"].unique())
        selected_persona = st.selectbox("Persona", persona_options)
    with control2:
        aspect_options = ["Otomatik oner"] + list(ASPECTS.keys())
        selected_aspect = st.selectbox("Aspect", aspect_options)
    with control3:
        game_options = ["Tum oyunlar"] + sorted(df["game_name"].unique())
        selected_game = st.selectbox("Oyun", game_options)

    scoped_df = df.copy()
    if selected_game != "Tum oyunlar":
        scoped_df = scoped_df[scoped_df["game_name"].eq(selected_game)]

    scoped_plan = persona_aspect_priorities(scoped_df)
    if selected_persona != "Otomatik oner":
        scoped_plan = scoped_plan[scoped_plan["Persona"].eq(selected_persona)]
    if selected_aspect != "Otomatik oner":
        scoped_plan = scoped_plan[scoped_plan["Aspect"].eq(selected_aspect)]

    if scoped_plan.empty:
        st.warning("Bu secimlerle aksiyon hesabi icin veri bulunamadi.")
        return

    focus = scoped_plan.iloc[0]
    focus_df = scoped_df[scoped_df["persona_name"].eq(focus["Persona"])]
    focus_aspect_col = ASPECTS[focus["Aspect"]]["sentiment"]
    negative_examples = focus_df[focus_df[focus_aspect_col].eq("negative")]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Secili odak", focus["Persona"], focus["Aspect"])
    with c2:
        kpi_card("Negatif oran", f"%{focus['Negatif %']:.1f}", f"{int(focus['Negatif review']):,} negatif")
    with c3:
        kpi_card("Etkilenen review", f"{int(focus['Review']):,}", f"Skor {focus['Oncelik skoru']:.1f}")
    with c4:
        kpi_card("Aksiyon", focus["Aksiyon"], "onerilen deney alani")

    st.subheader("Odakli oneriler")
    recommendation_rows = action_recommendations(focus["Aspect"], focus["Persona"], selected_game)
    st.dataframe(recommendation_rows, **CONTAINER_KWARG, hide_index=True)

    st.download_button(
        "Secili aksiyon planini indir",
        data=scoped_plan.to_csv(index=False).encode("utf-8-sig"),
        file_name="personaforge_action_plan.csv",
        mime="text/csv",
    )

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            scoped_plan.head(12).sort_values("Oncelik skoru"),
            x="Oncelik skoru",
            y="Persona",
            color="Aspect",
            orientation="h",
            title="Secime gore en yuksek oncelikler",
            labels={"Persona": "", "Oncelik skoru": "Oncelik skoru"},
        )
        st.plotly_chart(style_plot(fig, 430), **CONTAINER_KWARG)
    with col2:
        pivot = scoped_plan.pivot_table(
            index="Persona",
            columns="Aspect",
            values="Negatif %",
            aggfunc="max",
            fill_value=0,
        )
        fig = go.Figure(
            go.Heatmap(
                z=pivot.values,
                x=pivot.columns,
                y=pivot.index,
                colorscale=[[0, "#052e16"], [0.5, "#f59e0b"], [1, "#7f1d1d"]],
                text=pivot.values.round(0).astype(int),
                texttemplate="%{text}%",
            )
        )
        fig.update_layout(title="Persona x Aspect negatif risk")
        st.plotly_chart(style_plot(fig, 430), **CONTAINER_KWARG)

    st.subheader("Negatif review dagilimi")
    if negative_examples.empty:
        st.caption("Secili odakta negatif review bulunmuyor.")
    else:
        game_counts = negative_examples["game_name"].value_counts().head(10)
        fig = px.bar(
            x=game_counts.values,
            y=game_counts.index,
            orientation="h",
            color=game_counts.values,
            color_continuous_scale=["#f59e0b", "#ef4444"],
            labels={"x": "Negatif review", "y": ""},
            title=f"{focus['Persona']} / {focus['Aspect']} negatif review yogunlugu",
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plot(fig, 360), **CONTAINER_KWARG)


def persona_aspect_priorities(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "Persona",
        "Aspect",
        "Review",
        "Negatif review",
        "Negatif %",
        "Avg score",
        "Oncelik skoru",
        "Aksiyon",
    ]
    rows = []
    for persona, group in df.groupby("persona_name"):
        review_count = len(group)
        for aspect, meta in ASPECTS.items():
            sentiment = group[meta["sentiment"]]
            neg_count = int(sentiment.eq("negative").sum())
            neg_pct = pct(neg_count, review_count)
            avg_score = round(group[meta["score"]].mean(), 3)
            rows.append(
                {
                    "Persona": persona,
                    "Aspect": aspect,
                    "Review": review_count,
                    "Negatif review": neg_count,
                    "Negatif %": neg_pct,
                    "Avg score": avg_score,
                    "Oncelik skoru": round(neg_pct * (review_count ** 0.5), 1),
                    "Aksiyon": aspect_action_label(aspect),
                }
            )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows).sort_values("Oncelik skoru", ascending=False)


def aspect_action_label(aspect: str) -> str:
    if aspect == "Monetization":
        return "Fiyat / reward economy"
    if aspect == "Performance":
        return "Stabilite / optimizasyon"
    if aspect == "Gameplay":
        return "Core loop / zorluk"
    if aspect == "Updates & Support":
        return "Update kalitesi / destek"
    if aspect == "Social":
        return "Sosyal baglilik"
    return "Gorsel kalite"


def action_recommendations(aspect: str, persona: str, game: str) -> pd.DataFrame:
    scope = "tum oyunlarda" if game == "Tum oyunlar" else game
    templates = {
        "Monetization": [
            ("Paket/reward dengesini test et", "IAP fiyat algisi, reklam baskisi ve reward yeterliligi kontrol edilir."),
            ("F2P dostu alternatif tasarla", "Soft currency, daily reward veya ad-free deneme gibi dusuk riskli varyant denenir."),
            ("Paywall anlarini izle", "Negatif yorum yogunlasan level/event noktalarinda economy friction aranir."),
        ],
        "Performance": [
            ("Cihaz segmenti audit'i yap", "Crash, FPS, loading ve battery sikayetleri cihaz sinifina gore ayrilir."),
            ("Hotfix onceligi belirle", "En cok negatif ureten oyun/persona kombinasyonunda stabilite backlog'u one alinir."),
            ("Low-end deneyimi azaltimli modla test et", "Grafik/fizik ayarlariyla performans sikayeti dusuyor mu olculur."),
        ],
        "Gameplay": [
            ("Core loop friction noktalarini incele", "Zorluk, tekrar, level pacing ve RNG sikayetleri ayrilir."),
            ("Difficulty/retry deneyleri kur", "Kayip sonrasi destek, booster veya daha yumusak retry akisi test edilir."),
            ("Erken/orta oyun ayrimi yap", "Gameplay sikayeti hangi progression bolgesinde yogunlasiyor bakilir."),
        ],
        "Updates & Support": [
            ("Update sonrasi sikayetleri ayir", "Patch, event ve support cevap gecikmesi ayri incelenir."),
            ("Iletisim notlarini guclendir", "Patch note, in-app mesaj ve destek makrolari sikayet diline gore yenilenir."),
            ("Regression kontrol listesi kur", "Update sonrasi tekrarlayan negatif tema icin QA checklist olusturulur."),
        ],
        "Social": [
            ("Sosyal baglilik hunisini incele", "Clan, friend invite, matchmaking ve chat sikayetleri ayrilir."),
            ("Matchmaking adaleti testi yap", "Persona bazinda haksizlik/frustration yorumlariyla MMR deneyi planlanir."),
            ("Kooperatif motivasyonu guclendir", "Takim odulleri ve sosyal hedeflerin retention etkisi olculur."),
        ],
        "Graphics": [
            ("Gorsel kalite sikayetlerini sinifla", "Style, readability, VFX yogunlugu ve cihaz uyumu ayri incelenir."),
            ("Readability polish yap", "UI okunabilirligi, feedback animasyonlari ve combat clarity test edilir."),
            ("Grafik ayarlari deneyini ekle", "Performansla karisan grafik sikayetleri icin kalite secenekleri denenir."),
        ],
    }
    rows = []
    for priority, (action, rationale) in enumerate(templates.get(aspect, []), start=1):
        rows.append(
            {
                "Oncelik": priority,
                "Persona": persona,
                "Kapsam": scope,
                "Aksiyon": action,
                "Neden": rationale,
            }
        )
    return pd.DataFrame(rows)


def impact_page(df: pd.DataFrame, impact: pd.DataFrame) -> None:
    st.title("Impact Score")
    st.caption("Mention frekansi ve negatif yogunluk karmasi")
    stop_if_empty(df)

    impact = impact.copy()
    required = {"rank", "aspect", "total", "negative", "neg_rate", "impact_score"}
    missing = sorted(required.difference(impact.columns))
    if missing:
        st.error("Impact score verisinde eksik kolonlar var: " + ", ".join(missing))
        return
    stop_if_empty(impact, "Impact score icin veri bulunamadi.")

    for col in ["total", "negative", "neg_rate", "impact_score"]:
        impact[col] = pd.to_numeric(impact[col], errors="coerce")
    impact = impact.dropna(subset=["total", "negative", "neg_rate", "impact_score"])
    stop_if_empty(impact, "Impact score sayisal verileri okunamadi.")

    impact["neg_rate_pct"] = impact["neg_rate"] * 100
    top = impact.sort_values("impact_score", ascending=False).iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("En yuksek impact", top["aspect"], f"{top['impact_score']:.4f}")
    c2.metric("Toplam mention", f"{int(impact['total'].sum()):,}")
    c3.metric("Ortalama neg rate", f"%{impact['neg_rate_pct'].mean():.1f}")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            impact.sort_values("impact_score"),
            x="impact_score",
            y="aspect",
            orientation="h",
            color="impact_score",
            text="impact_score",
            color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"],
            title="Global Impact Score",
        )
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plot(fig), **CONTAINER_KWARG)
    with col2:
        fig = px.scatter(
            impact,
            x="total",
            y="neg_rate_pct",
            size="impact_score",
            color="aspect",
            text="aspect",
            labels={"total": "Mention", "neg_rate_pct": "Negatif rate %"},
            title="Negatif rate vs mention volume",
        )
        fig.update_traces(textposition="top center")
        st.plotly_chart(style_plot(fig), **CONTAINER_KWARG)

    real = aspect_sentiment_table(df)
    st.subheader("96K corpus sentiment karsilastirmasi")
    st.dataframe(real, **CONTAINER_KWARG, hide_index=True)
    st.subheader("Impact tablosu")
    st.dataframe(
        impact[["rank", "aspect", "total", "negative", "neg_rate_pct", "impact_score"]],
        **CONTAINER_KWARG,
        hide_index=True,
    )


def notebook_sentiment_counts() -> pd.Series:
    return pd.Series({"negative": 1602, "neutral": 484, "positive": 1144})


def notebook_aspect_sentiment() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "negative": {
                "Gameplay": 40.7,
                "Graphics": 27.6,
                "Monetization": 77.1,
                "Performance": 75.8,
                "Social": 53.3,
                "Updates_Support": 71.6,
            },
            "neutral": {
                "Gameplay": 15.7,
                "Graphics": 16.4,
                "Monetization": 13.9,
                "Performance": 13.0,
                "Social": 17.3,
                "Updates_Support": 6.0,
            },
            "positive": {
                "Gameplay": 43.6,
                "Graphics": 56.0,
                "Monetization": 9.0,
                "Performance": 11.1,
                "Social": 29.4,
                "Updates_Support": 22.4,
            },
        }
    )


def notebook_category_sentiment() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "negative": {
                "Battle_Royale": 52.8,
                "Casual_Puzzle": 58.3,
                "Hybrid_Casual": 51.6,
                "RPG_Gacha": 39.1,
                "Strategy": 50.5,
            },
            "neutral": {
                "Battle_Royale": 10.3,
                "Casual_Puzzle": 13.8,
                "Hybrid_Casual": 21.2,
                "RPG_Gacha": 14.5,
                "Strategy": 13.8,
            },
            "positive": {
                "Battle_Royale": 36.9,
                "Casual_Puzzle": 27.9,
                "Hybrid_Casual": 27.2,
                "RPG_Gacha": 46.4,
                "Strategy": 35.7,
            },
        }
    )


def notebook_analysis_page(sample: pd.DataFrame) -> None:
    st.title("Notebook Insight")
    st.caption("`son hali.ipynb` sonuclarindan aspect, kategori ve oyun-aspect sikayet haritasi")

    total = 3230
    sentiment_counts = notebook_sentiment_counts()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Inference satiri", f"{total:,}", f"{sample['review_id'].nunique():,} source review")
    with c2:
        kpi_card("Negatif yogunluk", "%49.6", "Notebook tahmini")
    with c3:
        kpi_card("Negatif", f"%{pct(sentiment_counts.get('negative', 0), total):.1f}", f"{sentiment_counts.get('negative', 0):,} tahmin")
    with c4:
        kpi_card("Pozitif", f"%{pct(sentiment_counts.get('positive', 0), total):.1f}", f"{sentiment_counts.get('positive', 0):,} tahmin")

    st.info(
        "Subset bulgularinda Monetization ve Performance en negatif aspect'ler olarak one cikiyor. "
        "Bu sayfa model karsilastirmasindan cok PersonaForge segment yorumlarini destekleyen sikayet alanlarini gosterir."
    )

    aspect_pct = notebook_aspect_sentiment()
    category_pct = notebook_category_sentiment()

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        fig.add_bar(x=aspect_pct.index, y=aspect_pct["negative"], name="Negatif", marker_color=NEG)
        fig.add_bar(x=aspect_pct.index, y=aspect_pct["neutral"], name="Notr", marker_color=NEU)
        fig.add_bar(x=aspect_pct.index, y=aspect_pct["positive"], name="Pozitif", marker_color=POS)
        fig.update_layout(barmode="stack", title="Aspect bazinda predicted sentiment", legend=dict(orientation="h"))
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(style_plot(fig), **CONTAINER_KWARG)
    with col2:
        fig = go.Figure()
        fig.add_bar(x=category_pct.index, y=category_pct["negative"], name="Negatif", marker_color=NEG)
        fig.add_bar(x=category_pct.index, y=category_pct["neutral"], name="Notr", marker_color=NEU)
        fig.add_bar(x=category_pct.index, y=category_pct["positive"], name="Pozitif", marker_color=POS)
        fig.update_layout(barmode="stack", title="Kategori bazinda predicted sentiment", legend=dict(orientation="h"))
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(style_plot(fig), **CONTAINER_KWARG)


def upload_page(current_df: pd.DataFrame) -> None:
    st.title("Veri Yukle")
    st.caption("Yeni PersonaForge ciktilarini yukleyip dashboard'u ayni formatta tekrar kullan")

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("Aktif review", f"{len(current_df):,}", f"{current_df['game_name'].nunique()} oyun")
    with c2:
        kpi_card("Persona", f"{current_df['persona_name'].nunique()}", "aktif veri")
    with c3:
        source = "Yuklenen veri" if st.session_state.get("uploaded_reviews") is not None else "Varsayilan 96K veri"
        kpi_card("Kaynak", source, "dashboard genelinde aktif")

    uploaded_file = st.file_uploader(
        "CSV veya Excel dosyasi yukle",
        type=["csv", "xlsx", "xls"],
        help="Dosyada game_name, category, rating, persona_name ve aspect sentiment/score kolonlari olmali.",
    )

    if uploaded_file is not None:
        try:
            uploaded_reviews = read_uploaded_reviews(uploaded_file)
        except Exception as exc:
            st.error(f"Dosya okunamadi: {exc}")
        else:
            st.session_state["uploaded_reviews"] = uploaded_reviews
            st.success(
                f"Yuklendi: {len(uploaded_reviews):,} review, "
                f"{uploaded_reviews['game_name'].nunique()} oyun, "
                f"{uploaded_reviews['persona_name'].nunique()} persona."
            )
            st.rerun()

    if st.session_state.get("uploaded_reviews") is not None:
        if st.button("Varsayilan veriye don"):
            st.session_state.pop("uploaded_reviews", None)
            st.rerun()

    st.subheader("Beklenen kolonlar")
    schema = pd.DataFrame(
        {
            "Kolon": [
                "review_id",
                "game_name",
                "category",
                "rating",
                "persona_name",
                *SENTIMENT_COLS,
                *SCORE_COLS,
            ],
            "Aciklama": [
                "Tekil review kimligi",
                "Oyun adi",
                "Oyun kategorisi",
                "1-5 rating",
                "Persona/segment adi",
                *["Aspect sentiment: negative, neutral veya positive" for _ in SENTIMENT_COLS],
                *["Aspect skor degeri: genelde -1, 0, 1" for _ in SCORE_COLS],
            ],
        }
    )
    st.dataframe(schema, **CONTAINER_KWARG, hide_index=True)

    st.subheader("Aktif veri onizleme")
    st.dataframe(current_df.head(20), **CONTAINER_KWARG, hide_index=True)


reviews_df, impact_df, notebook_sample_df = load_data()
current_reviews_df = active_reviews(reviews_df)
page_name, filtered_df = apply_filters(current_reviews_df)

if page_name == "Veri Yukle":
    upload_page(current_reviews_df)
    st.stop()

if filtered_df.empty:
    st.warning("Secili filtrelerle gosterilecek veri bulunamadi.")
    st.stop()

if page_name == "PersonaForge":
    persona_page(filtered_df)
elif page_name == "Aksiyon Plani":
    action_plan_page(filtered_df)
elif page_name == "Aspect Riskleri":
    sentiment_page(filtered_df)
elif page_name == "Oyun Analizi":
    game_page(filtered_df)
elif page_name == "Impact Score":
    impact_page(filtered_df, impact_df)
elif page_name == "Notebook Insight":
    notebook_analysis_page(notebook_sample_df)
