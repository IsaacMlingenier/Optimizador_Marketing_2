
# ============================================================
# OPTIMIZADOR INTELIGENTE DE CAMPAÑAS DIGITALES
# Ciencia de Datos + Machine Learning + Optimización + Streamlit
# Autor: Prototipo académico
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.inspection import permutation_importance

# ------------------------------------------------------------
# CONFIGURACIÓN GENERAL
# ------------------------------------------------------------
st.set_page_config(
    page_title="Optimizador Inteligente de Campañas Digitales",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------
# ESTILOS CSS
# ------------------------------------------------------------
st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #111827;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
        padding: 1.1rem;
        border-radius: 18px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 4px 14px rgba(0,0,0,0.05);
    }
    .insight-box {
        background: #111827;
        color: white;
        padding: 1.2rem;
        border-radius: 18px;
        font-size: 1.05rem;
        margin-top: 0.7rem;
        margin-bottom: 1rem;
    }
    .warning-box {
        background: #fff7ed;
        color: #7c2d12;
        padding: 1rem;
        border-radius: 14px;
        border: 1px solid #fed7aa;
        margin-top: 0.5rem;
    }
    .success-box {
        background: #ecfdf5;
        color: #064e3b;
        padding: 1rem;
        border-radius: 14px;
        border: 1px solid #a7f3d0;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# FUNCIONES AUXILIARES
# ------------------------------------------------------------
@st.cache_data
def generate_synthetic_campaign_data(n_rows=720, seed=42):
    """
    Genera una base sintética realista de campañas digitales.
    La idea es que la app funcione incluso si el usuario no tiene datos.
    """
    rng = np.random.default_rng(seed)

    canales = ["Google Ads", "Meta Ads", "TikTok Ads", "LinkedIn Ads", "Email Marketing"]
    objetivos = ["Leads", "Ventas", "Registros", "Tráfico cualificado"]
    segmentos = ["Jóvenes", "Profesionales", "Empresas", "Estudiantes", "Emprendedores"]
    dispositivos = ["Móvil", "Desktop", "Tablet"]

    # Parámetros por canal para simular comportamientos distintos
    canal_params = {
        "Google Ads":       {"ctr": 0.045, "lead_rate": 0.14, "conv_rate": 0.20, "cpm": 24000, "ticket": 380000},
        "Meta Ads":         {"ctr": 0.037, "lead_rate": 0.11, "conv_rate": 0.16, "cpm": 19000, "ticket": 310000},
        "TikTok Ads":       {"ctr": 0.052, "lead_rate": 0.08, "conv_rate": 0.10, "cpm": 16000, "ticket": 240000},
        "LinkedIn Ads":     {"ctr": 0.025, "lead_rate": 0.17, "conv_rate": 0.23, "cpm": 42000, "ticket": 520000},
        "Email Marketing":  {"ctr": 0.085, "lead_rate": 0.21, "conv_rate": 0.27, "cpm": 8000,  "ticket": 280000},
    }

    rows = []
    dates = pd.date_range("2025-01-01", periods=n_rows, freq="D")

    for i in range(n_rows):
        canal = rng.choice(canales, p=[0.27, 0.27, 0.16, 0.13, 0.17])
        objetivo = rng.choice(objetivos)
        segmento = rng.choice(segmentos)
        dispositivo = rng.choice(dispositivos, p=[0.64, 0.29, 0.07])

        # Inversión base por canal
        if canal == "Email Marketing":
            inversion = rng.uniform(150_000, 1_200_000)
        elif canal == "LinkedIn Ads":
            inversion = rng.uniform(700_000, 4_500_000)
        else:
            inversion = rng.uniform(300_000, 3_800_000)

        params = canal_params[canal]

        # Efectos contextuales
        segment_factor = {
            "Jóvenes": 0.95,
            "Profesionales": 1.08,
            "Empresas": 1.16,
            "Estudiantes": 1.02,
            "Emprendedores": 1.10
        }[segmento]

        objective_factor = {
            "Leads": 1.06,
            "Ventas": 0.96,
            "Registros": 1.03,
            "Tráfico cualificado": 0.92
        }[objetivo]

        device_factor = {
            "Móvil": 1.04,
            "Desktop": 1.00,
            "Tablet": 0.91
        }[dispositivo]

        # Impresiones como función de inversión y CPM
        impresiones = int((inversion / params["cpm"]) * 1000 * rng.normal(1, 0.13))
        impresiones = max(1000, impresiones)

        # Clics, leads y conversiones con ruido
        ctr_real = max(0.002, params["ctr"] * rng.normal(1, 0.18) * device_factor)
        clics = int(impresiones * ctr_real)
        clics = max(20, clics)

        lead_rate_real = max(0.01, params["lead_rate"] * rng.normal(1, 0.20) * segment_factor)
        leads = int(clics * lead_rate_real)
        leads = max(1, leads)

        conv_rate_real = max(0.005, params["conv_rate"] * rng.normal(1, 0.22) * objective_factor * segment_factor)
        conversiones = int(leads * conv_rate_real)
        conversiones = max(0, conversiones)

        ticket_real = params["ticket"] * rng.normal(1, 0.20)
        ingresos = max(0, conversiones * ticket_real)

        rows.append({
            "fecha": dates[i],
            "campaña": f"Campaña_{i+1:04d}",
            "canal": canal,
            "objetivo": objetivo,
            "segmento": segmento,
            "dispositivo": dispositivo,
            "inversion": round(inversion, 0),
            "impresiones": impresiones,
            "clics": clics,
            "leads": leads,
            "conversiones": conversiones,
            "ingresos": round(ingresos, 0)
        })

    df = pd.DataFrame(rows)
    return add_marketing_metrics(df)


def add_marketing_metrics(df):
    """
    Agrega métricas clásicas de marketing digital.
    """
    df = df.copy()

    required = ["inversion", "impresiones", "clics", "leads", "conversiones", "ingresos"]
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["CTR"] = np.where(df["impresiones"] > 0, df["clics"] / df["impresiones"], 0)
    df["CPC"] = np.where(df["clics"] > 0, df["inversion"] / df["clics"], 0)
    df["CPL"] = np.where(df["leads"] > 0, df["inversion"] / df["leads"], 0)
    df["CPA"] = np.where(df["conversiones"] > 0, df["inversion"] / df["conversiones"], np.nan)
    df["tasa_conversion"] = np.where(df["leads"] > 0, df["conversiones"] / df["leads"], 0)
    df["ROI"] = np.where(df["inversion"] > 0, (df["ingresos"] - df["inversion"]) / df["inversion"], 0)

    return df


def currency(value):
    return f"${value:,.0f}".replace(",", ".")


def pct(value):
    return f"{value*100:,.2f}%".replace(",", "X").replace(".", ",").replace("X", ".")


def safe_mean(series):
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return s.mean() if len(s) else 0


def validate_columns(df):
    needed = {"canal", "inversion", "impresiones", "clics", "leads", "conversiones", "ingresos"}
    missing = needed - set(df.columns)
    return missing


@st.cache_resource
def train_model(df, target="conversiones", model_name="Random Forest"):
    """
    Entrena el modelo predictivo.
    """
    data = df.copy()

    features = [
        "canal", "objetivo", "segmento", "dispositivo",
        "inversion", "impresiones", "clics", "leads",
        "CTR", "CPC", "CPL", "tasa_conversion"
    ]

    # Si el usuario carga datos sin algunas columnas opcionales, las creamos.
    for col in ["objetivo", "segmento", "dispositivo"]:
        if col not in data.columns:
            data[col] = "No especificado"

    X = data[features].copy()
    y = pd.to_numeric(data[target], errors="coerce").fillna(0)

    categorical_features = ["canal", "objetivo", "segmento", "dispositivo"]
    numeric_features = [c for c in features if c not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features)
        ]
    )

    if model_name == "Gradient Boosting":
        regressor = GradientBoostingRegressor(random_state=42)
    else:
        regressor = RandomForestRegressor(
            n_estimators=220,
            max_depth=10,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", regressor)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    preds = np.maximum(preds, 0)

    metrics = {
        "MAE": mean_absolute_error(y_test, preds),
        "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
        "R2": r2_score(y_test, preds)
    }

    return pipeline, metrics, X_test, y_test, preds, features


def estimate_channel_performance(df, model, budget, channel, objective, segment, device):
    """
    Construye un escenario hipotético para un canal y presupuesto.
    Estima impresiones, clics y leads con eficiencia histórica del canal.
    Luego usa el modelo para predecir conversiones.
    """
    channel_df = df[df["canal"] == channel].copy()

    if len(channel_df) < 3:
        channel_df = df.copy()

    inv_mean = max(channel_df["inversion"].mean(), 1)

    impressions_per_peso = safe_mean(channel_df["impresiones"] / channel_df["inversion"])
    clicks_per_impression = safe_mean(channel_df["clics"] / channel_df["impresiones"])
    leads_per_click = safe_mean(channel_df["leads"] / channel_df["clics"])

    impressions_per_peso = max(impressions_per_peso, 0.0001)
    clicks_per_impression = np.clip(clicks_per_impression, 0.001, 0.20)
    leads_per_click = np.clip(leads_per_click, 0.005, 0.60)

    # Efecto de saturación: después de cierto punto, invertir más no crece linealmente.
    saturation = np.sqrt(max(budget, 1) / inv_mean)
    saturation = min(saturation, 2.2)

    impresiones = budget * impressions_per_peso * saturation
    clics = impresiones * clicks_per_impression
    leads = clics * leads_per_click

    scenario = pd.DataFrame([{
        "canal": channel,
        "objetivo": objective,
        "segmento": segment,
        "dispositivo": device,
        "inversion": budget,
        "impresiones": impresiones,
        "clics": clics,
        "leads": leads,
        "CTR": clicks_per_impression,
        "CPC": budget / max(clics, 1),
        "CPL": budget / max(leads, 1),
        "tasa_conversion": safe_mean(channel_df["tasa_conversion"])
    }])

    prediction = float(model.predict(scenario)[0])
    return max(0, prediction)


def random_budget_optimizer(
    df,
    model,
    total_budget,
    channels,
    min_pct,
    max_pct,
    objective,
    segment,
    device,
    iterations=4500,
    seed=123
):
    """
    Optimización por búsqueda aleatoria controlada.
    Ventaja para una charla: es intuitiva y fácil de explicar.
    Prueba miles de distribuciones de presupuesto y selecciona la mejor.
    """
    rng = np.random.default_rng(seed)
    n = len(channels)

    min_budget = total_budget * min_pct
    max_budget = total_budget * max_pct

    if min_budget * n > total_budget:
        raise ValueError("La inversión mínima por canal es demasiado alta para el presupuesto total.")

    best = None
    best_score = -np.inf
    records = []

    for _ in range(iterations):
        # Distribución aleatoria inicial
        weights = rng.dirichlet(np.ones(n))
        allocation = weights * total_budget

        # Aplicar límites mínimos y máximos mediante recorte y normalización
        allocation = np.clip(allocation, min_budget, max_budget)
        allocation = allocation / allocation.sum() * total_budget

        # Revalidar límites después de normalizar
        if np.any(allocation < min_budget * 0.92) or np.any(allocation > max_budget * 1.08):
            continue

        predicted_conversions = []
        for ch, b in zip(channels, allocation):
            pred = estimate_channel_performance(
                df=df,
                model=model,
                budget=b,
                channel=ch,
                objective=objective,
                segment=segment,
                device=device
            )
            predicted_conversions.append(pred)

        total_pred = sum(predicted_conversions)

        row = {ch: allocation[i] for i, ch in enumerate(channels)}
        row["conversiones_estimadas"] = total_pred
        records.append(row)

        if total_pred > best_score:
            best_score = total_pred
            best = pd.DataFrame({
                "canal": channels,
                "presupuesto_optimizado": allocation,
                "conversiones_estimadas": predicted_conversions
            })

    frontier = pd.DataFrame(records).sort_values("conversiones_estimadas", ascending=False).head(150)
    return best, frontier


def current_allocation_baseline(df, model, total_budget, channels, objective, segment, device):
    """
    Crea un escenario base usando la distribución histórica promedio por canal.
    """
    historical = df.groupby("canal")["inversion"].sum()
    historical = historical.reindex(channels).fillna(0)

    if historical.sum() <= 0:
        weights = np.ones(len(channels)) / len(channels)
    else:
        weights = historical / historical.sum()

    budgets = weights.values * total_budget

    preds = [
        estimate_channel_performance(df, model, b, ch, objective, segment, device)
        for ch, b in zip(channels, budgets)
    ]

    return pd.DataFrame({
        "canal": channels,
        "presupuesto_actual_estimado": budgets,
        "conversiones_estimadas": preds
    })


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
st.sidebar.title("🚀 Configuración")

data_option = st.sidebar.radio(
    "Fuente de datos",
    ["Usar datos sintéticos", "Cargar archivo CSV"],
    index=0
)

st.sidebar.markdown("---")

target = st.sidebar.selectbox(
    "Variable objetivo del modelo",
    ["conversiones", "ingresos"],
    index=0
)

model_name = st.sidebar.selectbox(
    "Modelo predictivo",
    ["Random Forest", "Gradient Boosting"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Este prototipo muestra el ciclo completo: datos → métricas → predicción → optimización → decisión."
)

# ------------------------------------------------------------
# ENCABEZADO
# ------------------------------------------------------------
st.markdown('<div class="main-title">🚀 Optimizador Inteligente de Campañas Digitales</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Ciencia de datos, machine learning y optimización para decidir dónde invertir mejor el presupuesto digital.</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="insight-box">
<b>Pregunta central:</b> si tienes un presupuesto limitado, ¿cómo deberías distribuirlo entre canales digitales para maximizar conversiones, ingresos o retorno?
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# CARGA O GENERACIÓN DE DATOS
# ------------------------------------------------------------
if data_option == "Usar datos sintéticos":
    n_rows = st.sidebar.slider("Número de campañas simuladas", 250, 1500, 720, 50)
    df = generate_synthetic_campaign_data(n_rows=n_rows)
else:
    file = st.sidebar.file_uploader("Carga un CSV de campañas", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)
        missing = validate_columns(df)
        if missing:
            st.error(f"El archivo no tiene las columnas mínimas requeridas: {', '.join(missing)}")
            st.stop()

        for col in ["objetivo", "segmento", "dispositivo"]:
            if col not in df.columns:
                df[col] = "No especificado"

        df = add_marketing_metrics(df)
    else:
        st.warning("Carga un archivo CSV o selecciona datos sintéticos.")
        st.stop()

# ------------------------------------------------------------
# TABS PRINCIPALES
# ------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Diagnóstico",
    "🤖 Modelo predictivo",
    "🎛️ Simulador",
    "🧠 Optimización",
    "📁 Datos"
])

# ------------------------------------------------------------
# TAB 1: DIAGNÓSTICO
# ------------------------------------------------------------
with tab1:
    st.subheader("📊 Diagnóstico ejecutivo de campañas")

    total_investment = df["inversion"].sum()
    total_conversions = df["conversiones"].sum()
    total_revenue = df["ingresos"].sum()
    avg_roi = safe_mean(df["ROI"])
    avg_cpa = safe_mean(df["CPA"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Inversión total", currency(total_investment))
    c2.metric("Conversiones", f"{total_conversions:,.0f}".replace(",", "."))
    c3.metric("Ingresos", currency(total_revenue))
    c4.metric("ROI promedio", pct(avg_roi))
    c5.metric("CPA promedio", currency(avg_cpa))

    st.markdown("### Rendimiento por canal")

    channel_summary = df.groupby("canal").agg(
        inversion=("inversion", "sum"),
        impresiones=("impresiones", "sum"),
        clics=("clics", "sum"),
        leads=("leads", "sum"),
        conversiones=("conversiones", "sum"),
        ingresos=("ingresos", "sum"),
        CTR=("CTR", "mean"),
        CPC=("CPC", "mean"),
        CPA=("CPA", "mean"),
        ROI=("ROI", "mean")
    ).reset_index()

    channel_summary["CPA"] = channel_summary["CPA"].replace([np.inf, -np.inf], np.nan).fillna(0)

    col_a, col_b = st.columns(2)

    with col_a:
        fig = px.bar(
            channel_summary.sort_values("conversiones", ascending=False),
            x="canal",
            y="conversiones",
            text_auto=".0f",
            title="Conversiones por canal"
        )
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        fig = px.bar(
            channel_summary.sort_values("ROI", ascending=False),
            x="canal",
            y="ROI",
            text_auto=".2f",
            title="ROI promedio por canal"
        )
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        fig = px.scatter(
            channel_summary,
            x="inversion",
            y="conversiones",
            size="ingresos",
            color="canal",
            hover_data=["ROI", "CPA", "CTR"],
            title="Inversión vs conversiones"
        )
        fig.update_layout(height=430)
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        fig = px.treemap(
            channel_summary,
            path=["canal"],
            values="ingresos",
            color="ROI",
            title="Participación de ingresos por canal"
        )
        fig.update_layout(height=430)
        st.plotly_chart(fig, use_container_width=True)

    best_roi_channel = channel_summary.sort_values("ROI", ascending=False).iloc[0]
    best_conv_channel = channel_summary.sort_values("conversiones", ascending=False).iloc[0]

    st.markdown(f"""
    <div class="success-box">
    <b>Insight automático:</b> el canal con mayor ROI promedio es <b>{best_roi_channel['canal']}</b>,
    mientras que el canal con mayor número total de conversiones es <b>{best_conv_channel['canal']}</b>.
    Esto muestra que volumen y eficiencia no siempre significan lo mismo.
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------
# TAB 2: MODELO PREDICTIVO
# ------------------------------------------------------------
with tab2:
    st.subheader("🤖 Modelo predictivo de resultados")

    with st.spinner("Entrenando modelo predictivo..."):
        model, metrics, X_test, y_test, preds, features = train_model(df, target=target, model_name=model_name)

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{metrics['MAE']:,.2f}".replace(",", "."))
    c2.metric("RMSE", f"{metrics['RMSE']:,.2f}".replace(",", "."))
    c3.metric("R²", f"{metrics['R2']:.3f}")

    st.markdown("""
    <div class="warning-box">
    <b>Lectura crítica:</b> el modelo no pretende adivinar el futuro con certeza. Su valor es estimar escenarios
    y convertir patrones históricos en recomendaciones de inversión.
    </div>
    """, unsafe_allow_html=True)

    pred_df = pd.DataFrame({
        "Valor real": y_test,
        "Predicción": preds
    })

    fig = px.scatter(
        pred_df,
        x="Valor real",
        y="Predicción",
        title=f"Valores reales vs predicciones del modelo para {target}"
    )
    max_val = max(pred_df["Valor real"].max(), pred_df["Predicción"].max())
    fig.add_trace(go.Scatter(
        x=[0, max_val],
        y=[0, max_val],
        mode="lines",
        name="Predicción perfecta"
    ))
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Importancia de variables")

    try:
        sample_size = min(220, len(X_test))
        result = permutation_importance(
            model,
            X_test.sample(sample_size, random_state=42),
            y_test.loc[X_test.sample(sample_size, random_state=42).index],
            n_repeats=6,
            random_state=42
        )

        importance_df = pd.DataFrame({
            "variable": X_test.columns,
            "importancia": result.importances_mean
        }).sort_values("importancia", ascending=False)

        fig = px.bar(
            importance_df,
            x="importancia",
            y="variable",
            orientation="h",
            title="Importancia por permutación"
        )
        fig.update_layout(height=430, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info("No fue posible calcular importancia de variables para esta ejecución.")

# ------------------------------------------------------------
# TAB 3: SIMULADOR
# ------------------------------------------------------------
with tab3:
    st.subheader("🎛️ Simulador de escenarios")

    model, metrics, X_test, y_test, preds, features = train_model(df, target=target, model_name=model_name)

    channels = sorted(df["canal"].unique().tolist())
    objectives = sorted(df["objetivo"].unique().tolist())
    segments = sorted(df["segmento"].unique().tolist())
    devices = sorted(df["dispositivo"].unique().tolist())

    col1, col2, col3, col4 = st.columns(4)
    sim_channel = col1.selectbox("Canal", channels, index=0)
    sim_budget = col2.number_input("Inversión simulada", min_value=100_000, max_value=50_000_000, value=2_000_000, step=100_000)
    sim_objective = col3.selectbox("Objetivo", objectives, index=0)
    sim_segment = col4.selectbox("Segmento", segments, index=0)

    sim_device = st.selectbox("Dispositivo predominante", devices, index=0)

    sim_pred = estimate_channel_performance(
        df=df,
        model=model,
        budget=sim_budget,
        channel=sim_channel,
        objective=sim_objective,
        segment=sim_segment,
        device=sim_device
    )

    st.metric(
        f"{target.capitalize()} estimadas",
        f"{sim_pred:,.2f}".replace(",", ".")
    )

    st.markdown("### Curva de respuesta estimada por inversión")

    budgets = np.linspace(100_000, max(10_000_000, sim_budget * 2), 30)
    curve = []
    for b in budgets:
        p = estimate_channel_performance(
            df=df,
            model=model,
            budget=b,
            channel=sim_channel,
            objective=sim_objective,
            segment=sim_segment,
            device=sim_device
        )
        curve.append({"inversion": b, "prediccion": p})

    curve_df = pd.DataFrame(curve)

    fig = px.line(
        curve_df,
        x="inversion",
        y="prediccion",
        markers=True,
        title=f"Respuesta estimada del canal {sim_channel}"
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
    <b>Idea clave:</b> en campañas digitales, duplicar la inversión no siempre duplica las conversiones.
    Por eso la optimización debe considerar eficiencia, saturación y comportamiento histórico.
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------
# TAB 4: OPTIMIZACIÓN
# ------------------------------------------------------------
with tab4:
    st.subheader("🧠 Optimización inteligente del presupuesto")

    model, metrics, X_test, y_test, preds, features = train_model(df, target=target, model_name=model_name)

    channels = sorted(df["canal"].unique().tolist())
    objectives = sorted(df["objetivo"].unique().tolist())
    segments = sorted(df["segmento"].unique().tolist())
    devices = sorted(df["dispositivo"].unique().tolist())

    col1, col2, col3 = st.columns(3)
    total_budget = col1.number_input(
        "Presupuesto total disponible",
        min_value=1_000_000,
        max_value=200_000_000,
        value=10_000_000,
        step=500_000
    )

    min_pct = col2.slider(
        "Mínimo por canal",
        min_value=0.00,
        max_value=0.25,
        value=0.05,
        step=0.01
    )

    max_pct = col3.slider(
        "Máximo por canal",
        min_value=0.20,
        max_value=0.90,
        value=0.45,
        step=0.01
    )

    col4, col5, col6 = st.columns(3)
    opt_objective = col4.selectbox("Objetivo de campaña", objectives, index=0, key="opt_obj")
    opt_segment = col5.selectbox("Segmento objetivo", segments, index=0, key="opt_seg")
    opt_device = col6.selectbox("Dispositivo predominante", devices, index=0, key="opt_dev")

    iterations = st.slider(
        "Número de escenarios evaluados",
        min_value=1000,
        max_value=12000,
        value=4500,
        step=500
    )

    if st.button("🚀 Ejecutar optimización", use_container_width=True):
        try:
            with st.spinner("Evaluando miles de escenarios de asignación presupuestal..."):
                baseline = current_allocation_baseline(
                    df=df,
                    model=model,
                    total_budget=total_budget,
                    channels=channels,
                    objective=opt_objective,
                    segment=opt_segment,
                    device=opt_device
                )

                best, frontier = random_budget_optimizer(
                    df=df,
                    model=model,
                    total_budget=total_budget,
                    channels=channels,
                    min_pct=min_pct,
                    max_pct=max_pct,
                    objective=opt_objective,
                    segment=opt_segment,
                    device=opt_device,
                    iterations=iterations
                )

            base_total = baseline["conversiones_estimadas"].sum()
            opt_total = best["conversiones_estimadas"].sum()
            improvement = (opt_total - base_total) / max(base_total, 1)

            c1, c2, c3 = st.columns(3)
            c1.metric("Escenario base", f"{base_total:,.2f}".replace(",", "."))
            c2.metric("Escenario optimizado", f"{opt_total:,.2f}".replace(",", "."))
            c3.metric("Mejora estimada", pct(improvement))

            comparison = baseline.merge(best, on="canal", how="left")
            comparison["diferencia_presupuesto"] = comparison["presupuesto_optimizado"] - comparison["presupuesto_actual_estimado"]

            st.markdown("### Presupuesto actual estimado vs presupuesto optimizado")

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=comparison["canal"],
                y=comparison["presupuesto_actual_estimado"],
                name="Actual estimado"
            ))
            fig.add_trace(go.Bar(
                x=comparison["canal"],
                y=comparison["presupuesto_optimizado"],
                name="Optimizado"
            ))
            fig.update_layout(
                barmode="group",
                height=480,
                yaxis_title="Presupuesto",
                title="Comparación de asignación presupuestal"
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Recomendación final por canal")

            display = comparison.copy()
            display["presupuesto_actual_estimado"] = display["presupuesto_actual_estimado"].apply(currency)
            display["presupuesto_optimizado"] = display["presupuesto_optimizado"].apply(currency)
            display["diferencia_presupuesto"] = display["diferencia_presupuesto"].apply(currency)
            display["conversiones_estimadas_x"] = display["conversiones_estimadas_x"].round(2)
            display["conversiones_estimadas_y"] = display["conversiones_estimadas_y"].round(2)
            display = display.rename(columns={
                "conversiones_estimadas_x": "resultado_base_estimado",
                "conversiones_estimadas_y": "resultado_optimizado_estimado"
            })

            st.dataframe(display, use_container_width=True)

            st.markdown("### Frontera de mejores escenarios evaluados")

            if len(frontier) > 0:
                fig = px.histogram(
                    frontier,
                    x="conversiones_estimadas",
                    nbins=40,
                    title="Distribución de resultados en los mejores escenarios simulados"
                )
                fig.update_layout(height=420)
                st.plotly_chart(fig, use_container_width=True)

            st.markdown(f"""
            <div class="success-box">
            <b>Conclusión ejecutiva:</b> con el mismo presupuesto total de <b>{currency(total_budget)}</b>,
            el sistema estima una mejora aproximada de <b>{pct(improvement)}</b> al redistribuir la inversión.
            Esto no significa gastar más, sino invertir mejor.
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"No fue posible ejecutar la optimización: {e}")

# ------------------------------------------------------------
# TAB 5: DATOS
# ------------------------------------------------------------
with tab5:
    st.subheader("📁 Base de datos utilizada")

    st.dataframe(df, use_container_width=True)

    st.markdown("### Diccionario mínimo de datos")

    dictionary = pd.DataFrame({
        "Variable": [
            "canal", "inversion", "impresiones", "clics", "leads",
            "conversiones", "ingresos", "CTR", "CPC", "CPL", "CPA",
            "tasa_conversion", "ROI"
        ],
        "Descripción": [
            "Medio digital de la campaña",
            "Presupuesto invertido",
            "Número de visualizaciones del anuncio",
            "Número de clics obtenidos",
            "Usuarios interesados o prospectos",
            "Acciones finales logradas: ventas, matrículas o registros",
            "Valor económico generado",
            "Clics / impresiones",
            "Inversión / clics",
            "Inversión / leads",
            "Inversión / conversiones",
            "Conversiones / leads",
            "(Ingresos - inversión) / inversión"
        ]
    })

    st.dataframe(dictionary, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Descargar datos usados en la app",
        csv,
        "campanas_digitales.csv",
        "text/csv",
        use_container_width=True
    )

# ------------------------------------------------------------
# PIE
# ------------------------------------------------------------
st.markdown("---")
st.caption(
    "Prototipo. La aplicación demuestra cómo pasar de analítica descriptiva a analítica prescriptiva mediante machine learning y optimización."
)
