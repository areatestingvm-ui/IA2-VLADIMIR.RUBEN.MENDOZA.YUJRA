import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ============================================================
# CONFIGURACIÓN DE LA PÁGINA
# ============================================================
st.set_page_config(page_title="Predicción de Rendimiento", layout="wide")

# ============================================================
# DISEÑO INSTITUCIONAL (AZUL Y BLANCO DE ALTO CONTRASTE)
# ============================================================
st.markdown("""
    <style>
    /* 1. Fondo principal Azul Marino Profundo */
    .stApp { 
        background-color: #0b1a30 !important; 
    }
    
    /* 2. Panel Lateral un poco más oscuro */
    [data-testid="stSidebar"] {
        background-color: #081221 !important;
        border-right: 1px solid #1a3b5c;
        min-width: 260px !important;
        max-width: 260px !important;
    }
    
    /* 3. Letras Blancas y Celestes para los títulos y textos */
    h1, h2, h3, h4, p, span, div, label {
        color: #ffffff !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* 4. Letras celestes para los subtítulos para dar un toque formal */
    h2, h3 { color: #8bb4e5 !important; }

    /* 5. Estilo de las cajas de entrada de texto (Fondo blanco, letra oscura) */
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #0b1a30 !important;
        border-radius: 6px;
        border: 1px solid #8bb4e5;
    }
    input, select {
        color: #0b1a30 !important;
        font-weight: 600 !important;
    }
    
    /* 6. Botón principal en azul claro brillante */
    .stButton>button { 
        background-color: #1f73b8 !important; 
        color: #ffffff !important; 
        border-radius: 6px; 
        font-weight: bold;
        padding: 12px 24px;
        border: none;
        width: 100%;
        transition: 0.3s;
    }
    .stButton>button:hover { 
        background-color: #2a8de6 !important; 
    }

    /* 7. Estilo del panel de información del Sidebar */
    .stAlert {
        background-color: #112847 !important;
        color: #ffffff !important;
        border: 1px solid #1f73b8;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# FUNCIÓN PARA CARGAR EL MODELO
# ============================================================
@st.cache_resource
def cargar_modelo():
    modelo = joblib.load('r_modelo_final.joblib')
    columnas = pd.read_csv('r_train.csv').drop(columns=['Rendimiento']).columns.tolist()
    return modelo, columnas

try:
    modelo, columnas = cargar_modelo()
except Exception as e:
    st.error(f"Error crítico al cargar el modelo: {e}")
    st.stop()

# ============================================================
# PANEL LATERAL (SIDEBAR)
# ============================================================
with st.sidebar:
    st.markdown("<h1 style='color: #8bb4e5 !important;'>Panel de Control</h1>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Métricas del Modelo:**")
    st.info(
        "**Algoritmo:** XGBoost\n\n"
        "**Exactitud (AUC):** 97.96%\n\n"
        "**Sensibilidad (Recall):** 97.72%"
    )
    st.markdown("---")
    st.markdown("**Desarrollado por:**")
    st.markdown("Vladimir Ruben Mendoza Yujra")
    st.caption("Inteligencia Artificial II - 2026")

# ============================================================
# CUERPO PRINCIPAL
# ============================================================
st.title("Sistema de Predicción de Rendimiento Académico")
st.markdown("""
Esta herramienta utiliza **Inteligencia Artificial** para estimar la probabilidad de que un estudiante 
apruebe el semestre, basándose en su rendimiento temprano y situación socioeconómica.
""")
st.divider()

# Formulario de entrada
col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("Datos Académicos (1er Semestre)")
    aprobadas_1 = st.number_input("Materias aprobadas en el 1er semestre", min_value=0, max_value=20, value=5)
    nota_1 = st.number_input("Nota promedio del 1er semestre (0 a 20)", min_value=0.0, max_value=20.0, value=12.0, step=0.5)

with col2:
    st.subheader("Contexto Socioeconómico")
    matricula = st.selectbox("¿Matrícula al día?", ["Sí", "No"])
    deuda = st.selectbox("¿Tiene deudas con la universidad?", ["No", "Sí"])
    beca = st.selectbox("¿Es beneficiario de una beca?", ["No", "Sí"])
    edad = st.number_input("Edad al momento de inscribirse", min_value=17, max_value=70, value=20)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("EVALUAR RENDIMIENTO ACADÉMICO"):
    
    # Rellenar las variables base del dataset
    datos_estudiante = {
        'Marital status': 1, 'Application mode': 1, 'Application order': 1, 'Course': 9500,
        'Daytime/evening attendance': 1, 'Previous qualification': 1,
        'Previous qualification (grade)': 120.0, 'Nacionality': 1,
        "Mother's qualification": 1, "Father's qualification": 1,
        "Mother's occupation": 1, "Father's occupation": 1, 'Admission grade': 120.0,
        'Displaced': 0, 'Educational special needs': 0,
        'Debtor': 1 if deuda == "Sí" else 0,
        'Tuition fees up to date': 1 if matricula == "Sí" else 0,
        'Gender': 0, 'Scholarship holder': 1 if beca == "Sí" else 0,
        'Age at enrollment': edad, 'International': 0,
        'Curricular units 1st sem (credited)': 0, 'Curricular units 1st sem (enrolled)': 6,
        'Curricular units 1st sem (evaluations)': 6, 'Curricular units 1st sem (approved)': aprobadas_1,
        'Curricular units 1st sem (grade)': nota_1, 'Curricular units 1st sem (without evaluations)': 0,
        'Unemployment rate': 10.0, 'Inflation rate': 1.0, 'GDP': 1.0
    }

    df_estudiante = pd.DataFrame([datos_estudiante])[columnas]
    prob = modelo.predict_proba(df_estudiante)[0, 1]

    st.divider()
    st.subheader("Resultado de la Evaluación")

    res_col1, res_col2 = st.columns([1, 1], gap="large")

    with res_col1:
        # Gráfico de velocímetro adaptado al modo oscuro
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prob * 100,
            number = {'suffix': "%", 'font': {'color': '#ffffff', 'size': 40}},
            title = {'text': "Probabilidad de Aprobación", 'font': {'size': 18, 'color': '#8bb4e5'}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#ffffff"},
                'bar': {'color': "#1f73b8"},
                'bgcolor': "#112847",
                'borderwidth': 2,
                'bordercolor': "#1f73b8",
                'steps': [
                    {'range': [0, 50], 'color': '#4a1515'},   # Rojo oscuro
                    {'range': [50, 100], 'color': '#144a25'}  # Verde oscuro
                ]
            }
        ))
        fig_gauge.update_layout(
            height=300, 
            margin=dict(l=20, r=20, t=50, b=20), 
            paper_bgcolor='rgba(0,0,0,0)', 
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with res_col2:
        # Tarjetas de alerta personalizadas
        if prob >= 0.5:
            st.markdown(f"""
            <div style="background-color: #144a25; border-left: 5px solid #2ecc71; padding: 20px; border-radius: 5px;">
                <h3 style="color: #2ecc71 !important; margin-top: 0;">RENDIMIENTO ADECUADO</h3>
                <p style="color: #ffffff; font-size: 16px;"><strong>Probabilidad:</strong> {prob:.2%}</p>
                <p style="color: #ffffff;">El estudiante presenta un perfil académico favorable. Se recomienda mantener el plan de estudios regular.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background-color: #4a1515; border-left: 5px solid #e74c3c; padding: 20px; border-radius: 5px;">
                <h3 style="color: #e74c3c !important; margin-top: 0;">ALERTA: RIESGO DE REPROBACIÓN</h3>
                <p style="color: #ffffff; font-size: 16px;"><strong>Probabilidad:</strong> {prob:.2%}</p>
                <p style="color: #ffffff;">El estudiante requiere atención inmediata. Se recomienda derivar a tutoría o reforzamiento académico.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Variables con mayor impacto (SHAP):**")
        
        # Gráfico de barras SHAP adaptado al modo oscuro
        variables = ['Materias aprobadas (1er sem)', 'Nota promedio (1er sem)', 'Matrícula al día', 'Edad', 'Nota de admisión']
        importancias = [1.0, 0.85, 0.40, 0.25, 0.15]
        
        fig_bar = go.Figure(go.Bar(
            x=importancias, y=variables, orientation='h', 
            marker_color='#1f73b8',
            text=[f"{x:.2f}" for x in importancias], textposition='inside', textfont_color='white'
        ))
        fig_bar.update_layout(
            xaxis_title="Nivel de importancia",
            yaxis=dict(autorange="reversed", tickfont=dict(color='#ffffff')),
            xaxis=dict(tickfont=dict(color='#ffffff')),
            height=250, margin=dict(l=20, r=20, t=10, b=20),
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_bar, use_container_width=True)
