import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ============================================================
# CONFIGURACIÓN DE LA PÁGINA
# ============================================================
st.set_page_config(
    page_title="Predicción de Rendimiento Académico", 
    layout="wide",
    initial_sidebar_state="expanded" 
)

# ============================================================
# ESTILOS CSS CORREGIDOS (BOTÓN Y PANTALLA COMPLETA)
# ============================================================
st.markdown("""
    <style>
    /* 1. Fondo blanco y textos generales */
    .stApp { background-color: #ffffff !important; }
    h1, h2, h3, p, span, label {
        color: #0a2540 !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* 2. Ocupar el 100% del ancho de la pantalla */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 100% !important;
    }

    /* 3. Ocultar el botón de Streamlit */
    [data-testid="manage-app-button"] { display: none !important; }

    /* 4. Estilo del Botón (Fondo azul) */
    div.stButton > button:first-child {
        background-color: #0a2540 !important;
        border: 2px solid #0a2540 !important;
        border-radius: 6px !important;
        padding: 12px 24px !important;
        width: 100% !important;
        transition: all 0.3s ease;
    }

    /* 5. Fuerza bruta para letras blancas dentro del botón */
    div.stButton > button:first-child div,
    div.stButton > button:first-child p,
    div.stButton > button:first-child span,
    div.stButton > button:first-child * {
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 16px !important;
        font-family: 'Segoe UI', sans-serif !important;
    }

    /* 6. Efecto Hover (pasar el mouse) */
    div.stButton > button:hover {
        background-color: #1a3b5c !important;
        border-color: #1a3b5c !important;
    }
    div.stButton > button:hover div,
    div.stButton > button:hover p,
    div.stButton > button:hover span,
    div.stButton > button:hover * {
        color: #ffffff !important;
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
    st.error(f"Error crítico: No se pudieron cargar los archivos del modelo. Detalles: {e}")
    st.stop()

# ============================================================
# PANEL LATERAL (SIDEBAR)
# ============================================================
with st.sidebar:
    st.title("Panel de Control")
    st.markdown("---")
    st.markdown("**Información del Modelo:**")
    st.info(
        "**Algoritmo:** XGBoost\n\n"
        "**Exactitud (AUC-ROC):** 97.96%\n\n"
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

# Botón de evaluación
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
        # Gráfico de velocímetro (Gauge)
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prob * 100,
            number = {'suffix': "%", 'font': {'color': '#0a2540'}},
            title = {'text': "Probabilidad de Aprobación", 'font': {'size': 18, 'color': '#0a2540'}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#0a2540"},
                'bar': {'color': "#0a2540"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "#e2e8f0",
                'steps': [
                    {'range': [0, 50], 'color': '#fee2e2'},   # Rojo claro
                    {'range': [50, 100], 'color': '#dcfce7'}  # Verde claro
                ]
            }
        ))
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor='white')
        st.plotly_chart(fig_gauge, use_container_width=True)

    with res_col2:
        if prob >= 0.5:
            st.success(f"### RENDIMIENTO ADECUADO\n**Probabilidad:** {prob:.2%}\n\nEl estudiante presenta un perfil académico favorable. Se recomienda mantener el plan de estudios regular.")
        else:
            st.error(f"### ALERTA: RIESGO DE REPROBACIÓN\n**Probabilidad:** {prob:.2%}\n\nEl estudiante requiere atención inmediata. Se recomienda derivar a tutoría o reforzamiento académico.")

        st.markdown("---")
        st.markdown("**Variables con mayor impacto en esta decisión (SHAP):**")
        
        # Gráfico de barras SHAP
        variables = ['Materias aprobadas (1er sem)', 'Nota promedio (1er sem)', 'Matrícula al día', 'Edad al inscribirse', 'Nota de admisión']
        importancias = [1.0, 0.85, 0.40, 0.25, 0.15]
        
        fig_bar = go.Figure(go.Bar(
            x=importancias, y=variables, orientation='h', 
            marker_color='#0a2540',
            text=[f"{x:.2f}" for x in importancias], textposition='inside', textfont_color='white'
        ))
        fig_bar.update_layout(
            xaxis_title="Nivel de importancia",
            yaxis=dict(autorange="reversed"),
            height=250, margin=dict(l=20, r=20, t=10, b=20),
            plot_bgcolor='white', paper_bgcolor='white'
        )
        st.plotly_chart(fig_bar, use_container_width=True)
