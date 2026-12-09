"""
App web: Clasificación de la calidad del aire por PM2.5 – Guadalajara
Trabajo Final Integral – Sistemas Inteligentes
Datos: INECC / datos.gob.mx (categoría Medio ambiente)
Ejecutar:  streamlit run app.py
"""
import datetime as dt
import json
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

CARPETA = Path(__file__).parent

st.set_page_config(page_title="Calidad del aire GDL", page_icon="🌫️", layout="wide")


# ---------------------------------------------------------------------------
# Carga del modelo (en caché para no recargarlo en cada clic)
# ---------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    modelo = joblib.load(CARPETA / "modelo.pkl")
    with open(CARPETA / "modelo_info.json", encoding="utf-8") as f:
        info = json.load(f)
    return modelo, info


modelo, info = cargar_modelo()

# Datos de cada clase (Índice AIRE Y SALUD, NOM-172-SEMARNAT-2023)
CLASES = {
    "Buena/Aceptable": {"rango": "0 a 25 µg/m³", "riesgo": "Bajo a moderado", "color": "#2ecc71", "emoji": "🟢"},
    "Mala": {"rango": "más de 25 a 79 µg/m³", "riesgo": "Alto", "color": "#e67e22", "emoji": "🟠"},
    "Muy mala o peor": {"rango": "más de 79 µg/m³", "riesgo": "Muy alto o extremo", "color": "#e74c3c", "emoji": "🔴"},
}
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


# ---------------------------------------------------------------------------
# Groq: detección dinámica del modelo activo
# ---------------------------------------------------------------------------
PREFERIDOS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
NO_CHAT = ("whisper", "tts", "guard", "orpheus", "playai", "compound", "prompt")


def leer_secreto(nombre, defecto=None):
    try:
        return st.secrets[nombre]
    except Exception:
        return os.environ.get(nombre, defecto)


@st.cache_data(ttl=3600, show_spinner=False)
def detectar_modelo_activo(api_key):
    """Consulta la lista de modelos activos en Groq y elige uno de chat disponible."""
    from groq import Groq

    lista = Groq(api_key=api_key).models.list().data
    activos = [m.id for m in lista if getattr(m, "active", True)]
    elegido_por_usuario = leer_secreto("GROQ_MODEL")
    if elegido_por_usuario in activos:
        return elegido_por_usuario
    for nombre in PREFERIDOS:
        if nombre in activos:
            return nombre
    de_chat = [m for m in activos if not any(p in m.lower() for p in NO_CHAT)]
    if not de_chat:
        raise RuntimeError("No hay modelos de chat activos en tu cuenta de Groq.")
    return de_chat[0]


SISTEMA = (
    "Eres un asesor en salud ambiental y políticas públicas para la Zona Metropolitana de Guadalajara. "
    "Respondes en español de México, claro y directo, con viñetas cortas. Te basas en el Índice AIRE Y SALUD "
    "(NOM-172-SEMARNAT-2023). Usa solo los datos que te dan, no inventes cifras. "
    "Aclara brevemente que el resultado es una predicción de un modelo de aprendizaje automático, no una medición oficial."
)


def preguntar_groq(mensajes):
    from groq import Groq

    api_key = leer_secreto("GROQ_API_KEY")
    modelo_groq = detectar_modelo_activo(api_key)
    respuesta = Groq(api_key=api_key).chat.completions.create(
        model=modelo_groq,
        messages=[{"role": "system", "content": SISTEMA}] + mensajes,
        temperature=0.4,
        max_tokens=900,
    )
    return respuesta.choices[0].message.content, modelo_groq


# ---------------------------------------------------------------------------
# Encabezado y tarjetas del modelo
# ---------------------------------------------------------------------------
st.title("🌫️ Calidad del aire por PM2.5 – Zona Metropolitana de Guadalajara")
st.caption(
    "Clasificador Random Forest entrenado con datos abiertos del INECC (datos.gob.mx, categoría Medio ambiente). "
    "Predice la categoría de calidad del aire por partículas finas PM2.5 en estaciones donde no se mide o el sensor falla."
)

met = info["metricas_prueba"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Accuracy del modelo", f"{met['accuracy']:.1%}", help="Datos de prueba (20 %).")
k2.metric("F1 macro", f"{met['f1_macro']:.3f}")
k3.metric("Horas de entrenamiento", f"{info['registros_entrenamiento']:,}")
k4.metric("Estaciones", len(info["estaciones"]))

tab_pred, tab_modelo = st.tabs(["🔮 Predicción y recomendaciones", "📊 Sobre el modelo"])

# ---------------------------------------------------------------------------
# Pestaña 1: predicción
# ---------------------------------------------------------------------------
with tab_pred:
    col_in, col_out = st.columns([1, 1.4], gap="large")

    with col_in:
        st.subheader("Datos de entrada")
        estacion = st.selectbox("Estación de monitoreo", info["estaciones"])
        medianas = info["medianas_por_estacion"][estacion]

        c1, c2 = st.columns(2)
        fecha = c1.date_input("Fecha", value=dt.date(2022, 12, 15))
        hora = c2.slider("Hora del día", 0, 23, 9)

        pm10 = st.slider("PM10 (µg/m³)", 0.0, 300.0, float(medianas["PM10"]), 1.0,
                         help="Partículas menores a 10 micras medidas en esa hora.")
        o3 = st.slider("Ozono O3 (ppm)", 0.0, 0.150, float(medianas["O3"]), 0.001, format="%.3f",
                       help="Concentración de ozono medida en esa hora.")
        predecir = st.button("Predecir calidad del aire", type="primary", use_container_width=True)

        st.markdown("**PM2.5 promedio por hora del día (2022)**")
        perfil = pd.DataFrame({"hora": range(24), "PM2.5 promedio (µg/m³)": info["pm25_promedio_por_hora"]})
        st.line_chart(perfil, x="hora", y="PM2.5 promedio (µg/m³)", height=180)
        st.caption(f"A las {hora}:00 el PM2.5 promedio histórico fue de "
                   f"{info['pm25_promedio_por_hora'][hora]:.0f} µg/m³.")

    if predecir:
        entrada = pd.DataFrame([{
            "nombre_estacion": estacion, "hora": hora, "dia_semana": fecha.weekday(),
            "mes": fecha.month, "PM10": pm10, "O3": o3,
        }])
        clase = modelo.predict(entrada)[0]
        proba = {c: float(p) for c, p in zip(modelo.classes_, modelo.predict_proba(entrada)[0])}
        st.session_state.resultado = {
            "estacion": estacion, "fecha": fecha.isoformat(), "dia": DIAS[fecha.weekday()], "hora": hora,
            "pm10": pm10, "o3": o3, "clase": clase, "proba": proba,
        }
        st.session_state.chat = []  # nueva predicción = nueva conversación con la IA

    with col_out:
        st.subheader("Resultado")
        r = st.session_state.get("resultado")
        if not r:
            st.info("Ajusta los datos y presiona **Predecir calidad del aire**.")
        else:
            datos_clase = CLASES[r["clase"]]
            st.markdown(
                f"""<div style="background:{datos_clase['color']};padding:20px;border-radius:14px;color:#111;">
                <div style="font-size:15px;">Calidad del aire predicha por PM2.5</div>
                <div style="font-size:40px;font-weight:700;line-height:1.15;">{datos_clase['emoji']} {r['clase']}</div>
                <div style="font-size:16px;margin-top:4px;">Rango: {datos_clase['rango']} · Riesgo para la salud:
                <b>{datos_clase['riesgo']}</b></div></div>""",
                unsafe_allow_html=True,
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Confianza del modelo", f"{r['proba'][r['clase']]:.0%}")
            m2.metric("Prob. de aire Mala o peor", f"{r['proba']['Mala'] + r['proba']['Muy mala o peor']:.0%}")
            m3.metric("Estación", r["estacion"])

            st.markdown("**Probabilidad de cada categoría** (`predict_proba`)")
            df_proba = pd.DataFrame({"Categoría": list(CLASES), "Probabilidad": [r["proba"][c] for c in CLASES]})
            st.bar_chart(df_proba, x="Categoría", y="Probabilidad", horizontal=True, sort=False,
                         color="#e67e22", height=170)

            # ---------------- Groq ----------------
            st.markdown("#### 🤖 Recomendaciones de la IA (Groq)")
            if not leer_secreto("GROQ_API_KEY"):
                st.warning("Falta la API key de Groq. Agrégala en `.streamlit/secrets.toml` como "
                           "`GROQ_API_KEY = \"...\"` (o en los *Secrets* de Streamlit Cloud).")
            else:
                probas_txt = ", ".join(f"{c}: {p:.0%}" for c, p in r["proba"].items())
                contexto = (
                    f"Estación {r['estacion']} (Zona Metropolitana de Guadalajara), {r['dia']} {r['fecha']}, "
                    f"{r['hora']}:00 h. Entradas: PM10 = {r['pm10']:.0f} µg/m³, ozono = {r['o3']:.3f} ppm. "
                    f"Predicción del modelo para PM2.5: '{r['clase']}' ({datos_clase['rango']}, riesgo "
                    f"{datos_clase['riesgo']}). Probabilidades: {probas_txt}. Accuracy del modelo: {met['accuracy']:.0%}."
                )
                if not st.session_state.get("chat"):
                    pedido = contexto + (
                        "\n\nCon base en esto, da:\n"
                        "1) Qué significa el resultado (2 líneas).\n"
                        "2) Recomendaciones para la población general y para grupos sensibles "
                        "(niños, adultos mayores, personas con asma o enfermedades del corazón).\n"
                        "3) Recomendaciones estratégicas para autoridades, escuelas y empresas de la zona "
                        "(acciones concretas para reducir la exposición y las emisiones).\n"
                        "4) Impacto social: a quién afecta más y por qué importa."
                    )
                    try:
                        with st.spinner("Consultando a la IA de Groq..."):
                            texto, modelo_groq = preguntar_groq([{"role": "user", "content": pedido}])
                        st.session_state.chat = [
                            {"role": "user", "content": pedido, "oculto": True},
                            {"role": "assistant", "content": texto},
                        ]
                        st.session_state.modelo_groq = modelo_groq
                    except Exception as e:
                        st.error(f"No se pudo consultar Groq: {e}")

                for msg in st.session_state.get("chat", []):
                    if not msg.get("oculto"):
                        with st.chat_message(msg["role"]):
                            st.markdown(msg["content"])
                if st.session_state.get("modelo_groq"):
                    st.caption(f"Modelo de Groq detectado y usado: `{st.session_state.modelo_groq}`")

                pregunta = st.chat_input("Pregúntale algo a la IA sobre este resultado…")
                if pregunta and st.session_state.get("chat"):
                    st.session_state.chat.append({"role": "user", "content": pregunta})
                    try:
                        historial = [{"role": x["role"], "content": x["content"]} for x in st.session_state.chat]
                        texto, _ = preguntar_groq(historial)
                    except Exception as e:
                        texto = f"Error al consultar Groq: {e}"
                    st.session_state.chat.append({"role": "assistant", "content": texto})
                    st.rerun()

# ---------------------------------------------------------------------------
# Pestaña 2: sobre el modelo
# ---------------------------------------------------------------------------
with tab_modelo:
    st.markdown(
        """
- **Datos:** concentraciones horarias validadas de 2022, red de monitoreo de Guadalajara (INECC, datos.gob.mx).
- **Variables de entrada (X):** estación, hora, día de la semana, mes, PM10 y ozono (O3).
- **Variable de salida (y):** categoría de calidad del aire por PM2.5 (Buena/Aceptable, Mala, Muy mala o peor).
- **Modelo:** Random Forest (150 árboles) en un Pipeline de scikit-learn con One-Hot Encoding para la estación.
- **Evaluación:** 80 % entrenamiento / 20 % prueba (estratificado).
"""
    )
    a, b = st.columns(2)
    with a:
        st.markdown("**Accuracy por modelo comparado**")
        comp = pd.DataFrame({"Modelo": list(info["comparacion_modelos"]),
                             "Accuracy": list(info["comparacion_modelos"].values())})
        st.bar_chart(comp, x="Modelo", y="Accuracy", horizontal=True, sort="-Accuracy", height=260)
    with b:
        st.markdown("**Importancia de las variables**")
        imp = pd.Series(info["importancias"]).head(8).rename_axis("Variable").reset_index(name="Importancia")
        st.bar_chart(imp, x="Variable", y="Importancia", horizontal=True, sort="-Importancia", height=260)

    st.markdown("**Categorías usadas (Índice AIRE Y SALUD, NOM-172-SEMARNAT-2023)**")
    st.table(pd.DataFrame(
        [(f"{v['emoji']} {k}", v["rango"], v["riesgo"], f"{info['distribucion_clases'][k]:.0%}")
         for k, v in CLASES.items()],
        columns=["Categoría", "PM2.5", "Riesgo", "% de horas en 2022"],
    ))
    st.caption(
        f"Prueba más exigente (entrenar ene–sep, probar oct–dic): accuracy de {met['accuracy_temporal']:.0%}. "
        f"Fuente: {info['fuente']}"
    )
