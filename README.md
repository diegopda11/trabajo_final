# Calidad del aire por PM2.5 – Guadalajara 🌫️

**Trabajo Final Integral – Sistemas Inteligentes**
Soluciones predictivas con datos abiertos (datos.gob.mx) + IA
Categoría: **Medio ambiente**

## ¿Qué hace?
Clasifica la **calidad del aire por partículas finas PM2.5** (Buena/Aceptable · Mala · Muy mala o peor, según el Índice AIRE Y SALUD,
NOM-172-SEMARNAT-2023) en una estación de monitoreo de la Zona Metropolitana de Guadalajara, a partir del **PM10**, el **ozono (O3)**,
la **estación**, la **hora**, el **día de la semana** y el **mes**.

**Problema real:** no todas las estaciones miden PM2.5 y los sensores fallan; el modelo permite alertar sobre el riesgo aun sin medición.
La app muestra la categoría con sus probabilidades (`predict_proba`) y una IA (**Groq**, con detección automática del modelo activo)
genera recomendaciones de salud, estratégicas y de impacto social.

## Datos
- **Base de datos:** Concentraciones validadas de calidad del aire por entidad federativa – INECC
- **Archivo:** `data/jalisco_9.csv` (mediciones horarias de 2022, 9 estaciones)
- **Enlace:** https://www.datos.gob.mx/dataset/concentraciones_validadas_calidad_aire_entidad_federativa

## Modelo
| | |
|---|---|
| Entradas (X) | estación, hora, día de la semana, mes, PM10, O3 |
| Salida (y) | Categoría de calidad del aire por PM2.5 (3 clases) |
| Algoritmo | Random Forest (scikit-learn), comparado con regresión logística y árbol de decisión |
| Registros | 17,610 horas con datos completos |
| Resultado (prueba 80/20) | **Accuracy 88.1 %** · F1 macro 0.863 |

## Estructura
```
trabajo final/
├── data/jalisco_9.csv              ← datos originales
├── 01_exploracion_y_modelo.ipynb   ← exploración, limpieza, gráficas y entrenamiento
├── figuras/                        ← gráficas para la exposición
├── modelo.pkl                      ← modelo entrenado
├── modelo_info.json                ← métricas y datos que usa la app
├── app.py                          ← app web (Streamlit + Groq)
├── requirements.txt
└── .streamlit/secrets.toml.example ← plantilla para la API key
```

## Cómo correrlo en tu computadora
Necesitas **Python 3.12** (o 3.11+).

```bash
cd "ruta/a/trabajo final"
python3 -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. **API key de Groq:** créala gratis en https://console.groq.com/keys
   Copia `.streamlit/secrets.toml.example` como `.streamlit/secrets.toml` y pega tu key.
2. **Correr la app:**
   ```bash
   streamlit run app.py
   ```
3. (Opcional) **Volver a entrenar:** abre `01_exploracion_y_modelo.ipynb` en VS Code o Jupyter y ejecuta todas las celdas.
   Esto regenera `modelo.pkl`, `modelo_info.json` y las gráficas.

## Publicarlo en internet (Streamlit Community Cloud)
1. Sube esta carpeta a un repositorio de **GitHub** (sin `secrets.toml`; el `.gitignore` ya lo excluye).
2. Entra a https://share.streamlit.io → **Create app** → elige el repositorio y `app.py`.
3. En **Advanced settings** elige Python 3.12 y en **Secrets** pega:
   ```
   GROQ_API_KEY = "tu_api_key"
   ```
4. **Deploy.** Obtendrás un enlace público para la exposición.

## Guion de la exposición (4 min)
1. **Categoría y dataset (40 s):** Medio ambiente → *Concentraciones validadas de calidad del aire* (INECC), Jalisco 2022.
   Problema: las PM2.5 son el contaminante más dañino y no todas las estaciones las miden.
2. **Variables y precisión (60 s):** X = estación, hora, día, mes, PM10, O3 · y = categoría de PM2.5.
   Limpieza con pandas (formato largo → ancho, lat/long corregidas, validaciones). Random Forest: **accuracy 88.1 %**
   (vs. 81.9 % regresión logística y 85.4 % árbol de decisión).
3. **Propuesta generada por Groq (40 s):** la IA traduce la predicción en recomendaciones para la población, grupos sensibles
   y autoridades/escuelas/empresas; el modelo de Groq se detecta automáticamente.
4. **Demo en vivo (100 s):** mostrar un caso con PM10 bajo (🟢) y otro con PM10 alto a las 9:00 en diciembre (🔴/🟠),
   las probabilidades y una pregunta a la IA.
