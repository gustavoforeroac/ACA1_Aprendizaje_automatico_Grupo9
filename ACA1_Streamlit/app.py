"""ACA 1 - Simulador de valor de factura Online Retail II.
Colocar este archivo junto a requirements.txt y la carpeta modelos/.
Ejecutar: streamlit run app.py
"""
from pathlib import Path
import json
import sys
from datetime import date
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
DIR = BASE / 'modelos'
FILES = {
    'Regresión Lineal': 'regresion_lineal.joblib',
    'Árbol de Decisión': 'arbol_decision.joblib',
    'Random Forest': 'random_forest.joblib',
    'Red Neuronal MLP': 'red_neuronal_mlp.joblib',
}
EXPECTED = ['Country', 'TotalQuantity', 'NumberOfLines', 'UniqueProducts',
            'MeanUnitPrice', 'MaxUnitPrice', 'Year', 'Month', 'DayOfWeek', 'Hour', 'IsWeekend']

st.set_page_config(page_title='ACA 1 | Online Retail II', page_icon='📊', layout='wide')
st.title('ACA 1 | Estimación del valor de facturas')
st.caption('Online Retail II · Regresión Lineal · Árbol de Decisión · Random Forest · Red Neuronal MLP')
st.info('Este simulador estima el importe de una factura a partir de sus características conocidas. No pronostica ventas futuras ni sustituye el cálculo contable Quantity × Price.')

if not DIR.is_dir():
    st.error('No se encuentra la carpeta modelos/ junto a app.py.')
    st.stop()

metadata_path = DIR / 'informacion_modelos.json'
if not metadata_path.exists():
    st.error('Falta modelos/informacion_modelos.json.')
    st.stop()
try:
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
except (ValueError, OSError) as exc:
    st.error(f'No se pudo leer el archivo JSON: {exc}')
    st.stop()

features = metadata.get('variables_predictoras', [])
if set(features) != set(EXPECTED) or len(features) != len(EXPECTED):
    st.error('Las variables del JSON no coinciden con las 11 variables esperadas. Verifica el modelo y el archivo de metadatos.')
    st.stop()

@st.cache_resource(show_spinner='Cargando modelos entrenados...')
def load_models():
    # Cargar exclusivamente archivos joblib propios y de confianza.
    return {name: joblib.load(DIR / filename) for name, filename in FILES.items()}

missing = [name for name in FILES.values() if not (DIR / name).is_file()]
if missing:
    st.error('Faltan archivos de modelos: ' + ', '.join(missing))
    st.stop()

try:
    models = load_models()
except Exception as exc:
    st.error(f'No fue posible cargar los modelos: {exc}')
    st.info('Comprueba que los modelos fueron exportados con versiones compatibles de Python y scikit-learn.')
    st.stop()

page_sim, page_metrics, page_about = st.tabs(['Simulador', 'Comparación de modelos', 'Metodología'])
with page_sim:
    st.subheader('Características de la factura')
    st.caption('Los valores de ejemplo son ilustrativos y no representan una factura real.')
    with st.form('simulador'):
        col1, col2 = st.columns(2)
        with col1:
            selected = st.selectbox('Modelo a destacar', list(FILES), index=2)
            country = st.text_input('País (como aparece en el dataset)', 'United Kingdom').strip()
            qty = st.number_input('Cantidad total de unidades', min_value=1, max_value=1000000, value=20, step=1)
            lines = st.number_input('Número de líneas de factura', min_value=1, max_value=100000, value=4, step=1)
            products = st.number_input('Número de productos distintos', min_value=1, max_value=100000, value=4, step=1)
        with col2:
            mean_price = st.number_input('Precio unitario promedio', min_value=0.01, max_value=1000000.0, value=5.0, step=0.5)
            max_price = st.number_input('Precio unitario máximo', min_value=0.01, max_value=1000000.0, value=10.0, step=0.5)
            invoice_date = st.date_input('Fecha de factura', value=date(2011, 6, 15), min_value=date(2009, 12, 1), max_value=date(2011, 12, 9))
            hour = st.slider('Hora de factura (0 a 23)', 0, 23, 12)
        submitted = st.form_submit_button('Calcular estimaciones', type='primary')

    if submitted:
        issues = []
        if not country:
            issues.append('Indica un país.')
        if products > lines:
            issues.append('Los productos distintos no pueden superar el número de líneas.')
        if qty < lines:
            issues.append('La cantidad total de unidades debe ser al menos el número de líneas.')
        if max_price < mean_price:
            issues.append('El precio máximo no puede ser menor que el promedio.')
        if issues:
            for issue in issues:
                st.error(issue)
        else:
            row = {
                'Country': country, 'TotalQuantity': int(qty),
                'NumberOfLines': int(lines), 'UniqueProducts': int(products),
                'MeanUnitPrice': float(mean_price), 'MaxUnitPrice': float(max_price),
                'Year': invoice_date.year, 'Month': invoice_date.month,
                'DayOfWeek': invoice_date.weekday(), 'Hour': int(hour),
                'IsWeekend': int(invoice_date.weekday() >= 5),
            }
            data = pd.DataFrame([row], columns=features)
            try:
                estimates = {name: float(model.predict(data)[0]) for name, model in models.items()}
            except Exception as exc:
                st.error(f'Error durante la predicción: {exc}')
            else:
                value = estimates[selected]
                st.metric(f'Estimación · {selected}', f'{value:,.2f}')
                if value < 0:
                    st.warning('El modelo produjo una estimación negativa; no debe interpretarse como una factura válida.')
                st.dataframe(pd.DataFrame({'Modelo': list(estimates), 'Valor estimado': list(estimates.values())}), hide_index=True, use_container_width=True)
                st.caption('Los modelos se entrenaron con datos históricos de 2009 a 2011. Valores fuera de ese dominio pueden producir predicciones poco fiables.')

with page_metrics:
    st.subheader('Resultados de evaluación sobre el conjunto de prueba')
    metrics_file = DIR / 'resultados_modelos.csv'
    if not metrics_file.is_file():
        st.warning('No se encuentra modelos/resultados_modelos.csv.')
    else:
        try:
            metrics = pd.read_csv(metrics_file)
            required = {'Modelo', 'MAE', 'RMSE', 'R2'}
            if not required.issubset(metrics.columns):
                st.error('El CSV de resultados debe contener Modelo, MAE, RMSE y R2.')
            else:
                st.dataframe(metrics[['Modelo', 'MAE', 'RMSE', 'R2']].round(3), hide_index=True, use_container_width=True)
                for metric in ('MAE', 'RMSE', 'R2'):
                    st.markdown(f'**{metric}**')
                    st.bar_chart(metrics.set_index('Modelo')[[metric]])
                st.caption('MAE y RMSE: menor es mejor. R²: mayor es mejor. Estos resultados proceden del CSV exportado, no se recalculan en la aplicación.')
        except Exception as exc:
            st.error(f'No se pudo leer el CSV de métricas: {exc}')

with page_about:
    st.subheader('Metodología y límites')
    st.write('Los cuatro pipelines incluyen el preprocesamiento y el estimador entrenado. La aplicación únicamente realiza inferencia.')
    st.write('**Variables de entrada:** ' + ', '.join(features))
    st.write('**Versión de scikit-learn al exportar:** ' + str(metadata.get('version_sklearn', 'No registrada')))
    st.write('**Versión de pandas al exportar:** ' + str(metadata.get('version_pandas', 'No registrada')))
    st.warning('Cargar archivos .joblib de origen desconocido puede ejecutar código arbitrario. Usa únicamente tus propios modelos exportados desde Colab.')
