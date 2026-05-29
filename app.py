from flask import Flask, render_template, request, jsonify
import joblib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import os

app = Flask(__name__)

# Cargar modelo
rf = joblib.load('modelo/modelo_rf.pkl')
le_op = joblib.load('modelo/le_op.pkl')
le_tipo = joblib.load('modelo/le_tipo.pkl')
with open('modelo/metricas.json') as f:
    metricas = json.load(f)
df_hist = pd.read_csv('modelo/datos.csv', parse_dates=['Mes'])

@app.route('/')
def index():
    return render_template('index.html',
        operadores=metricas['operadores'],
        tipos=metricas['tipos_trafico'],
        metricas=metricas
    )

@app.route('/api/predecir', methods=['POST'])
def predecir():
    data = request.json
    operador = data['operador']
    tipo = data['tipo']
    anio = int(data['anio'])
    mes = int(data['mes'])

    # Obtener últimos valores históricos para lags
    hist = df_hist[(df_hist['Operador'] == operador) & 
                   (df_hist['TipoTrafico'] == tipo)].sort_values('Mes')

    if len(hist) < 2:
        return jsonify({'error': 'No hay suficiente historial para este operador/tipo'})

    lag1 = float(hist['Trafico'].iloc[-1])
    lag2 = float(hist['Trafico'].iloc[-2])
    media3 = float(hist['Trafico'].iloc[-3:].mean())
    trimestre = (mes - 1) // 3 + 1

    op_enc = le_op.transform([operador])[0]
    tipo_enc = le_tipo.transform([tipo])[0]

    X = np.array([[op_enc, tipo_enc, anio, mes, trimestre, lag1, lag2, media3]])
    pred = rf.predict(X)[0]

    # Historial del operador+tipo para gráfico
    serie = hist.tail(24)[['Mes', 'Trafico']].copy()
    serie['Mes'] = serie['Mes'].dt.strftime('%Y-%m')

    return jsonify({
        'prediccion': round(pred, 0),
        'prediccion_millones': round(pred / 1e6, 2),
        'operador': operador,
        'tipo': tipo,
        'periodo': f"{anio}-{str(mes).zfill(2)}",
        'historial': serie.to_dict(orient='records')
    })

@app.route('/api/grafico-importancia')
def grafico_importancia():
    nombres = ['Operador', 'Tipo Tráfico', 'Año', 'Mes', 'Trimestre',
               'Lag 1 mes', 'Lag 2 meses', 'Media 3 meses']
    imp = rf.feature_importances_

    fig, ax = plt.subplots(figsize=(8, 4))
    idx = np.argsort(imp)
    ax.barh([nombres[i] for i in idx], [imp[i] for i in idx], color='steelblue')
    ax.set_title('Importancia de Variables — Random Forest')
    ax.set_xlabel('Importancia')
    ax.grid(alpha=0.3, axis='x')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode()
    plt.close()
    return jsonify({'imagen': img_b64})

@app.route('/api/grafico-historico')
def grafico_historico():
    ops = ['América Móvil Perú S.A.C.', 'Entel Perú S.A.',
           'Telefónica del Perú S.A.A.', 'Viettel Perú S.A.C.']
    colores = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0']

    fig, ax = plt.subplots(figsize=(10, 4))
    for op, color in zip(ops, colores):
        s = df_hist[df_hist['Operador'] == op].groupby('Mes')['Trafico'].sum()
        if len(s) > 0:
            nombre = op.replace(' S.A.C.', '').replace(' S.A.A.', '').replace(' S.A.', '')
            ax.plot(s.index, s / 1e6, label=nombre, color=color, lw=1.8)
    ax.set_title('Tráfico Histórico por Operador (2004–2020)')
    ax.set_ylabel('Millones de minutos')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode()
    plt.close()
    return jsonify({'imagen': img_b64})

if __name__ == '__main__':
    app.run(debug=True, port=5001)