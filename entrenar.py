import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

print("📦 Cargando dataset...")
df = pd.read_excel('TRÁFICO MÓVIL ENTRANTE POR RED DE ORIGEN.xlsx', header=3)
df.columns = ['_', 'Operador', 'TipoTrafico', 'Segmento', 'Mes', 'Trafico']
df = df.dropna(subset=['Operador'])
df['Trafico'] = pd.to_numeric(df['Trafico'], errors='coerce')
df['Mes'] = pd.to_datetime(df['Mes'], errors='coerce')
df = df.dropna(subset=['Trafico', 'Mes'])
df = df.sort_values(['Operador', 'TipoTrafico', 'Mes']).reset_index(drop=True)

df['Anio'] = df['Mes'].dt.year
df['MesNum'] = df['Mes'].dt.month
df['Trimestre'] = df['Mes'].dt.quarter
df['Lag1'] = df.groupby(['Operador', 'TipoTrafico'])['Trafico'].shift(1)
df['Lag2'] = df.groupby(['Operador', 'TipoTrafico'])['Trafico'].shift(2)
df['RolMedia3'] = df.groupby(['Operador', 'TipoTrafico'])['Trafico'].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean()
)
df = df.dropna(subset=['Lag1', 'Lag2'])

le_op = LabelEncoder()
le_tipo = LabelEncoder()
df['Op_enc'] = le_op.fit_transform(df['Operador'].astype(str))
df['Tipo_enc'] = le_tipo.fit_transform(df['TipoTrafico'].astype(str))

features = ['Op_enc', 'Tipo_enc', 'Anio', 'MesNum', 'Trimestre', 'Lag1', 'Lag2', 'RolMedia3']
X = df[features].values
y = df['Trafico'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("🌲 Entrenando Random Forest...")
rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"✅ MAE: {mae:,.0f} minutos")
print(f"✅ R²:  {r2:.4f} ({r2*100:.1f}% varianza explicada)")

# Guardar modelo y encoders
joblib.dump(rf, 'modelo/modelo_rf.pkl')
joblib.dump(le_op, 'modelo/le_op.pkl')
joblib.dump(le_tipo, 'modelo/le_tipo.pkl')

# Guardar datos para el historial
df[['Operador', 'TipoTrafico', 'Mes', 'Trafico', 'Anio', 'MesNum']].to_csv('modelo/datos.csv', index=False)

# Guardar métricas
import json
metricas = {
    "mae": round(mae, 2),
    "r2": round(r2, 4),
    "train_samples": len(X_train),
    "test_samples": len(X_test),
    "operadores": list(le_op.classes_),
    "tipos_trafico": list(le_tipo.classes_)
}
with open('modelo/metricas.json', 'w') as f:
    json.dump(metricas, f, indent=2)

print("✅ Modelo guardado en carpeta modelo/")