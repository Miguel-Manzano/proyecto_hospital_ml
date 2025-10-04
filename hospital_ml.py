# ===============================
# Proyecto Hospital - Reingresos
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay

# -------------------------------
# 1. Crear dataset sintético
# -------------------------------
np.random.seed(42)

n = 200  # número de pacientes
data = {
    "edad": np.random.randint(20, 90, n),
    "dias_estancia": np.random.randint(1, 15, n),
    "num_enfermedades": np.random.randint(1, 5, n),
    "tratamiento_costoso": np.random.choice([0, 1], n),
    "complicaciones": np.random.choice([0, 1], n),
    "reingreso": np.random.choice([0, 1], n)  # variable objetivo
}

df = pd.DataFrame(data)
print("Primeras filas del dataset:")
print(df.head(), "\n")

# Guardar dataset en Excel
df.to_excel("hospital_datos.xlsx", index=False)
print("✅ Dataset guardado en hospital_datos.xlsx\n")

# -------------------------------
# 2. Preparar datos para ML
# -------------------------------
X = df.drop("reingreso", axis=1)
y = df["reingreso"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# -------------------------------
# 3. Modelo ML - Random Forest
# -------------------------------
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)

# -------------------------------
# 4. Evaluación
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, modelo.predict_proba(X_test)[:,1])

print("Accuracy:", accuracy)
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc)

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matriz de Confusión")
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.savefig("matriz_confusion.png")  # guardar gráfica
plt.show()

# Curva ROC
RocCurveDisplay.from_estimator(modelo, X_test, y_test)
plt.savefig("curva_roc.png")
plt.show()

# -------------------------------
# 5. Importancia de variables
# -------------------------------
importancias = pd.DataFrame({
    "variable": X.columns,
    "importancia": modelo.feature_importances_
}).sort_values(by="importancia", ascending=False)

print("\nImportancia de variables:")
print(importancias)

# Guardar importancias en Excel
with pd.ExcelWriter("hospital_resultados.xlsx") as writer:
    importancias.to_excel(writer, sheet_name="Importancia_Variables", index=False)
    pd.DataFrame({
        "Métrica": ["Accuracy", "ROC-AUC"],
        "Valor": [accuracy, roc_auc]
    }).to_excel(writer, sheet_name="Métricas", index=False)

print("✅ Resultados guardados en hospital_resultados.xlsx")
print("✅ Gráficas guardadas en PNG (matriz_confusion.png y curva_roc.png)")

