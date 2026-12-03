import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler  # Anais medina NC 0099

os.makedirs("datos", exist_ok=True)

## Anais MEdina NC 0099

# Ejercicio No 40: Detección de fatiga visual digital
datos_fatiga_visual = {
    "Usuario_ID": [f"EYE-{i:03d}" for i in range(1, 13)],
    "Parpadeos_Por_Min": [16, 18, 4, 5, 17, 15, 19, 16, 3, 6, 4, 5],
    "Horas_Pantalla_Continua": [1.5, 2.0, 7.5, 8.5, 1.8, 1.2, 2.2, 1.6, 8.0, 9.0, 7.0, 8.2],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]  # 0=Saludable, 1=Síndrome Visual, -1=Sin etiquetar
}

df = pd.DataFrame(datos_fatiga_visual)
df.to_csv("datos/fatiga_visual.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    0: "Saludable (0)",
    1: "Síndrome Visual (1)"
}))

X = df[["Parpadeos_Por_Min", "Horas_Pantalla_Continua"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad para auto-etiquetar)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando los 4 datos etiquetados y los 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Saludable", 1: "Síndrome Visual"})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())
print("\nEjemplos de casos de fatiga visual descubiertos automáticamente:")
print(df[(df["Etiqueta"] == -1) & (df["Prediccion_Final"] == 1)])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Datos conocidos inicialmente
sns.scatterplot(
    data=df, x="Horas_Pantalla_Continua", y="Parpadeos_Por_Min",
    hue="Etiqueta", palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=120, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (Sin Etiquetar en Gris)")
axes[0].set_xlabel("Horas de Pantalla Continua")
axes[0].set_ylabel("Parpadeos por Minuto")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df, x="Horas_Pantalla_Continua", y="Parpadeos_Por_Min",
    hue="Estado_Final", palette={"Saludable": "dodgerblue", "Síndrome Visual": "crimson"},
    s=120, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas)")
axes[1].set_xlabel("Horas de Pantalla Continua")
axes[1].set_ylabel("Parpadeos por Minuto")

plt.tight_layout()
plt.show()
print("Anais medina NC 0099")