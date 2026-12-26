# -*- coding: utf-8 -*-
"""
# Problema: Detección de fraudes en transacciones de tarjetas de crédito.

**1. Importación de librerías**
"""

#  Análisis de datos y matemáticas
import pandas as pd
import numpy as np

# Visualización
import matplotlib.pyplot as plt
import seaborn as sns

#  Preprocesamiento y manejo de datos
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#  Técnicas para manejo de desbalanceo
from imblearn.over_sampling import SMOTE

#  Deep Learning (TensorFlow/Keras)
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

#  Métricas de evaluación
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, auc
from sklearn.metrics import f1_score

import warnings
warnings.filterwarnings('ignore')

"""**2. Carga del dataset**"""

# Descarga creditcard.csv de Kaggle y guárdalo en esta misma carpeta (ver README)
df = pd.read_csv("creditcard.csv")

print(f"Dimensiones del dataset: {df.shape}")

#primeros registrso del dataset
df.head()

"""**3. Análisis Exploratorio de Datos (EDA)**"""

# Información general
df.info()

# Verificar valores nulos
print(df.isnull().sum())

# Distribución de clases
print(df['Class'].value_counts())

# Visualización del desbalanceo
sns.countplot(x='Class', data=df)
plt.title('Distribución de clases')
plt.show()

"""**4. SEPARACIÓN DE VARIABLES**"""

# Variables predictoras
X = df.drop('Class', axis=1)

# Variable objetivo
y = df['Class']

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

"""**5. DIVISIÓN DEL DATASET**

"""

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Tamaño entrenamiento: {X_train.shape}")
print(f"Tamaño prueba: {X_test.shape}")
print(f"Fraudes en entrenamiento (original): {sum(y_train)}")
print(f"Fraudes en prueba: {sum(y_test)}")

"""**6. ESCALADO DE 'Time' Y 'Amount'**"""

scaler = StandardScaler()
cols_to_scale = ['Time', 'Amount']

# Ajustamos el scaler con los datos de entrenamiento
X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
# Transformamos los datos de prueba con el mismo scaler
X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

print("Escalado completado. Verifica medias (deberían ser ~0):")
print("Media de Time en train:", X_train['Time'].mean())
print("Media de Amount en train:", X_train['Amount'].mean())

"""**7. Aplicar SMOTE solo al conjunto de entrenamiento**"""

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print("Distribución después de SMOTE:")
print(pd.Series(y_train_bal).value_counts())
print(f"Nuevo tamaño de entrenamiento: {X_train_bal.shape}")

"""**8. Construcción del modelo MLP**"""

model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_bal.shape[1],)),
    Dropout(0.3),

    Dense(32, activation='relu'),
    Dropout(0.3),

    Dense(16, activation='relu'),

    Dense(1, activation='sigmoid')
])

# Resumen de la arquitectura
model.summary()

"""**9. Compilación del modelo**"""

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['AUC']  # Usamos AUC en lugar de accuracy
)

"""**10. ENTRENAMIENTO DEL MODELO**"""

early_stop = EarlyStopping(
    monitor='val_auc',   # Monitoreamos el AUC en validación
    mode='max',          # Queremos maximizar el AUC
    patience=5,          # Toleramos 5 épocas sin mejora
    restore_best_weights=True
)

history = model.fit(
    X_train_bal, y_train_bal,
    validation_split=0.2,   # 20% de entrenamiento para validación
    epochs=50,
    batch_size=256,
    callbacks=[early_stop],
    verbose=1
)

print("Entrenamiento finalizado.")

"""**11. Predicciones sobre el conjunto de prueba**"""

y_pred_proba = model.predict(X_test)

# Convertir a clases usando umbral 0.5
y_pred = (y_pred_proba >= 0.5).astype(int)

"""**12. Métricas de evaluación**"""

#MATRIZ DE CONFUSIÓN Y F1-SCORE
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Legítimo', 'Fraude'],
            yticklabels=['Legítimo', 'Fraude'])
plt.xlabel('Predicción')
plt.ylabel('Real')
plt.title('Matriz de Confusión - Conjunto de Prueba')
plt.show()

f1 = f1_score(y_test, y_pred)
print(f"F1-Score: {f1:.4f}")

print("\nReporte de clasificación detallado:")
print(classification_report(y_test, y_pred, target_names=['Legítimo', 'Fraude']))

"""**13. Curva ROC y AUC**"""

roc_auc = roc_auc_score(y_test, y_pred_proba)
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)

plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, label=f'MLP (AUC = {roc_auc:.4f})', linewidth=2)
plt.plot([0,1], [0,1], 'k--', label='Clasificador aleatorio')
plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)')
plt.ylabel('Tasa de Verdaderos Positivos (Sensibilidad)')
plt.title('Curva ROC')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

"""**14. Curva Precision-Recall**"""

precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
auprc = auc(recall, precision)

plt.figure(figsize=(7,5))
plt.plot(recall, precision, label=f'MLP (AUPRC = {auprc:.4f})', linewidth=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Curva Precision-Recall (Área bajo la curva = AUPRC)')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print(f"Área bajo la curva Precision-Recall (AUPRC): {auprc:.4f}")