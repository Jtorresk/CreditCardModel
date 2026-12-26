# Detección de fraudes en tarjetas de crédito

Red neuronal (perceptrón multicapa) que clasifica transacciones con tarjeta de crédito como legítimas o fraudulentas.

Proyecto universitario realizado en grupo para la Facultad de Ingeniería de la Institución Universitaria Colegio Mayor del Cauca (Popayán, 2026).

## Autores

- Maira Vianey Bolaños Córdoba
- Fabian Armando Hoyos Cerón
- Karen Jazmin Mera Vidal
- Yeison Javier Muñoz Gómez
- Juan Andrés Torres Camargo

## Contenido

| Archivo | Descripción |
|---|---|
| `parcial_3ggg.py` | Código exportado de Google Colab |
| `Informe_Deteccion_Fraudes.pdf` | Informe final |
| `requirements.txt` | Librerías necesarias |

## Datos

Se usa el conjunto público [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) de Kaggle: 284.807 transacciones, de las cuales 492 son fraudes. Las variables `V1` a `V28` están anonimizadas mediante PCA.

El archivo no se incluye porque pesa unos 150 MB y supera el límite de GitHub. Descárgalo de Kaggle y guarda `creditcard.csv` en esta carpeta.

## Cómo ejecutarlo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python parcial_3ggg.py
```

Necesitas una versión de Python compatible con TensorFlow, por ejemplo la 3.12. Las gráficas se abren una por una; cierra cada ventana para continuar.

## Método

1. División de los datos en entrenamiento (80 %) y prueba (20 %), manteniendo la proporción de fraudes.
2. Escalado de `Time` y `Amount`.
3. Balanceo con SMOTE, aplicado solo al conjunto de entrenamiento.
4. Entrenamiento de una red con capas de 64, 32 y 16 neuronas, *dropout* y parada temprana según el AUC.
5. Evaluación con matriz de confusión, F1, curva ROC y curva precisión-recall.

## Resultados del informe

| Métrica | Valor |
|---|---|
| AUC-ROC | 0,976 |
| AUPRC | 0,785 |
| Precisión (fraude) | 0,82 |
| Recall (fraude) | 0,82 |

**Nota sobre las versiones:** el informe describe una versión posterior del modelo, que usa *Binary Focal Crossentropy* y optimiza el umbral de clasificación. El código de este repositorio usa `binary_crossentropy` y un umbral de 0,5, por lo que sus resultados pueden ser distintos.
