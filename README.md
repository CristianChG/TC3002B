# Enhanced Global Superstore - Predicción de Beneficio

**Autor:** Cristian Chávez Guía  
**Matrícula:** A01710680  
**Materia:** TC3002B

## Resumen

Este proyecto predice el beneficio (`Profit`) de órdenes de venta del dataset **Enhanced Global Superstore**. El problema se abordó como una tarea de **regresión**, porque no basta con saber si una orden genera ganancia o pérdida: también importa estimar la magnitud económica del resultado.


| Notebook | Propósito |
|---|---|
| `Enhanced_Global_Superstore_Prediccion_de_Beneficio.ipynb` | Notebook principal con exploración, limpieza, feature engineering, entrenamiento y evaluación de Regresión Lineal, Random Forest y XGBoost. |
| `Implementacion_TabM_Paper.ipynb` | Implementación de TabM con el paquete `tabm`, siguiendo la configuración recomendada por repositorio original. |

El mejor modelo en **test** fue **Random Forest**, con **RMSE = 89.12**, **MAE = 34.25** y **R² = 0.7793**. Sin embargo, **TabM** obtuvo el mejor resultado en validation y mostró un ajuste más estable, con menor diferencia entre train, validation y test.

## Dataset

El dataset proviene de Kaggle: [Enhanced Superstore Sales Dataset](https://www.kaggle.com/datasets/sumeakash/enhanced-superstore-sales-dataset/data). Contiene **51,290 registros** y **27 columnas originales** relacionadas con ventas, logística, producto, ubicación y cliente.

Variables principales:

| Variable | Tipo | Uso |
|---|---|---|
| `Profit` | Numérica | Variable objetivo. |
| `Sales` | Numérica | Monto de venta. |
| `Discount` | Numérica | Descuento aplicado. |
| `Quantity` | Numérica | Unidades vendidas. |
| `Shipping Cost` | Numérica | Costo de envío. |
| `Category`, `Sub-Category` | Categórica | Tipo de producto. |
| `Segment` | Categórica | Segmento del cliente. |
| `Market`, `Region` | Categórica | Información geográfica compacta. |
| `Order Priority`, `Ship Mode` | Categórica | Condiciones logísticas. |

## Planteamiento del problema

La variable objetivo es:

```text
y = Profit
```

Se eligió regresión porque una clasificación positivo/negativo ocultaría información importante. Perder 2 dólares y perder 1000 dólares pertenecen a la misma clase si solo se clasifica, pero tienen implicaciones muy distintas para decisiones de descuentos, inventario, logística y rentabilidad.

## Exploración de datos

El dataset no presenta valores nulos relevantes, pero sí contiene valores extremos en `Profit`, `Sales` y `Shipping Cost`. Esto es esperable en datos de retail: pocas órdenes de alto valor pueden concentrar ganancias o pérdidas grandes.

Gráficas principales:

![Distribución de Profit](assets/profit_distribution.png)

![Outliers de Profit](assets/profit_outliers_boxplot.png)

![Profit por subcategoría](assets/profit_by_subcategory.png)

![Correlación numérica](assets/numeric_correlation_heatmap.png)

![Discount vs Profit](assets/discount_vs_profit_by_category.png)

La exploración muestra una relación lógica entre rentabilidad y variables como `Sales`, `Shipping Cost`, `Quantity` y `Discount`. En particular, `Discount` tiende a relacionarse negativamente con `Profit`, porque un descuento mayor reduce el margen esperado.

## Limpieza y selección de variables

Se eliminaron columnas que podían introducir ruido, fuga de información, memorización o demasiada dimensionalidad:

| Variable eliminada | Motivo |
|---|---|
| `Row ID`, `Order ID`, `Customer ID`, `Product ID` | Identificadores; pueden provocar memorización. |
| `Customer Name`, `Product Name` | Alta cardinalidad y baja generalización directa. |
| `City`, `State`, `Country` | Demasiadas categorías para one-hot encoding simple. |
| `Ship Date` | No aporta variación útil en esta versión del dataset. |
| `ji_lu-shu`, `weeknum`, `Market2` | Variables redundantes o poco explicativas. |
| `Order Date` | Se reemplazó por variables temporales derivadas. |

`Country` se excluyó del one-hot encoding porque puede crecer demasiado y generar muchas columnas. En su lugar se conservaron `Market` y `Region`, que capturan información geográfica de forma más compacta.

## Feature engineering

Se crean variables derivadas para representar relaciones de negocio que no siempre aparecen directamente en las columnas originales.

| Variable creada | Justificación |
|---|---|
| `Order Month`, `Order Quarter`, `Order DayOfWeek` | Capturan posibles patrones temporales. En este dataset terminaron siendo constantes por el formato de fecha disponible, por en TabM las elimine solo en su pipeline. |
| `Log_Sales` | Reduce el efecto de ventas extremadamente grandes y ayuda a modelos sensibles a escala. |
| `Sales_per_unit` | Aproxima el precio unitario; dos órdenes con la misma venta total pueden tener rentabilidad distinta. |
| `Shipping_per_unit` | Mide el costo logístico por unidad. |
| `Shipping_ratio` | Indica qué proporción de la venta se consume en envío. |
| `Discount_Sales` | Convierte el descuento porcentual en impacto monetario aproximado. |
| `Discount_Quantity` | Relaciona descuento con volumen vendido. |
| `Is_Discounted` | Distingue órdenes con y sin descuento. |
| `High_Discount` | Marca descuentos agresivos de 30% o más, que suelen afectar el margen. |

Estas variables hicieron que incluso la Regresión Lineal alcanzara **R² = 0.6892** en test. Esto confirma que una parte importante del desempeño provino de representar mejor el problema, no solo de usar modelos más complejos.

## Preprocesamiento

La división usada fue 80/10/10:

| Conjunto | Registros |
|---|---:|
| Train | 41,032 |
| Validation | 5,129 |
| Test | 5,129 |

El pipeline aplica:

1. Limpieza de columnas.
2. Feature engineering.
3. Separación train/validation/test.
4. One-hot encoding solo para variables categóricas de baja cardinalidad.
5. `RobustScaler` para Regresión Lineal y TabM.

Después del encoding selectivo, el dataset quedó con **59 features finales**.


## Modelos implementados

### Regresión Lineal

Se usa como baseline interpretable. Su buen desempeño relativo después del feature engineering muestra que las variables creadas sí capturan parte de la estructura del problema.

### Random Forest

Parámetros usados:

```python
RandomForestRegressor(
    n_estimators=300,
    max_depth=18,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
```

| Parámetro | Valor | Justificación |
|---|---:|---|
| `n_estimators` | 300 | Más árboles estabilizan el promedio y reducen varianza. |
| `max_depth` | 18 | Limita árboles demasiado profundos y ayuda a controlar sobreajuste. |
| `min_samples_split` | 5 | Evita divisiones basadas en muy pocos datos. |
| `min_samples_leaf` | 2 | Reduce hojas demasiado específicas. |
| `random_state` | 42 | Hace reproducible el experimento y es la semilla por default en muchos casos. |
| `n_jobs` | -1 | Usa todos los núcleos disponibles. |

### XGBoost

Parámetros usados:

```python
XGBRegressor(
    objective='reg:squarederror',
    n_estimators=700,
    learning_rate=0.04,
    max_depth=5,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.05,
    reg_lambda=2.0,
    random_state=42,
    n_jobs=-1,
    eval_metric='rmse'
)
```


| Parámetro | Valor | Significado |
|---|---:|---|
| `objective` | `reg:squarederror` | Función objetivo estándar para regresión. |
| `n_estimators` | 700 | Permite aprender gradualmente con muchos árboles. |
| `learning_rate` | 0.04 | Tasa baja para que cada árbol corrija poco y generalice mejor. |
| `max_depth` | 5 | Profundidad moderada para capturar interacciones sin crecer demasiado. |
| `subsample` | 0.85 | Cada árbol usa 85% de filas, lo que reduce sobreajuste. |
| `colsample_bytree` | 0.85 | Cada árbol usa 85% de columnas, aumentando diversidad. |
| `reg_alpha` | 0.05 | Regularización L1 ligera. |
| `reg_lambda` | 2.0 | Regularización L2 para controlar pesos grandes. |
| `eval_metric` | `rmse` | Métrica alineada con la evaluación principal. |

XGBoost es fuerte en datos tabulares, pero con esta configuración no superó a Random Forest. Esto sugiere que necesita búsqueda de hiperparámetros más amplia, early stopping formal o ajustes adicionales de regularización.

## TabM y paper de referencia

El notebook `Implementacion_TabM_Paper.ipynb` implementa TabM usando el paquete `tabm` del repositorio [yandex-research/tabm](https://github.com/yandex-research/tabm), basado en el paper [TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling](https://www.researchgate.net/publication/385443702_TabM_Advancing_Tabular_Deep_Learning_with_Parameter-Efficient_Ensembling).

TabM es un modelo de deep learning para datos tabulares que produce **múltiples predicciones por registro**. En entrenamiento, las `k` predicciones corresponden a submodelos implícitos entrenados simultáneamente con parámetros parcialmente compartidos

Configuración usada:

| Elemento | Valor usado | Motivo |
|---|---:|---|
| `TabM.make(...)` | API oficial | Sigue la implementación del repositorio original. |
| `arch_type` | `tabm` | Arquitectura principal recomendada por los autores. |
| `k` | 32 | Valor fijo recomendado en la búsqueda de hiperparámetros del paper. |
| `num_embeddings` | `PiecewiseLinearEmbeddings` | El repositorio indica que las embeddings numéricas suelen mejorar resultados. |
| `n_bins` | 48 | Valor usado en el ejemplo oficial end-to-end. |
| `d_embedding` | 16 | Valor intermedio dentro del rango sugerido para embeddings. |
| Optimizador | `AdamW` | Optimizador default de TabM. |
| `lr` | 0.002 | Learning rate default reportado por el repositorio. |
| `weight_decay` | 0.0003 | Regularización default reportada por el repositorio. |
| `batch_size` | 256 | Valor usado en el ejemplo oficial. |
| `patience` | 16 | Early stopping para detener el entrenamiento si validation no mejora. |
| `gradient_clipping_norm` | 1.0 | Ayuda a estabilizar el entrenamiento. |

Durante la implementación se eliminaron solo para TabM las columnas constantes `Order Month`, `Order Quarter` y `Order DayOfWeek`, porque `PiecewiseLinearEmbeddings` requiere que cada columna tenga al menos dos valores distintos. Los demás modelos conservaron todas las columnas finales.

![Curvas de entrenamiento TabM](assets/tabm_training_curves.png)

![Predicción y residuos TabM](assets/tabm_predictions_residuals.png)

## Resultados finales

### Modelos clásicos

| Modelo | Dataset | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Regresión Lineal | Train | 41.94 | 97.53 | 0.6815 |
| Regresión Lineal | Validation | 43.18 | 103.10 | 0.6343 |
| Regresión Lineal | Test | 43.37 | 105.77 | 0.6892 |
| Random Forest | Train | 20.53 | 49.15 | 0.9191 |
| Random Forest | Validation | 34.66 | 94.26 | 0.6943 |
| Random Forest | Test | 34.25 | 89.12 | 0.7793 |
| XGBoost | Train | 26.46 | 50.42 | 0.9149 |
| XGBoost | Validation | 35.39 | 94.15 | 0.6950 |
| XGBoost | Test | 35.65 | 97.26 | 0.7372 |

### TabM

| Modelo | Dataset | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| TabM | Train | 32.56 | 75.79 | 0.8076 |
| TabM | Validation | 34.84 | 83.86 | 0.7580 |
| TabM | Test | 35.28 | 93.10 | 0.7592 |

### Ranking en test

| Ranking | Modelo | RMSE | MAE | R² |
|---:|---|---:|---:|---:|
| 1 | Random Forest | 89.12 | 34.25 | 0.7793 |
| 2 | TabM | 93.10 | 35.28 | 0.7592 |
| 3 | XGBoost | 97.26 | 35.65 | 0.7372 |
| 4 | Regresión Lineal | 105.77 | 43.37 | 0.6892 |

![Comparación de modelos](assets/model_comparison_test.png)

![Predicción vs real](assets/predictions_vs_real_models.png)

## Interpretación de resultados

**Random Forest** fue el mejor modelo en test. Su RMSE de **89.12** indica que, en promedio cuadrático, sus errores son menores que los de los demás modelos. También obtuvo el mayor R² en test (**0.7793**), por lo que explica aproximadamente el 77.93% de la variabilidad del beneficio en datos no vistos.

**TabM** quedó en segundo lugar en test, pero fue el mejor modelo en validation con **RMSE = 83.86** y **R² = 0.7580**. Esto es relevante porque validation se usa para monitorear generalización durante el entrenamiento. En test no superó a Random Forest, pero sí superó a XGBoost y a Regresión Lineal. Además, su diferencia entre train, validation y test es menor, lo que sugiere un comportamiento más estable.

**XGBoost** tuvo buen desempeño, pero no alcanzó a Random Forest ni a TabM en test. Su RMSE de **97.26** sigue siendo competitivo frente al baseline lineal, aunque la gran diferencia entre train y validation/test indica que la configuración actual todavía sobreajusta.

**Regresión Lineal** fue el modelo más simple. Aunque quedó al final del ranking, su R² de **0.6892** en test es razonable. Esto muestra que el feature engineering capturó relaciones útiles, pero el modelo lineal no tiene suficiente capacidad para representar todas las interacciones no lineales del problema.

## Diagnóstico de ajuste

| Modelo | Diagnóstico | Evidencia |
|---|---|---|
| Regresión Lineal | Fitting razonable con ligera tendencia a underfitting. | Train R² = 0.6815 y Test R² = 0.6892 son cercanos, pero el desempeño es menor que el de modelos no lineales. |
| Random Forest | Sobreajuste moderado, pero mejor desempeño en test. | Train R² = 0.9191 frente a Validation R² = 0.6943; aun así Test R² = 0.7793 es el más alto. |
| XGBoost | Sobreajuste moderado. | Train R² = 0.9149 y Test R² = 0.7372; aprende mucho del entrenamiento, pero pierde generalización. |
| TabM | Buen ajuste, sin sobreajuste severo. | Train R² = 0.8076, Validation R² = 0.7580 y Test R² = 0.7592; las métricas son más consistentes. |

En conjunto, no hay underfitting global grave, porque todos los modelos superan R² de 0.63 en validation/test. El reto principal está en controlar el sobreajuste de modelos complejos y mejorar el tratamiento de variables categóricas de alta cardinalidad.

## Limitaciones

1. Random Forest y XGBoost muestran sobreajuste moderado.
2. XGBoost no fue optimizado exhaustivamente con búsqueda automática.
3. Las variables de alta cardinalidad se eliminaron; podrían contener información útil si se tratan con target encoding, embeddings o CatBoost.
4. Los outliers siguen afectando RMSE, especialmente en órdenes con pérdidas o ganancias extremas.
5. TabM requiere dependencias adicionales (`tabm`, `rtdl_num_embeddings` y `torch`) y preferentemente GPU para entrenar con mayor comodidad.
6. El dataset no contiene contexto externo como promociones reales, temporada comercial, devoluciones, costos completos o disponibilidad de inventario.

## Trabajo futuro

- Implementar target encoding con validación cruzada para `Country`, `City` o `Product Name` sin fuga de información.
- Guardar modelos entrenados y artefactos de preprocesamiento para que la interfaz no tenga que reentrenar.
- Analizar errores por subcategoría, región y nivel de descuento para encontrar segmentos donde el modelo falla más.
- Probar variantes de TabM con otros valores de `n_bins`, `d_embedding`, `n_blocks` y `d_block`.

## Créditos y referencias

- Dataset: [Enhanced Superstore Sales Dataset](https://www.kaggle.com/datasets/sumeakash/enhanced-superstore-sales-dataset/data), publicado en Kaggle.
- Paper de referencia: [TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling](https://www.researchgate.net/publication/385443702_TabM_Advancing_Tabular_Deep_Learning_with_Parameter-Efficient_Ensembling).
- Repositorio oficial de TabM: [yandex-research/tabm](https://github.com/yandex-research/tabm).
- Embeddings numéricas usadas por TabM: paquete `rtdl_num_embeddings`, referenciado por el repositorio oficial.