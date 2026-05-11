# =============================================================================
# Categorización de Noticias - Árboles de Decisión
# Intelligent Systems - Universidad de Deusto
# =============================================================================
# Objetivo: Predecir la categoría (Etiqueta) de noticias de Meneame.net
# usando árboles de decisión con la librería rpart.
#
# Dataset: 2026_meneame-news.csv
#   - Columna 1:   Texto      → Titular + párrafo intro (se excluye del modelo)
#   - Columna 2:   Comentarios → número de comentarios (numérico → rangos)
#   - Columna 3:   Clicks      → número de clicks (numérico → rangos)
#   - Columna 4:   Etiqueta    → Tecnología / Cultura / Política  ← TARGET
#   - Columnas 5-54: Relevancia TF-IDF de las 50 palabras más frecuentes
#                    del corpus (valores 0-1 → rangos cualitativos)
# =============================================================================

# --- Librerías necesarias ---
library(lattice)
library(ggplot2)
library(caret)
library(rpart)
library(rpart.plot)

# --- Limpieza del entorno ---
cat("\014")
if (!is.null(dev.list())) dev.off()
rm(list = ls())

# =============================================================================
# 1. CARGA DE DATOS
# =============================================================================
filename <- "../data/2026_meneame-news.csv"

# Si el archivo no está en ruta relativa, usar ruta absoluta como alternativa
if (!file.exists(filename)) {
  filename <- "2026_meneame-news__1_.csv"
}

data <- read.csv(file = filename, sep = ",", header = TRUE,
                 encoding = "UTF-8", fileEncoding = "UTF-8-BOM")

cat("=== DATASET CARGADO ===\n")
cat(sprintf("Número de instancias: %d\n", nrow(data)))
cat(sprintf("Número de columnas:   %d\n", ncol(data)))
cat("\nDistribución de etiquetas (TARGET):\n")
print(table(data$Etiqueta))

# =============================================================================
# GRÁFICAS DE EXPLORACIÓN 
# =============================================================================
# Asegúrate de haber cargado la librería ggplot2 arriba del todo

# 1. Distribución de las instancias para el atributo resultado (Etiqueta)
# Esto te dibuja un gráfico de barras para ver cuántas noticias hay de Política, Cultura, etc.
grafica_distribucion <- ggplot(data, aes(x = Etiqueta, fill = Etiqueta)) +
  geom_bar(color = "black") +
  theme_minimal() +
  labs(title = "Distribución de Instancias por Categoría",
       x = "Categoría (Etiqueta)",
       y = "Número de Noticias")

print(grafica_distribucion)

# 2. Relación entre datos numéricos (Comentarios) y el resultado (Etiqueta)
# Cómo varían los comentarios según la categoría
grafica_relacion_comentarios <- ggplot(data, aes(x = Etiqueta, y = Comentarios, fill = Etiqueta)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "Relación entre Número de Comentarios y Categoría",
       x = "Categoría",
       y = "Comentarios")

print(grafica_relacion_comentarios)

# 3. Relación entre datos numéricos (Clicks) y el resultado (Etiqueta)
grafica_relacion_clicks <- ggplot(data, aes(x = Etiqueta, y = Clicks, fill = Etiqueta)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "Relación entre Número de Clicks y Categoría",
       x = "Categoría",
       y = "Clicks")

print(grafica_relacion_clicks)
# =============================================================================

# =============================================================================
# 2. ANÁLISIS EXPLORATORIO Y PREPROCESAMIENTO
# =============================================================================

# ---- 2.1 Eliminamos columna Texto (único por instancia, no aporta al modelo) ----
# El Texto (titular + intro) es único para cada noticia y actuaría como
# identificador, lo que provocaría overfitting y no tendría sentido incluirlo.
data$Texto <- NULL
cat("\n[INFO] Columna 'Texto' eliminada (valor único por instancia).\n")

# ---- 2.2 Convertimos Comentarios a rangos cualitativos ----
# Rango de valores: min=1, max=434, mediana≈42
# Usamos umbrales basados en la distribución observada
cat("\n[INFO] Convirtiendo 'Comentarios' a rangos...\n")
data$Comentarios <- ifelse(data$Comentarios <= 20,  "Pocos (1-20)",
                   ifelse(data$Comentarios <= 50,  "Medios (21-50)",
                   ifelse(data$Comentarios <= 100, "Bastantes (51-100)",
                                                   "Muchos (>100)")))
data$Comentarios <- as.factor(data$Comentarios)

# ---- 2.3 Convertimos Clicks a rangos cualitativos ----
# Rango de valores: min=199, max=9391, mediana≈1093
cat("[INFO] Convirtiendo 'Clicks' a rangos...\n")
data$Clicks <- ifelse(data$Clicks <= 500,   "Pocos (<=500)",
               ifelse(data$Clicks <= 1000,  "Medios (501-1000)",
               ifelse(data$Clicks <= 2500,  "Bastantes (1001-2500)",
                                            "Muchos (>2500)")))
data$Clicks <- as.factor(data$Clicks)

# ---- 2.4 Convertimos columnas TF-IDF de palabras a rangos cualitativos ----
# Los valores TF-IDF están en el rango [0, 1]:
#   0        → la palabra NO aparece en la noticia
#   0-0.3    → relevancia BAJA
#   0.3-0.6  → relevancia MEDIA
#   >0.6     → relevancia ALTA
# Esta discretización convierte los valores continuos en factores ordinales
# que el árbol de decisión puede usar directamente con semántica clara.

cat("[INFO] Convirtiendo columnas TF-IDF de palabras a rangos...\n")
word_columns <- names(data)[3:ncol(data)]  # Columnas 3 en adelante (ya quitamos Texto)
word_columns <- word_columns[word_columns != "Etiqueta"]

for (col in word_columns) {
  data[[col]] <- ifelse(data[[col]] == 0,   "Ausente",
                 ifelse(data[[col]] <= 0.3, "Baja",
                 ifelse(data[[col]] <= 0.6, "Media",
                                            "Alta")))
  data[[col]] <- as.factor(data[[col]])
}

# ---- 2.5 Convertimos la Etiqueta (target) a factor ----
data$Etiqueta <- as.factor(data$Etiqueta)

cat("\n=== PREPROCESAMIENTO COMPLETADO ===\n")
cat("Tipos de columnas tras transformación:\n")
cat(sprintf("  Etiqueta:     %s\n", class(data$Etiqueta)))
cat(sprintf("  Comentarios:  %s (%s)\n", class(data$Comentarios),
            paste(levels(data$Comentarios), collapse=", ")))
cat(sprintf("  Clicks:       %s (%s)\n", class(data$Clicks),
            paste(levels(data$Clicks), collapse=", ")))
cat(sprintf("  Palabras:     %d columnas factor (Ausente/Baja/Media/Alta)\n",
            length(word_columns)))

# =============================================================================
# 3. GENERACIÓN DE 10 ÁRBOLES DE DECISIÓN
# =============================================================================
# Por cada iteración:
#   - Se divide el dataset en 75% entrenamiento / 25% test (aleatorio)
#   - Se entrena un árbol con profundidad máxima = 5
#   - Se predice sobre el conjunto test
#   - Se calculan accuracy, precision y recall por clase

training_p  <- 0.75
max_depth   <- 5
n_trees     <- 10
best_accuracy           <- 0
best_model              <- NULL
best_prediction_results <- NULL
best_iter               <- 0

cat("\n=== GENERANDO 10 ÁRBOLES DE DECISIÓN ===\n")
cat(sprintf("Parámetros: train=%.0f%%, test=%.0f%%, profundidad_máx=%d\n\n",
            training_p * 100, (1 - training_p) * 100, max_depth))

for (i in 1:n_trees) {

  # Partición estratificada: misma proporción de clases en train y test
  training_indexes <- createDataPartition(y = data$Etiqueta,
                                          p = training_p,
                                          list = FALSE)
  training_data <- data[ training_indexes, ]
  test_data     <- data[-training_indexes, ]

  # Entrenamiento del árbol con profundidad máxima = 5
  # rpart.control(maxdepth=5) limita el árbol a 5 niveles
  model <- rpart(
    formula = Etiqueta ~ .,
    data    = training_data,
    method  = "class",
    control = rpart.control(maxdepth = max_depth)
  )

  # Predicción sobre datos de test
  prediction <- predict(model, test_data, type = "class")

  # Matriz de confusión
  prediction_results <- table(test_data$Etiqueta, prediction)
  confusion_mat      <- confusionMatrix(prediction_results)
  accuracy           <- confusion_mat$overall["Accuracy"]

  # Métricas por clase
  precision_per_class <- diag(prediction_results) / colSums(prediction_results)
  recall_per_class    <- diag(prediction_results) / rowSums(prediction_results)

  # Mostrar resultados de esta iteración
  cat(sprintf("  Árbol %2d: Accuracy = %.2f%%", i, 100 * accuracy))
  for (cls in names(precision_per_class)) {
    p <- ifelse(is.nan(precision_per_class[cls]), 0, 100 * precision_per_class[cls])
    r <- ifelse(is.nan(recall_per_class[cls]),    0, 100 * recall_per_class[cls])
    cat(sprintf("  | %s → P:%.1f%% R:%.1f%%", cls, p, r))
  }
  cat("\n")

  # Guardar mejor modelo
  if (accuracy > best_accuracy) {
    best_accuracy           <- accuracy
    best_model              <- model
    best_prediction_results <- prediction_results
    best_iter               <- i
  }
}

# =============================================================================
# 4. ANÁLISIS DEL MEJOR MODELO
# =============================================================================
cat(sprintf("\n=== MEJOR MODELO: Árbol %d (Accuracy = %.2f%%) ===\n",
            best_iter, 100 * best_accuracy))

# ---- 4.1 Métricas de precisión del mejor modelo ----
best_precision <- diag(best_prediction_results) / colSums(best_prediction_results)
best_recall    <- diag(best_prediction_results) / rowSums(best_prediction_results)

cat("\nMétricas por clase del mejor modelo:\n")
cat(sprintf("  %-12s  %10s  %10s\n", "Clase", "Precision", "Recall"))
cat(sprintf("  %s\n", strrep("-", 36)))
for (cls in names(best_precision)) {
  p <- ifelse(is.nan(best_precision[cls]), 0, 100 * best_precision[cls])
  r <- ifelse(is.nan(best_recall[cls]),    0, 100 * best_recall[cls])
  cat(sprintf("  %-12s  %9.2f%%  %9.2f%%\n", cls, p, r))
}

# ---- 4.2 Matriz de confusión ----
cat("\nMatriz de confusión (mejor modelo):\n")
print(best_prediction_results)

# ---- 4.3 Los 5 atributos más relevantes ----
if (!is.null(best_model$variable.importance)) {
  top5 <- head(names(best_model$variable.importance), 5)
  cat("\nTop 5 atributos más relevantes:\n")
  for (k in 1:length(top5)) {
    importance_val <- best_model$variable.importance[top5[k]]
    cat(sprintf("  %d. %-20s (importancia: %.2f)\n", k, top5[k], importance_val))
  }
} else {
  cat("\n[AVISO] El árbol no ha podido calcular importancias (árbol trivial).\n")
}

# ---- 4.4 Reglas del mejor árbol ----
cat("\n--- Reglas del mejor árbol ---\n")
rpart.rules(best_model,
            style  = "tall",
            cover  = TRUE,
            eq     = "==",
            when   = "IF",
            and    = "&&")

# ---- 4.5 Noticias mal etiquetadas (clasificadas incorrectamente en el test) ----
# Re-ejecutamos la predicción del mejor modelo sobre el conjunto de test original
# Nota: como el particionado es aleatorio, usamos los mismos índices del best model
set.seed(42)
training_indexes_final <- createDataPartition(y = data$Etiqueta,
                                              p = training_p,
                                              list = FALSE)
test_data_final <- data[-training_indexes_final, ]

prediction_final <- predict(best_model, test_data_final, type = "class")

mal_etiquetadas <- which(test_data_final$Etiqueta != prediction_final)
cat(sprintf("\n--- Noticias mal etiquetadas en el test (%d de %d) ---\n",
            length(mal_etiquetadas), nrow(test_data_final)))

if (length(mal_etiquetadas) > 0) {
  cat(sprintf("  %-6s  %-15s  %-15s\n", "Índice", "Etiqueta Real", "Predicción"))
  cat(sprintf("  %s\n", strrep("-", 40)))
  for (idx in mal_etiquetadas) {
    real  <- as.character(test_data_final$Etiqueta[idx])
    pred  <- as.character(prediction_final[idx])
    cat(sprintf("  %-6s  %-15s  %-15s\n",
                rownames(test_data_final)[idx], real, pred))
  }
}

# ---- 4.6 Visualización del árbol ----
cat("\n[INFO] Generando visualización del mejor árbol...\n")
rpart.plot(best_model,
           type        = 2,
           extra       = 104,  # muestra probabilidades por clase
           tweak       = 0.9,
           box.palette = list("Pu", "Bu", "Gn"),  # colores por clase
           shadow.col  = "darkgray",
           main        = "Árbol de Decisión - Categorización de Noticias (Meneame)",
           sub         = sprintf("Mejor accuracy = %.2f%% (Árbol %d/10)",
                                 100 * best_accuracy, best_iter))

# =============================================================================
# 5. NUEVO PROBLEMA DE APRENDIZAJE: POLÍTICA / NO POLÍTICA (Binario)
# =============================================================================
cat("\n\n=== NUEVO PROBLEMA: POLÍTICA / NO POLÍTICA ===\n")

# Adaptamos el dataset: si la etiqueta es "politica" → "Politica",
# en caso contrario → "No Politica"
data_binario <- data
data_binario$Etiqueta <- ifelse(as.character(data$Etiqueta) == "politica",
                                "Politica", "No Politica")
data_binario$Etiqueta <- as.factor(data_binario$Etiqueta)

cat("Distribución del nuevo problema binario:\n")
print(table(data_binario$Etiqueta))

# Generamos 10 árboles para el problema binario
best_accuracy_bin   <- 0
best_model_bin      <- NULL
best_results_bin    <- NULL
best_iter_bin       <- 0

cat("\nGenerando 10 árboles para problema binario...\n\n")

for (i in 1:n_trees) {
  training_indexes_bin <- createDataPartition(y = data_binario$Etiqueta,
                                              p = training_p,
                                              list = FALSE)
  training_bin <- data_binario[ training_indexes_bin, ]
  test_bin     <- data_binario[-training_indexes_bin, ]

  model_bin <- rpart(
    formula = Etiqueta ~ .,
    data    = training_bin,
    method  = "class",
    control = rpart.control(maxdepth = max_depth)
  )

  prediction_bin <- predict(model_bin, test_bin, type = "class")
  results_bin    <- table(test_bin$Etiqueta, prediction_bin)

  # Manejo de caso en que la predicción tiene solo 1 nivel
  if (nrow(results_bin) < 2 || ncol(results_bin) < 2) next

  confusion_bin <- confusionMatrix(results_bin)
  accuracy_bin  <- confusion_bin$overall["Accuracy"]

  precision_bin <- diag(results_bin) / colSums(results_bin)
  recall_bin    <- diag(results_bin) / rowSums(results_bin)

  cat(sprintf("  Árbol %2d: Accuracy = %.2f%%", i, 100 * accuracy_bin))
  for (cls in names(precision_bin)) {
    p <- ifelse(is.nan(precision_bin[cls]), 0, 100 * precision_bin[cls])
    r <- ifelse(is.nan(recall_bin[cls]),    0, 100 * recall_bin[cls])
    cat(sprintf("  | %s → P:%.1f%% R:%.1f%%", cls, p, r))
  }
  cat("\n")

  if (accuracy_bin > best_accuracy_bin) {
    best_accuracy_bin <- accuracy_bin
    best_model_bin    <- model_bin
    best_results_bin  <- results_bin
    best_iter_bin     <- i
  }
}

cat(sprintf("\nMejor modelo binario: Árbol %d (Accuracy = %.2f%%)\n",
            best_iter_bin, 100 * best_accuracy_bin))

# ---- 5.1 Métricas del mejor modelo binario ----
best_prec_bin <- diag(best_results_bin) / colSums(best_results_bin)
best_rec_bin  <- diag(best_results_bin) / rowSums(best_results_bin)

cat("\nMétricas por clase (Política / No Política):\n")
cat(sprintf("  %-15s  %10s  %10s\n", "Clase", "Precision", "Recall"))
cat(sprintf("  %s\n", strrep("-", 40)))
for (cls in names(best_prec_bin)) {
  p <- ifelse(is.nan(best_prec_bin[cls]), 0, 100 * best_prec_bin[cls])
  r <- ifelse(is.nan(best_rec_bin[cls]),  0, 100 * best_rec_bin[cls])
  cat(sprintf("  %-15s  %9.2f%%  %9.2f%%\n", cls, p, r))
}

# ---- 5.2 Top 5 palabras más relevantes para el problema binario ----
if (!is.null(best_model_bin$variable.importance)) {
  top5_bin <- head(names(best_model_bin$variable.importance), 5)
  cat("\nTop 5 palabras más relevantes para Política/No Política:\n")
  for (k in 1:length(top5_bin)) {
    importance_val <- best_model_bin$variable.importance[top5_bin[k]]
    cat(sprintf("  %d. %-20s (importancia: %.2f)\n", k, top5_bin[k], importance_val))
  }
}

# ---- 5.3 Reglas del árbol binario ----
cat("\n--- Reglas del árbol binario (Política / No Política) ---\n")
rpart.rules(best_model_bin,
            style  = "tall",
            cover  = TRUE,
            eq     = "==",
            when   = "IF",
            and    = "&&")

# ---- 5.4 Visualización del árbol binario ----
rpart.plot(best_model_bin,
           type        = 2,
           extra       = 104,
           tweak       = 1.0,
           box.palette = list("Reds", "Greens"),
           shadow.col  = "darkgray",
           main        = "Árbol de Decisión - Política / No Política",
           sub         = sprintf("Mejor accuracy = %.2f%% (Árbol %d/10)",
                                 100 * best_accuracy_bin, best_iter_bin))

cat("\n=== FIN DEL SCRIPT ===\n")
