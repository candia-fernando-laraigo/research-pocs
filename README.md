# Repositorio de Pruebas de Concepto

Este repositorio compila el estado actual de los módulos de Inteligencia Artificial para **Auditoría de Activos (Visión)** y **Descubrimiento de Intenciones (NLP)**.

---

## 1. Vision Compare (Auditoría de Activos Nestlé)

**Estado:** En POC (Requiere entrenamiento de clasificador)
**Objetivo:** Clasificar automáticamente el estado de vinilos en congeladoras (Válido, Antiguo, Mal Estado).

### Arquitectura (`vision_compare.ipynb`)

Se implementó un pipeline modular de visión moderna:

1. **Detección y Recorte (YOLO / GroundingDINO):**
* Detecta solo la congeladora y descarta el fondo (piso, gente), eliminando ruido.
* Permite detectar objetos sin re-entrenamiento usando prompts de texto (*Zero-Shot*).


2. **Embeddings Visuales (DINOv2):**
* Usa el modelo de Meta `dinov2-base` para extraer "conceptos visuales" (geometría, óxido) en lugar de píxeles.
* Permite agrupar imágenes por similitud visual real, independientemente del ángulo o iluminación.


### Brechas para MVP

* **Conexión Odoo:** Falta script para descargar fotos masivamente desde el ERP.
* **Clasificador:** El sistema actual *agrupa* pero no *etiqueta*. Se debe entrenar un modelo ligero (XGBoost) sobre los embeddings de DINOv2 para predecir: `Válido`, `Antiguo`, `Malo`.
* **Reporte:** Falta generar el Excel final con el score de confianza.

---

## 2. Topic Modeling (Descubrimiento de Intenciones)

**Estado:** Listo para MVP
**Objetivo:** Agrupar mensajes de clientes (WhatsApp/Email) y descubrir sus intenciones sin categorías predefinidas.

### Arquitectura (`semantic_clustering.ipynb`)

Se validó un flujo basado en densidad ("Estado del Arte"):

1. **Vectorización Semántica:** Transforma textos a vectores contextuales usando Transformers (no conteo de palabras).
2. **Reducción (UMAP):** Comprime los vectores para permitir un clustering rápido y preciso.
3. **Descubrimiento Dinámico (HDBSCAN):**
* Encuentra el número real de temas automáticamente.
* Detecta y descarta "Ruido" (spam/mensajes vacíos) como categoría `-1`.


4. **Etiquetas Humanas:** Usa LLMs (GPT/Llama) solo al final para poner nombres legibles a los clusters (ej: "Fallo en Pasarela de Pago").

### Siguientes Pasos (Infraestructura)

* **Migración Asíncrona:** Empaquetar el notebook en un **Worker (Celery/Ray)**. La API Web solo debe devolver un `job_id` para evitar bloqueos y timeouts.