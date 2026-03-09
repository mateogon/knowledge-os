# Knowledge OS - Pending Plan

Este archivo deja solo lo que falta implementar del plan original. La base ya existe:

- proyecto standalone
- libreria propia con `metadata.json`, `source/`, `content/`, `derived/`, `exports/`
- importacion de `epub`, `mobi`, `azw3`, `txt`, `md`
- normalizacion/extraccion EPUB
- chunking intra-capitulo
- embeddings persistidos
- busqueda semantica por item y global
- benchmarks de embeddings y retrieval
- GUI inicial en PyQt6

## Prioridad 1 - GUI / UX

- convertir la GUI actual en una interfaz mas tipo "knowledge workspace"
- mejorar layout y navegacion general
- reemplazar resultados en texto plano por una lista visual con:
  - score
  - snippet
  - libro/documento
  - capitulo o seccion
- abrir detalle completo del chunk al hacer click
- evitar congelamientos con workers para:
  - import
  - embed
  - search
- mostrar estados de progreso reales
- permitir cambiar threshold de busqueda desde la UI

## Prioridad 2 - Explorer real

- pasar de grupos `Books/Documents` a un explorador con carpetas anidadas
- introducir concepto de coleccion o carpeta logica
- permitir mover documentos entre carpetas
- permitir importar dentro de la carpeta seleccionada
- soportar una vista mas parecida a Obsidian:
  - arbol a la izquierda
  - detalle/contenido al centro
  - resultados/panel contextual a la derecha o abajo

## Prioridad 3 - Ingestion mas general

- agregar soporte PDF
- definir estrategia de extraccion PDF:
  - texto completo simple
  - por pagina
  - por bloques/secciones si se puede
- agregar soporte para notas o documentos creados dentro de la app
- permitir importar carpetas completas, no solo archivos individuales

## Prioridad 4 - Search mejorada

- mantener MiniLM como modelo default
- mejorar ranking y presentacion de resultados
- agregar filtros por:
  - tipo de documento
  - autor
  - idioma
  - carpeta/coleccion
- agregar busqueda hibrida:
  - semantica
  - keyword/BM25
- agregar inspeccion manual de resultados para evaluar calidad real

## Prioridad 5 - Export / Curation

- permitir seleccionar resultados/chunks desde la UI
- crear export sets
- exportar a:
  - markdown
  - json
  - zip
- soportar bundles listos para usar en chats o proyectos externos

## Prioridad 6 - Knowledge features

- tags manuales
- agrupacion por temas
- sugerencias de temas o clusters
- labels de clusters
- vista de relaciones entre documentos o chunks

## Prioridad 7 - Robustez

- no romper el entorno Windows/uv/CUDA
- endurecer tests de GUI y search
- mejorar manejo de errores al importar o embebir
- revisar persistencia incremental:
  - re-chunk solo si cambia contenido
  - re-embed solo si cambia chunk o modelo

## Orden recomendado

1. pulir GUI actual
2. explorer con carpetas/colecciones
3. soporte PDF
4. export sets
5. hybrid search
6. clustering/tags/knowledge features

## Default tecnico actual

- embedding model default: `sentence-transformers/all-MiniLM-L6-v2`
- backend local: SQLite
- GUI: PyQt6
- entorno recomendado: Windows + `uv` + PyTorch con CUDA
