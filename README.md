# 🎮 AI Game Moderator

Moderador de chat para videojuegos basado en IA. Analiza un mensaje y recomienda
una acción de moderación combinando cuatro módulos:

| Módulo | Archivo | Qué hace |
|---|---|---|
| Traducción | `src/traduccion.py` | Detecta el idioma y traduce entre `en` / `es` / `pt` (NLLB-200). |
| Toxicidad + Sentimiento | `src/toxicidad_sentimiento.py` | Score de toxicidad `0.0–1.0` y sentimiento (XLM-RoBERTa). |
| Clasificación | `src/clasificacion_reglas.py` | Clasifica el tipo de mensaje (zero-shot XLM-RoBERTa). |
| Lógica de decisión | `src/logica_decision.py` | Decide la acción según tipo, toxicidad y tolerancia. |

**Acciones posibles:** `permitir` · `advertir` · `silenciar` · `bloquear` · `revision_humana`.
La **tolerancia** de la comunidad (`estricto` / `medio` / `flexible`) escala o
relaja la severidad de la acción base.

---

## 🖥️ Interfaz (Gradio)

La UI está en [`app/app.py`](app/app.py) y tiene tres pestañas:

- **🔍 Análisis individual** — modera un mensaje y muestra la decisión, toxicidad,
  sentimiento, categorías y datos crudos, con traducción opcional.
- **💬 Simulador de chat** — modera mensajes uno a uno en una vista de chat en vivo.
- **📦 Análisis por lotes** — pega varios mensajes o sube un `.txt`/`.csv`, obtén
  una tabla de resultados, un resumen y un CSV descargable.

### Dos backends automáticos

- **`real`** — usa los modelos reales de Hugging Face (`src/`).
- **`mock`** — simula solo la parte de IA con heurísticas por palabras clave, pero
  ejecuta las **reglas de decisión reales** del proyecto. Sirve para probar la
  interfaz sin descargar modelos.

El backend se elige solo: si `torch` + `transformers` están disponibles corre
`real`; si no, cae a `mock`. Puedes forzarlo con la variable de entorno
`MODERATOR_MOCK` (`1` = mock, `0` = real).

---

## ▶️ Ejecución local

> ⚠️ **Nota de hardware:** ejecutar los modelos reales requiere ~7 GB de descarga
> y bastante RAM; sin GPU NVIDIA la inferencia (sobre todo el zero-shot
> `xlm-roberta-large`) es lenta. Si tu equipo es limitado, usa **Kaggle** (abajo)
> o el modo `mock` para la interfaz.

**Modo demo (rápido, sin modelos):**

```bash
python -m venv .venv-ui
source .venv-ui/bin/activate
pip install gradio pandas
MODERATOR_MOCK=1 python app/app.py
# abre http://127.0.0.1:7860
```

**Modo real (descarga modelos la primera vez):**

```bash
python -m venv .venv        # usa Python 3.10–3.12 (torch aún no soporta 3.14)
source .venv/bin/activate
pip install -r requirements.txt
python app/app.py
```

Variables útiles: `GRADIO_PORT` (puerto), `GRADIO_SHARE=1` (link público).

---

## ☁️ Ejecución en Kaggle (recomendado para modelos reales)

Kaggle ofrece GPU T4 gratis, disco amplio y `torch`/`transformers` preinstalados.

1. Sube el repo como *Dataset* o clónalo con `!git clone` en un Notebook.
2. Activa **GPU T4** en *Settings → Accelerator* y enciende *Internet*.
3. En una celda:

```python
!pip install -q gradio lingua-language-detector sentencepiece

import sys
sys.path.insert(0, "/kaggle/working/AI-game-moderator/app")   # ajusta la ruta

from app import demo                 # app.py construye `demo` al importarse
demo.queue().launch(share=True)      # genera un link público *.gradio.live
```

El `if __name__ == "__main__"` de `app/app.py` también detecta Kaggle
automáticamente (`share=True`, `0.0.0.0`) si ejecutas el archivo directamente.

---

## 🧪 Prueba de integración (CLI, sin UI)

```bash
cd src && python prueba_integracion.py
```

Ejecuta el pipeline completo sobre varios mensajes de ejemplo.
