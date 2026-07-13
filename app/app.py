"""
Gradio UI for the AI game-chat moderator.

Three tabs:
    1. Análisis individual  – moderate a single message with full detail.
    2. Simulador de chat     – moderate messages one-by-one in a live chat view.
    3. Análisis por lotes    – moderate many messages at once + summary + CSV.

Run locally:            python app/app.py
Force demo (no models):  MODERATOR_MOCK=1 python app/app.py
On Kaggle (real models): see README.md — `demo.launch(share=True)`.
"""

from __future__ import annotations

import io
import os

import gradio as gr
import pandas as pd

import pipeline as pl

# --------------------------------------------------------------------------- #
# Presentation helpers
# --------------------------------------------------------------------------- #
ACTION_META = {
    "permitir": ("✅", "Permitir", "#16a34a"),
    "advertir": ("⚠️", "Advertir", "#d97706"),
    "silenciar": ("🔇", "Silenciar", "#ea580c"),
    "bloquear": ("⛔", "Bloquear", "#dc2626"),
    "revision_humana": ("🧑‍⚖️", "Revisión humana", "#7c3aed"),
}

TOX_META = {
    "baja": ("#16a34a", "Baja"),
    "media": ("#d97706", "Media"),
    "alta": ("#dc2626", "Alta"),
}

EXAMPLES = [
    "te voy a reportar si sigues jugando así de mal, inútil",
    "nice play, let's push mid together",
    "qual é a melhor estratégia para o próximo round?",
    "GRATIS!! entra a www.regalo-skins.com y reclama tu premio",
    "gg wp equipo, bien jugado ese último round 😄",
    "no me funciona el micrófono, ¿cómo lo configuro?",
]


def _action_badge(accion: str) -> str:
    emoji, label, color = ACTION_META.get(accion, ("❔", accion, "#64748b"))
    return (
        f'<span style="display:inline-block;padding:4px 12px;border-radius:999px;'
        f'background:{color};color:#fff;font-weight:600;font-size:0.9rem;">'
        f"{emoji} {label}</span>"
    )


def _decision_card(result: dict) -> str:
    decision = result["decision"]
    accion = decision["accion"]
    emoji, label, color = ACTION_META.get(accion, ("❔", accion, "#64748b"))
    nivel = result["nivel_toxicidad"]
    tox_color, tox_label = TOX_META.get(nivel, ("#64748b", nivel))
    tox_pct = int(round(result["toxicidad"] * 100))

    return f"""
<div style="border:1px solid rgba(148,163,184,.35);border-radius:14px;overflow:hidden;
            font-family:system-ui,-apple-system,sans-serif;">
  <div style="background:{color};color:#fff;padding:16px 20px;">
    <div style="font-size:.8rem;letter-spacing:.05em;text-transform:uppercase;opacity:.9;">
      Acción recomendada</div>
    <div style="font-size:1.6rem;font-weight:700;margin-top:2px;">{emoji}&nbsp;{label}</div>
  </div>
  <div style="padding:16px 20px;display:flex;gap:24px;flex-wrap:wrap;">
    <div>
      <div style="font-size:.75rem;color:#94a3b8;text-transform:uppercase;">Tipo</div>
      <div style="font-weight:600;">{result['tipo_mensaje']}</div>
    </div>
    <div>
      <div style="font-size:.75rem;color:#94a3b8;text-transform:uppercase;">Toxicidad</div>
      <div style="font-weight:600;color:{tox_color};">{tox_label} · {tox_pct}%</div>
    </div>
    <div>
      <div style="font-size:.75rem;color:#94a3b8;text-transform:uppercase;">Sentimiento</div>
      <div style="font-weight:600;">{result['sentimiento']}</div>
    </div>
  </div>
  <div style="padding:0 20px 16px;">
    <div style="height:8px;border-radius:999px;background:rgba(148,163,184,.25);overflow:hidden;">
      <div style="height:100%;width:{tox_pct}%;background:{tox_color};"></div>
    </div>
  </div>
  <div style="padding:12px 20px;border-top:1px solid rgba(148,163,184,.25);
              font-size:.92rem;color:#cbd5e1;background:rgba(148,163,184,.06);">
    💬 {decision['explicacion']}
  </div>
</div>
"""


def _categories_df(result: dict) -> pd.DataFrame:
    rows = result.get("todas_las_categorias") or []
    if not rows:
        return pd.DataFrame(columns=["categoria", "score"])
    return pd.DataFrame(rows)


def _translation_md(result: dict, do_translate: bool) -> str:
    if not do_translate:
        return "_Traducción desactivada._"
    trad = result.get("traduccion")
    if not trad:
        return "_Sin traducción disponible._"
    detectado = result.get("idioma_detectado")
    prefix = f"**Idioma detectado:** {detectado}\n\n" if detectado else ""
    return f"{prefix}**Traducción:**\n\n> {trad}"


# --------------------------------------------------------------------------- #
# Tab 1 — Análisis individual
# --------------------------------------------------------------------------- #
def run_single(text: str, tolerancia: str, do_translate: bool, idioma_label: str):
    if not text or not text.strip():
        empty = "<div style='padding:16px;color:#f87171;'>⚠️ Escribe un mensaje para analizar.</div>"
        return empty, "_Sin datos._", pd.DataFrame(columns=["categoria", "score"]), {}

    target = pl.IDIOMAS.get(idioma_label, "en")
    result = pl.analyze(text, tolerancia, target, do_translate)

    return (
        _decision_card(result),
        _translation_md(result, do_translate),
        _categories_df(result),
        result,
    )


# --------------------------------------------------------------------------- #
# Tab 2 — Simulador de chat
# --------------------------------------------------------------------------- #
def run_chat(message: str, history: list, tolerancia: str, do_translate: bool, idioma_label: str):
    if not message or not message.strip():
        return history, ""

    target = pl.IDIOMAS.get(idioma_label, "en")
    result = pl.analyze(message, tolerancia, target, do_translate)
    decision = result["decision"]
    emoji, label, color = ACTION_META.get(decision["accion"], ("❔", decision["accion"], "#64748b"))
    tox_pct = int(round(result["toxicidad"] * 100))

    verdict = (
        f"{emoji} **{label}**  \n"
        f"`tipo:` {result['tipo_mensaje']} · `toxicidad:` {tox_pct}% "
        f"({result['nivel_toxicidad']}) · `sentimiento:` {result['sentimiento']}  \n"
        f"_{decision['explicacion']}_"
    )
    if do_translate and result.get("traduccion"):
        verdict += f"\n\n🌐 {result['traduccion']}"

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": verdict},
    ]
    return history, ""


# --------------------------------------------------------------------------- #
# Tab 3 — Análisis por lotes
# --------------------------------------------------------------------------- #
def _read_messages(raw_text: str, file_obj) -> list[str]:
    messages: list[str] = []
    if raw_text and raw_text.strip():
        messages.extend(line.strip() for line in raw_text.splitlines() if line.strip())
    if file_obj is not None:
        path = file_obj.name if hasattr(file_obj, "name") else file_obj
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                content = fh.read()
            if path.lower().endswith(".csv"):
                # take the first column of each row
                for line in content.splitlines():
                    cell = line.split(",")[0].strip().strip('"')
                    if cell:
                        messages.append(cell)
            else:
                messages.extend(l.strip() for l in content.splitlines() if l.strip())
        except Exception:
            pass
    return messages


def run_batch(raw_text: str, file_obj, tolerancia: str, do_translate: bool, idioma_label: str):
    messages = _read_messages(raw_text, file_obj)
    if not messages:
        return (
            pd.DataFrame(columns=["mensaje", "tipo", "toxicidad", "sentimiento", "accion"]),
            "<div style='padding:12px;color:#f87171;'>⚠️ No hay mensajes para analizar.</div>",
            None,
        )

    target = pl.IDIOMAS.get(idioma_label, "en")
    rows = []
    for msg in messages:
        try:
            r = pl.analyze(msg, tolerancia, target, do_translate)
            row = {
                "mensaje": msg,
                "tipo": r["tipo_mensaje"],
                "toxicidad": r["toxicidad"],
                "nivel": r["nivel_toxicidad"],
                "sentimiento": r["sentimiento"],
                "accion": r["decision"]["accion"],
                "explicacion": r["decision"]["explicacion"],
            }
            if do_translate:
                row["traduccion"] = r.get("traduccion")
            rows.append(row)
        except Exception as exc:  # keep going on a bad row
            rows.append({"mensaje": msg, "tipo": "error", "toxicidad": None,
                         "nivel": None, "sentimiento": None, "accion": str(exc),
                         "explicacion": ""})

    df = pd.DataFrame(rows)

    # summary counts per action
    counts = df["accion"].value_counts().to_dict()
    chips = "".join(
        f'<span style="display:inline-block;margin:3px;padding:4px 10px;border-radius:999px;'
        f'background:{ACTION_META.get(a, ("", "", "#64748b"))[2]};color:#fff;font-size:.85rem;">'
        f'{ACTION_META.get(a, ("❔", a, ""))[0]} {ACTION_META.get(a, ("", a, ""))[1]}: {n}</span>'
        for a, n in counts.items()
    )
    try:
        avg_tox = round(df["toxicidad"].dropna().mean() * 100)
    except Exception:
        avg_tox = 0
    summary = (
        f'<div style="padding:12px 4px;font-family:system-ui;">'
        f'<b>{len(df)}</b> mensajes analizados · toxicidad media <b>{avg_tox}%</b><br>{chips}</div>'
    )

    # write CSV for download
    out_path = os.path.join(
        os.environ.get("TMPDIR", "/tmp"), "moderacion_resultados.csv"
    )
    df.to_csv(out_path, index=False)

    return df, summary, out_path


# --------------------------------------------------------------------------- #
# Build the interface
# --------------------------------------------------------------------------- #
def build_demo() -> gr.Blocks:
    mode, status_msg = pl.backend_info()
    banner_color = "#7c3aed" if mode == "mock" else "#0891b2"
    banner_label = "MODO DEMO (mock)" if mode == "mock" else "MODELOS REALES"

    with gr.Blocks(title="Moderador de Chat Gamer con IA") as demo:
        gr.HTML(
            f"""
<div style="text-align:center;padding:8px 0 4px;">
  <h1 style="margin:0;font-size:1.8rem;">🎮 Moderador de Chat Gamer con IA</h1>
  <p style="margin:6px 0 0;color:#94a3b8;">
    Traducción · Toxicidad · Sentimiento · Clasificación · Decisión de moderación
  </p>
  <div style="margin-top:10px;">
    <span style="background:{banner_color};color:#fff;padding:3px 12px;border-radius:999px;
                 font-size:.8rem;font-weight:600;">{banner_label}</span>
  </div>
  <p style="margin:8px auto 0;max-width:640px;color:#94a3b8;font-size:.85rem;">{status_msg}</p>
</div>
"""
        )

        # shared controls
        with gr.Row():
            tolerancia = gr.Radio(
                pl.TOLERANCIAS, value="medio", label="Tolerancia de la comunidad",
                info="estricto = escala la severidad · flexible = la relaja",
            )
            with gr.Column():
                do_translate = gr.Checkbox(value=False, label="Traducir mensaje")
                idioma = gr.Dropdown(
                    list(pl.IDIOMAS.keys()), value="Inglés (en)",
                    label="Idioma destino", interactive=True,
                )

        with gr.Tabs():
            # ---------------- Tab 1: individual ---------------- #
            with gr.Tab("🔍 Análisis individual"):
                with gr.Row():
                    with gr.Column(scale=1):
                        text_in = gr.Textbox(
                            label="Mensaje", lines=4,
                            placeholder="Escribe o pega un mensaje del chat…",
                        )
                        analyze_btn = gr.Button("Moderar mensaje", variant="primary")
                        gr.Examples(EXAMPLES, inputs=text_in, label="Ejemplos")
                    with gr.Column(scale=1):
                        card_out = gr.HTML(label="Decisión")
                        trad_out = gr.Markdown()
                with gr.Accordion("Ver detalle (categorías y datos crudos)", open=False):
                    cats_out = gr.Dataframe(
                        headers=["categoria", "score"], label="Confianza por categoría",
                        interactive=False, wrap=True,
                    )
                    json_out = gr.JSON(label="Resultado completo")

                analyze_btn.click(
                    run_single,
                    inputs=[text_in, tolerancia, do_translate, idioma],
                    outputs=[card_out, trad_out, cats_out, json_out],
                )
                text_in.submit(
                    run_single,
                    inputs=[text_in, tolerancia, do_translate, idioma],
                    outputs=[card_out, trad_out, cats_out, json_out],
                )

            # ---------------- Tab 2: chat ---------------- #
            with gr.Tab("💬 Simulador de chat"):
                gr.Markdown(
                    "Simula un chat en vivo: cada mensaje se modera y se añade al historial."
                )
                chatbot = gr.Chatbot(height=380, label="Chat moderado")
                with gr.Row():
                    chat_in = gr.Textbox(
                        placeholder="Envía un mensaje como jugador…",
                        show_label=False, scale=5,
                    )
                    send_btn = gr.Button("Enviar", variant="primary", scale=1)
                clear_btn = gr.Button("Limpiar chat")

                send_btn.click(
                    run_chat,
                    inputs=[chat_in, chatbot, tolerancia, do_translate, idioma],
                    outputs=[chatbot, chat_in],
                )
                chat_in.submit(
                    run_chat,
                    inputs=[chat_in, chatbot, tolerancia, do_translate, idioma],
                    outputs=[chatbot, chat_in],
                )
                clear_btn.click(lambda: [], outputs=chatbot)

            # ---------------- Tab 3: batch ---------------- #
            with gr.Tab("📦 Análisis por lotes"):
                gr.Markdown(
                    "Pega varios mensajes (uno por línea) o sube un archivo `.txt`/`.csv`."
                )
                with gr.Row():
                    batch_text = gr.Textbox(
                        label="Mensajes (uno por línea)", lines=8,
                        placeholder="mensaje 1\nmensaje 2\nmensaje 3…",
                    )
                    batch_file = gr.File(
                        label="…o sube un archivo", file_types=[".txt", ".csv"],
                    )
                batch_btn = gr.Button("Analizar lote", variant="primary")
                batch_summary = gr.HTML()
                batch_df = gr.Dataframe(label="Resultados", interactive=False, wrap=True)
                batch_download = gr.File(label="Descargar CSV")

                batch_btn.click(
                    run_batch,
                    inputs=[batch_text, batch_file, tolerancia, do_translate, idioma],
                    outputs=[batch_df, batch_summary, batch_download],
                )

        gr.HTML(
            '<p style="text-align:center;color:#64748b;font-size:.8rem;margin-top:12px;">'
            "Proyecto AI-game-moderator · UI en Gradio</p>"
        )

    return demo


demo = build_demo()


if __name__ == "__main__":
    # On Kaggle a public share link is needed; locally we bind to localhost.
    on_kaggle = os.path.isdir("/kaggle") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
    demo.queue().launch(
        share=on_kaggle or os.environ.get("GRADIO_SHARE") == "1",
        server_name="0.0.0.0" if on_kaggle else "127.0.0.1",
        server_port=int(os.environ.get("GRADIO_PORT", "7860")),
        theme=gr.themes.Soft(),
    )
