"""Gradio UI for KnowledgeBridge AI (notebook cells 88–95).

Run:  python -m app.ui      (or the "Run Gradio app" config in VS Code)
"""

from __future__ import annotations

import inspect
import logging

import gradio as gr

from knowledgebridge import __version__
from knowledgebridge.config import get_settings
from knowledgebridge.rag import KnowledgeBridge

log = logging.getLogger("knowledgebridge.ui")

APP_CSS = """
.gradio-container { max-width: 1250px !important; margin: auto !important; font-family: Arial, sans-serif; }
#app-header { background: linear-gradient(120deg, #142b43, #20566e); padding: 28px; border-radius: 12px; margin-bottom: 15px; }
#app-header h1 { color: white !important; margin: 0; font-size: 32px; }
#app-header p { color: #dbeafe !important; margin-top: 8px; }
.stat-card { padding: 22px; border: 1px solid #94a3b8; border-radius: 12px; text-align: center; }
.stat-number { font-size: 36px; font-weight: bold; color: #168b8b; }
.stat-label { font-size: 15px; margin-top: 5px; }
#app-footer { text-align: center; font-size: 12px; opacity: 0.75; padding: 15px; }
"""

EXAMPLES = [
    ["What does error E1001 mean?"],
    ["Who is the point of contact for Cedar Ridge Group?"],
    ["What happened in service request SR-26005?"],
    ["How did we previously handle a connection timeout issue and who should I contact?"],
    ["What does error E9999 mean?"],
]


def stat_card(number, label) -> str:
    return f'<div class="stat-card"><div class="stat-number">{number}</div><div class="stat-label">{label}</div></div>'


def format_sources(sources: list[dict]) -> str:
    if not sources:
        return "No relevant sources were retrieved."
    lines = ["### Retrieved Knowledge Sources"]
    lines += [f"- **{s['source_id']}**: {s['source']}" for s in sources]
    lines.append("\n*These are retrieved references, not verified claim-level citations.*")
    return "\n".join(lines)


def format_metrics(r: dict) -> str:
    return f"""
### Response Performance

| Metric | Value |
|---|---|
| Model | {r.get('model', 'N/A')} |
| Total response time | {r.get('response_time', 0)} sec |
| Retrieval time | {r.get('retrieval_time', 'N/A')} |
| Generation time | {r.get('generation_time', 'N/A')} |
| Input tokens | {r.get('input_tokens', 'N/A')} |
| Output tokens | {r.get('output_tokens', 'N/A')} |
| Tokens per second | {r.get('tokens_per_second', 'N/A')} |
| Retrieved sources | {len(r.get('sources', []))} |
| LLM invoked | {r.get('llm_used', False)} |
| Citation check | {r.get('citation_check', 'N/A')} |
"""


def build_app(kb: KnowledgeBridge) -> tuple[gr.Blocks, dict]:
    stats = kb.stats()
    settings = kb.settings

    def respond(question, history):
        question = (question or "").strip()
        history = history or []
        if not question:
            return "", history, gr.update(), gr.update()
        try:
            result = kb.ask(question)
            answer, sources_md, metrics_md = result["answer"], format_sources(result["sources"]), format_metrics(result)
        except Exception as err:  # surface a friendly error, log the real one
            log.exception("Error answering question")
            answer = f"An application error occurred: `{type(err).__name__}`. Check the terminal logs."
            sources_md, metrics_md = "", ""
        history = history + [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        return "", history, sources_md, metrics_md

    # Gradio 4/5 take theme/css on Blocks; Gradio 6 moved them to launch(). Support both.
    theme = gr.themes.Soft(primary_hue="teal", secondary_hue="slate")
    blocks_kwargs, launch_kwargs = {"title": "KnowledgeBridge AI"}, {}
    launch_params = inspect.signature(gr.Blocks.launch).parameters
    for key, value in {"theme": theme, "css": APP_CSS}.items():
        (launch_kwargs if key in launch_params else blocks_kwargs)[key] = value

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML('<div id="app-header"><h1>KnowledgeBridge AI</h1><p>Organizational Knowledge &amp; Intelligence Assistant</p></div>')

        with gr.Tabs() as tabs:
            with gr.Tab("Home", id=0):
                gr.Markdown(
                    "## Preserving Knowledge. Empowering Operations.\n\n"
                    "KnowledgeBridge AI supports organizational continuity, knowledge transfer and application "
                    "support by making historical organizational knowledge accessible through natural-language questions."
                )
                gr.Markdown("### Knowledge Base Overview")
                with gr.Row():
                    gr.HTML(stat_card(stats["emails"], "Historical Emails"))
                    gr.HTML(stat_card(stats["service_requests"], "Service Requests"))
                    gr.HTML(stat_card(stats["error_codes"], "Error References"))
                    gr.HTML(stat_card(stats["organization_contacts"], "Organization Contacts"))
                gr.Markdown(
                    "### Application Capabilities\n"
                    "- **Historical incident discovery:** find previous service requests and how they were handled\n"
                    "- **Application troubleshooting:** error descriptions, possible causes and documented actions\n"
                    "- **Organization contact discovery:** the right point of contact for an application issue\n"
                    "- **Knowledge transfer:** preserve organizational knowledge across staff transitions"
                )
                open_assistant = gr.Button("Open Knowledge Assistant", variant="primary")

            with gr.Tab("Knowledge Assistant", id=1):
                with gr.Row():
                    with gr.Column(scale=3):
                        chat_kwargs = {"label": "KnowledgeBridge AI", "height": 500}
                        if "type" in inspect.signature(gr.Chatbot).parameters:
                            chat_kwargs["type"] = "messages"
                        chatbot = gr.Chatbot(**chat_kwargs)
                        question = gr.Textbox(placeholder="Enter your organizational knowledge question...", label="Your Question", lines=2)
                        with gr.Row():
                            submit = gr.Button("Ask KnowledgeBridge", variant="primary")
                            clear = gr.Button("Clear Conversation")
                        gr.Examples(examples=EXAMPLES, inputs=question)
                    with gr.Column(scale=2):
                        with gr.Accordion("Retrieved Knowledge Sources", open=True):
                            sources_out = gr.Markdown("Sources will appear here.")
                        with gr.Accordion("Response Performance", open=True):
                            metrics_out = gr.Markdown("Performance metrics will appear here.")

            with gr.Tab("About", id=2):
                gr.Markdown(f"""
## About KnowledgeBridge AI

A proof-of-concept Retrieval-Augmented Generation (RAG) application for organizational knowledge management.

| Component | Technology |
|---|---|
| Language | Python |
| Generative LLM | {getattr(kb.llm, 'name', settings.llm_model)} |
| Embedding model | {settings.embedding_model.split('/')[-1]} |
| Structured database | SQLite |
| Vector database | ChromaDB |
| Retrieval | Hybrid (exact identifier lookup + semantic search) |
| User interface | Gradio |
| Hosting | Local |

**Pipeline:** Question → Query analysis → Hybrid retrieval → Context assembly → LLM generation → Citation check → Response

**Current limitations:** synthetic demonstration data; single-turn questions (no conversation memory);
no authentication; systematic evaluation and security testing planned for the next version.

**Version:** {__version__}
""")

        open_assistant.click(fn=lambda: gr.Tabs(selected=1), outputs=tabs)
        io = dict(fn=respond, inputs=[question, chatbot], outputs=[question, chatbot, sources_out, metrics_out])
        submit.click(**io)
        question.submit(**io)
        clear.click(
            fn=lambda: ("", [], "Sources will appear here.", "Performance metrics will appear here."),
            outputs=[question, chatbot, sources_out, metrics_out],
        )
        gr.HTML(f'<div id="app-footer">KnowledgeBridge AI | v{__version__} | Synthetic Demonstration Data | Read-only Knowledge Assistance</div>')

    return demo, launch_kwargs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()

    from knowledgebridge.ingest.pipeline import build_index, index_exists

    kb_kwargs = {}
    if not index_exists(settings):
        log.info("No index found — building it from %s (one-time, ~1 min)", settings.data_zip)
        from knowledgebridge.embeddings import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(settings.embedding_model)
        log.info("Index built: %s", build_index(settings, embedder))
        kb_kwargs["embedder"] = embedder

    kb = KnowledgeBridge(settings, **kb_kwargs)

    llm = kb.llm
    if hasattr(llm, "health") and not llm.health():
        log.warning(
            "Ollama model '%s' not reachable at %s. Start Ollama and run `ollama pull %s`.",
            settings.llm_model, settings.ollama_url, settings.llm_model,
        )

    demo, launch_kwargs = build_app(kb)
    demo.queue().launch(server_name=settings.host, server_port=settings.port, **launch_kwargs)


if __name__ == "__main__":
    main()
