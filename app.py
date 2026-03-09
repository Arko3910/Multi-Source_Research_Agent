import os
import gradio as gr
from agent import run_research_agent
from qa import build_report_vectorstore, query_report

# ── Session State ────────────────────────────────────────────────────────────
session = {"report": None, "vectorstore": None, "topic": None}


def run_research(topic, progress=gr.Progress()):
    if not topic.strip():
        return "⚠️ Enter a research topic first.", "", gr.update(visible=False)

    session["report"] = None
    session["vectorstore"] = None
    session["topic"] = topic

    progress(0.1, desc="Initializing agent...")
    result = run_research_agent(topic, progress)

    if result.get("error"):
        return f"❌ Error: {result['error']}", "", gr.update(visible=False)

    report = result["report"]
    sources_md = "\n".join(f"- {s}" for s in result.get("sources", []))

    session["report"] = report
    session["vectorstore"] = build_report_vectorstore(report, topic)

    return report, sources_md, gr.update(visible=True)


def answer_followup(question, history):
    if not question.strip():
        return history, ""

    if session["vectorstore"] is None:
        history.append((question, "⚠️ Run a research query first before asking follow-up questions."))
        return history, ""

    result = query_report(session["vectorstore"], question)
    history.append((question, result["answer"]))
    return history, ""


def clear_session():
    session["report"] = None
    session["vectorstore"] = None
    session["topic"] = None
    return "", "", [], gr.update(visible=False), ""


# ── Custom CSS ───────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --border: #1e1e2e;
    --accent: #7c6af7;
    --accent2: #e879a0;
    --text: #e2e2f0;
    --muted: #6b6b8a;
    --success: #4ade80;
    --mono: 'Space Mono', monospace;
    --sans: 'Syne', sans-serif;
}

body, .gradio-container {
    background: var(--bg) !important;
    font-family: var(--sans) !important;
    color: var(--text) !important;
}

.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }

.header-wrap {
    border-bottom: 1px solid var(--border);
    padding: 2rem 0 1.5rem 0;
    margin-bottom: 1.5rem;
    position: relative;
}
.header-wrap::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), var(--accent2), transparent);
}
.header-title {
    font-family: var(--sans);
    font-weight: 800;
    font-size: 2.2rem;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #fff 40%, var(--accent));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
}
.header-sub {
    color: var(--muted);
    font-family: var(--mono);
    font-size: 0.75rem;
    letter-spacing: 0.08em;
    margin-top: 0.4rem;
    text-transform: uppercase;
}

textarea, input[type="text"] {
    background: #0d0d14 !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: var(--mono) !important;
    font-size: 0.875rem !important;
    border-radius: 6px !important;
}
textarea:focus, input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(124,106,247,0.15) !important;
    outline: none !important;
}

button.primary {
    background: var(--accent) !important;
    border: none !important;
    color: #fff !important;
    font-family: var(--sans) !important;
    font-weight: 600 !important;
    border-radius: 6px !important;
    transition: all 0.2s !important;
}
button.primary:hover {
    background: #6b5ce7 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(124,106,247,0.35) !important;
}
button.secondary {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--muted) !important;
    font-family: var(--mono) !important;
    font-size: 0.75rem !important;
    border-radius: 6px !important;
}
button.secondary:hover {
    border-color: var(--accent2) !important;
    color: var(--accent2) !important;
}

.chatbot { background: #0d0d14 !important; border: 1px solid var(--border) !important; border-radius: 8px !important; }

label span, .label-wrap span {
    font-family: var(--mono) !important;
    font-size: 0.7rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    color: var(--muted) !important;
}

.section-tag {
    font-family: var(--mono);
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--accent);
    border-left: 2px solid var(--accent);
    padding-left: 0.6rem;
    margin-bottom: 0.75rem;
}

footer { display: none !important; }
"""

# ── UI Layout ────────────────────────────────────────────────────────────────
# Gradio 6.0: css and theme moved to launch(), not Blocks()
with gr.Blocks(title="Research Agent") as demo:

    gr.HTML("""
    <div class="header-wrap">
        <h1 class="header-title">Research Agent</h1>
        <p class="header-sub">Search → Synthesize → QA &nbsp;|&nbsp; Powered by LangChain · Groq · FAISS</p>
    </div>
    """)

    with gr.Row(equal_height=False):

        with gr.Column(scale=1, min_width=300):
            gr.HTML('<div class="section-tag">01 — Research Query</div>')
            topic_input = gr.Textbox(
                placeholder="e.g. 'Impact of LLMs on software engineering jobs in 2025'",
                label="Research Topic",
                lines=3
            )
            research_btn = gr.Button("⚡ Run Research Agent", variant="primary")
            clear_btn = gr.Button("↺ Clear Session", variant="secondary")

            gr.HTML('<div class="section-tag" style="margin-top:1.5rem">02 — Sources Used</div>')
            sources_output = gr.Markdown(
                value="_Sources will appear here after research._",
                elem_classes=["sources-box"]
            )

            gr.HTML("""
            <div style="margin-top:1.5rem; padding:1rem; background:#0d0d14; border:1px solid #1e1e2e; border-radius:8px;">
                <div class="section-tag">How It Works</div>
                <div style="font-family:'Space Mono',monospace; font-size:0.72rem; color:#6b6b8a; line-height:2;">
                    1. Agent searches multiple web sources<br>
                    2. Synthesizes a structured report<br>
                    3. Indexes report into FAISS<br>
                    4. You QA the report with follow-ups<br><br>
                    <span style="color:#4ade80">Stack:</span> LangChain · Groq (Llama 3.3) · FAISS · Serper API
                </div>
            </div>
            """)

        with gr.Column(scale=2):
            gr.HTML('<div class="section-tag">03 — Synthesized Report</div>')
            report_output = gr.Markdown(
                value="_Your research report will appear here._",
                elem_classes=["report-box"]
            )

            with gr.Column(visible=False) as qa_section:
                gr.HTML('<div class="section-tag" style="margin-top:1.5rem">04 — Ask Follow-Up Questions</div>')
                # Gradio 6.0: bubble_full_width removed from Chatbot
                chatbot = gr.Chatbot(
                    label="",
                    height=300,
                    elem_classes=["chatbot"]
                )
                with gr.Row():
                    qa_input = gr.Textbox(
                        placeholder="Ask anything about the report...",
                        label="",
                        scale=5,
                        lines=1
                    )
                    qa_btn = gr.Button("Ask →", variant="primary", scale=1)

    research_btn.click(
        fn=run_research,
        inputs=[topic_input],
        outputs=[report_output, sources_output, qa_section]
    )
    qa_btn.click(fn=answer_followup, inputs=[qa_input, chatbot], outputs=[chatbot, qa_input])
    qa_input.submit(fn=answer_followup, inputs=[qa_input, chatbot], outputs=[chatbot, qa_input])
    clear_btn.click(fn=clear_session, inputs=[], outputs=[report_output, sources_output, chatbot, qa_section, topic_input])

if __name__ == "__main__":
    # Gradio 6.0: css and theme passed here
    demo.launch(share=False, css=CSS)