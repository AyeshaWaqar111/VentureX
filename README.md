<div align="center">

# 🚀 VentureX

**AI-powered feasibility research for early-stage B2B software ideas in Lahore, Pakistan**

Five specialist AI agents research your idea, check the market, compare it with real historical cases, run a PKR financial model and deliver a sourced decision report as a PDF.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![LangChain](https://img.shields.io/badge/Agents-LangChain-1C3C3C)
![LangSmith](https://img.shields.io/badge/Tracing%20%26%20Evals-LangSmith-1C3C3C)

</div>

---

## 🎬 Demo video

<!--
  TIP: GitHub plays a video inline only when it is uploaded through GitHub itself.
  1. Open this README.md in the GitHub web editor (pencil icon).
  2. Drag & drop assets/demo.mp4 into the editor.
  3. GitHub inserts a https://github.com/user-attachments/... link. Keep that link here
     and delete the thumbnail link below if you like.
-->

[![Watch the VentureX demo](assets/screenshot-result.jpg)](assets/demo.mp4)

▶️ *Click the image to watch the ~3 minute walkthrough: filling the brief, live agent activity, the final decision, PDF download and follow-up questions.*

---

## 📸 Screenshots

| 1. Venture brief | 2. Live agent activity |
| :---: | :---: |
| ![Venture brief form](assets/screenshot-brief.jpg) | ![Live agent activity](assets/screenshot-live-activity.jpg) |
| Enter the idea, buyer, sector, features and unit economics. Leave unknown numbers blank. | Watch the five agents work in real time, with a full tool log. |

| 3. Decision and scorecard | 4. Follow-up questions |
| :---: | :---: |
| ![Feasibility decision](assets/screenshot-result.jpg) | ![Follow-up chat](assets/screenshot-followup.jpg) |
| Feasibility score, risk level, cited sources and a downloadable PDF. | Ask questions about the saved report, e.g. *"What should my MVP include?"* |

### 📄 Sample PDF report

The app generates a PDF like the one below (example: **DineFlow Lahore**, a restaurant POS idea that scored **70.45 / 100 - Feasible, moderate risk**).

<p align="center">
  <img src="assets/report-preview.png" alt="Sample VentureX PDF report" width="520">
</p>

---

## ✨ Features

- **Scope check first.** The Idea agent extracts the buyer, product, sector and missing details. Ideas outside early-stage B2B software for Lahore businesses stop here.
- **Human review step (optional).** Approve or revise the extracted profile before any research starts.
- **Sourced market research.** Tavily search and page reads. Every finding needs a retrieved source ID and a quotation checked against the evidence.
- **Historical comparisons with RAG.** Similar companies are retrieved from a local case library (`data/cases.json`) and compared with your idea.
- **Deterministic financials.** Revenue, contribution, break-even and downside/base/upside scenarios are calculated in Python, not by the model.
- **Transparent scoring.** Weighted scorecard with citations behind every rationale.
- **Resumable and recoverable.** Interrupted runs continue from the last saved graph step. Failed agents can be retried.
- **Follow-up chat** that uses the saved report as context.
- **Observability.** Every run is traced in LangSmith, with a resumable evaluation suite.

---

## 🧠 How it works

```mermaid
flowchart LR
    A[Brief] --> B[Idea profile and scope check]
    B --> C{Optional approval}
    C --> D[Market research]
    C --> E[Historical research]
    C --> F[Financial analysis]
    D --> G[Risk synthesis]
    E --> G
    F --> G
    G --> H[Scorecard, dashboard and PDF]
```

| Agent | What it does |
| --- | --- |
| **Idea analysis** | Builds a structured profile and checks it is in scope |
| **Market intelligence** | Searches the web (3 searches, 2 page reads max) and returns quoted, source-linked findings |
| **Historical intelligence** | Finds up to 5 similar cases with the `find_cases` tool (SQLite + in-memory vector search) |
| **Financial analysis** | Python calculations for unit economics, break-even and scenarios |
| **Risk evaluation** | Waits for the other three, grades market and differentiation, applies the weights |

### Scoring

| Dimension | Weight | Basis |
| --- | ---: | --- |
| Market feasibility | 35% | Buyer need and demand, competition, opportunity |
| Differentiation | 25% | Value compared with documented competitors |
| Financial feasibility | 40% | 25 points each: positive unit contribution, recurring revenue, base profit, downside profit |

**70 or more:** Feasible · **50 to under 70:** Conditionally feasible · **below 50:** Not feasible.
Historical outcomes inform the discussion but carry no score weight.

---

## 🧰 Tech stack

| Area | Tools |
| --- | --- |
| Agents | LangChain 1.x (middleware, structured output, tool calling) |
| Workflow | LangGraph (parallel branches, interrupts, SQLite checkpoints) |
| LLM gateways | OmniRoute, Groq, OpenAI (selectable, with fallback model) |
| Research | Tavily |
| UI | Streamlit, Plotly |
| Reports | ReportLab (PDF) |
| Validation | Pydantic |
| Tracing and evals | LangSmith |

---

## 📊 Evaluation and tracing (LangSmith)

VentureX is traced end to end and evaluated against reference cases with an LLM judge.

| Experiment | Cases | Result |
| --- | :---: | --- |
| Launch decisions | 8 | Average correctness **0.98** |
| Mixed scope + launch decisions | 10 | Average correctness **0.98**, decision match **1.00** |

Each full assessment takes roughly two minutes and uses about 30-35K tokens.

<details>
<summary><b>Show LangSmith screenshots</b></summary>

**Mixed decisions replay: correctness and decision match**

![Mixed decisions evaluation](assets/langsmith-mixed-decisions-eval.jpg)

**Launch decisions experiment**

![Launch decisions evaluation](assets/langsmith-launch-decisions-eval.jpg)

**Tracing overview: root runs `VentureX / assess` and `VentureX / ask`**

![LangSmith tracing overview](assets/langsmith-tracing-overview.jpg)

**One trace in detail: graph nodes, model calls and tools**

![LangSmith trace detail](assets/langsmith-trace-detail.jpg)

</details>

---

## ⚙️ Getting started

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/ventureX.git
cd ventureX
python -m pip install -r requirements.txt
```

Python 3.13 is recommended.

### 2. Configure your keys

```bash
cp .env.example .env      # on Windows PowerShell: copy .env.example .env
```

Then fill in `.env`:

| Variable | Purpose |
| --- | --- |
| `LLM_BACKEND` | `omniroute`, `groq` or `openai` |
| `OMNIROUTE_API_KEY`, `OMNIROUTE_BASE_URL`, `OMNIROUTE_MODEL` | Your OmniRoute gateway (default `http://127.0.0.1:20128/v1`) |
| `GROQ_API_KEY`, `GROQ_MODEL` | Groq credentials and model |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | OpenAI credentials and model |
| `FALLBACK_MODEL` | Fallback tool-calling model, e.g. `omniroute:groq/openai/gpt-oss-20b` |
| `TAVILY_API_KEY` | Live market research |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Optional tracing |
| `LANGSMITH_API_KEY_FOR_EVAL`, `EVAL_JUDGE_MODEL` | Optional evaluation runs |
| `VENTUREX_DATA_DIR` | Optional data folder (default `.venturex/`) |

> ⚠️ **Never commit your real `.env` file.** It is already listed in `.gitignore`. Only `.env.example` belongs in the repository.

### 3. Run

```bash
python -m streamlit run app.py
```

Open the local URL that Streamlit prints. If you use OmniRoute, start it before running an assessment.

> This is a single-user local workspace. Anyone who can open the running app can see its saved assessments.

---

## 🧪 Run the evaluations

```bash
python evaluate.py --check     # validate the local CSV (no model calls)
python evaluate.py             # run the real agents (uses provider quota)
python evaluate.py --status    # read local progress, no network call

python evaluate_launch.py      # launch-decision experiment
python evaluate_mixed.py       # replay mixed scope + launch cases
```

Evaluations are resumable. Re-running continues pending examples under the same experiment. Use `--limit 1` to run one example, `--workers 1` for sequential runs or `--experiment new-name` for a separate comparison.

---

## 📁 Project structure

```text
ventureX/
├── app.py                      # Streamlit entry point
├── venturex/
│   ├── agents.py               # Specialist agents, prompts, middleware, fallback
│   ├── workflow.py             # LangGraph graph, routing, follow-up chat
│   ├── workspace.py            # Background jobs, SQLite checkpoints, recovery
│   ├── research.py             # Tavily search and page extraction
│   ├── library.py              # Historical case retrieval (RAG)
│   ├── finance.py              # Deterministic financial calculations
│   ├── guardrails.py           # Validation, redaction, citation checks
│   ├── models.py               # Pydantic schemas
│   ├── narrative.py            # Readable wording for reports
│   ├── report.py               # Report sections and PDF
│   ├── ui.py, style.css        # Dashboard and styling
│   └── config.py
├── data/cases.json             # Historical case library
├── evaluate*.py                # LangSmith evaluation runners
├── *.csv                       # Evaluation datasets and results
├── assets/                     # README images and demo video
├── requirements.txt
└── .env.example
```

New to the code? Follow one assessment: `brief_page()` in `app.py` → `Workspace.create()` in `workspace.py` → `build_graph()` in `workflow.py` → `analyze()` in `agents.py`.

---

## ⚠️ Limitations

- Market evidence is mostly vendor-authored or secondary content. It does not replace real customer interviews.
- Scores follow project-defined rubric rules, not a guarantee of business success.
- Missing inputs lead to partial assessments. VentureX flags unknown figures instead of inventing them.
- The historical case library is small (11 records) and editable in `data/cases.json`.

---

## 👤 Author

**Your Name** · [GitHub](https://github.com/<your-username>) · [LinkedIn](https://linkedin.com/in/<your-profile>)

## 📜 License

Add a license of your choice (for example MIT) in a `LICENSE` file.
