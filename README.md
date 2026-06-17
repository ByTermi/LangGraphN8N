# El Compa Chucho — LangGraph Agent

Conversational agent with a Jalisco-style personality. Demonstrates the core LangGraph concepts: subgraphs, parallelization, human-in-the-loop, update_state, map-reduce, and SQLite persistence.

## Architecture

```
START
  └─► preproceso_subgraph          ← SUBGRAPH 1 (internal parallel fan-out)
        ├─► obtener_fecha ─┐
        └─► obtener_clima ─┴─► enriquecer → context_info
  └─► agent (El Compa Chucho)
        ├─► confirmar_tools         ← HUMAN-IN-THE-LOOP (interrupt/resume)
        │     └─► tools ──────────────► agent (loop)
        │
        └─► (end of turn, parallel fan-out)
              ├─► summary_subgraph      ← SUBGRAPH 2 (running summary)
              ├─► analysis_subgraph     ← SUBGRAPH 3 (turn metrics)
              └─► extraer_temas
                    └─► buscar_wikipedia_map × N  ← MAP (Send API, parallel)
                          └─► consolidar_contexto  ← REDUCE → contexto_wikipedia
```

## Concepts demonstrated

| Concept | Where |
|---------|-------|
| **Subgraphs** | `preproceso.py` (private state: fecha_str, clima_str), `subgrafos.py` (summary + analysis) |
| **Parallelization** | `preproceso`: date ‖ weather → enrich. Post-agent fan-out: 3 simultaneous branches |
| **Human-in-the-loop** | `agente.py:confirmar_tools` — `interrupt()` pauses, `main.py` prompts y/n, `Command(resume)` resumes |
| **Update state** | `main.py:run_update_state_demo` — type `!tools` to inject a message directly into the checkpoint without going through `stream()` |
| **Map-reduce** | `mapreduce.py` — `extraer_temas` → `Send("buscar_wikipedia_map")` × N → `consolidar_contexto` |
| **Persistence** | `SqliteSaver` — SQLite checkpoints, multi-turn history, and HITL support |
| **LangSmith tracing** | Automatic via env vars, no extra code |

## Setup

```bash
cd studio
# Create your .env with the variables listed below
pip install -r requirements.txt
python main.py
```

## Usage

```
You > what's the weather like in Guadalajara?
You > calculate 15 * 8 + 320 / 4
  [HITL] El Compa wants to use: calculadora. Approve? (y/n)
  Your answer > y
You > is "racecar" a palindrome?
You > !tools        ← update_state demo: injects a super-prompt directly into the checkpoint
You > exit
```

## Environment variables

Create `studio/.env`:

```env
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_ENDPOINT=https://...
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_API_VERSION=2024-02-01
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=compa-chucho
```

## Structure

```
langgraph-con-todo/
  README.md
  studio/
    main.py              ← keyboard loop + HITL management + update_state demo
    langgraph.json
    requirements.txt
    compa_chucho/
      __init__.py        ← exports graph
      config.py          ← LLM (AzureChatOpenAI), SYS_MSG
      state.py           ← parent State + private subgraph states
      utils.py           ← _clean_messages, _has_pending_tool_calls
      tools.py           ← consultar_wikipedia, calculadora, analizar_texto, dato_random
      preproceso.py      ← subgraph 1: date ‖ weather → context_info
      subgrafos.py       ← subgraphs 2 and 3: summary + analysis
      mapreduce.py       ← extraer_temas, send_to_buscar, buscar_wikipedia_map, consolidar_contexto
      agente.py          ← agent node, confirmar_tools (HITL), routing
      grafo.py           ← assembles parent graph, SqliteSaver, compiles
```
