# El Compa Chucho — Agente LangGraph

Agente conversacional con personalidad jaliciense. Implementa los conceptos principales de LangGraph: subgrafos, paralelización, human-in-the-loop, update_state, map-reduce y persistencia con SQLite.

## Arquitectura

```
START
  └─► preproceso_subgraph          ← SUBGRAFO 1 (fan-out paralelo interno)
        ├─► obtener_fecha ─┐
        └─► obtener_clima ─┴─► enriquecer → context_info
  └─► agente (El Compa Chucho)
        ├─► confirmar_tools         ← HUMAN-IN-THE-LOOP (interrupt/resume)
        │     └─► tools ──────────────► agente (bucle)
        │
        └─► (fin de turno, fan-out paralelo)
              ├─► summary_subgraph      ← SUBGRAFO 2 (resumen acumulado)
              ├─► analysis_subgraph     ← SUBGRAFO 3 (métricas del turno)
              └─► extraer_temas
                    └─► buscar_wikipedia_map × N  ← MAP (Send API, paralelo)
                          └─► consolidar_contexto  ← REDUCE → contexto_wikipedia
```

## Conceptos demostrados

| Concepto | Dónde |
|----------|-------|
| **Subgrafos** | `preproceso.py` (estado privado: fecha_str, clima_str), `subgrafos.py` (summary + analysis) |
| **Paralelización** | `preproceso`: fecha ‖ clima → enriquecer. Fan-out post-agente: 3 ramas simultáneas |
| **Human-in-the-loop** | `agente.py:confirmar_tools` — `interrupt()` pausa, `main.py` pide s/n, `Command(resume)` reanuda |
| **Update state** | `main.py:run_update_state_demo` — escribe `!tools` para inyectar un mensaje directo en el checkpoint sin pasar por `stream()` |
| **Map-reduce** | `mapreduce.py` — `extraer_temas` → `Send("buscar_wikipedia_map")` × N → `consolidar_contexto` |
| **Persistencia** | `SqliteSaver` — checkpoints en SQLite, historial multi-turno y soporte HITL |
| **LangSmith tracing** | Automático vía variables de entorno, sin código extra |

## Setup

```bash
cd studio
# Crea tu .env con las variables listadas abajo
pip install -r requirements.txt
python main.py
```

## Uso

```
Tú > ¿qué clima hace en Guadalajara?
Tú > calcula 15 * 8 + 320 / 4
  [HITL] El Compa quiere usar: calculadora. ¿Apruebas? (s/n)
  Tu respuesta > s
Tú > ¿es "reconocer" un palíndromo?
Tú > !tools        ← demo de update_state: inyecta super-prompt directo en el checkpoint
Tú > salir
```

## Variables de entorno

Crea `studio/.env` con:

```env
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_ENDPOINT=https://...
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_API_VERSION=2024-02-01
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=compa-chucho
```

## Estructura

```
langgraph-con-todo/
  README.md
  studio/
    main.py              ← bucle teclado + gestión HITL + demo update_state
    langgraph.json
    requirements.txt
    compa_chucho/
      __init__.py        ← exporta graph
      config.py          ← LLM (AzureChatOpenAI), SYS_MSG
      state.py           ← State padre + estados privados de subgrafos
      utils.py           ← _clean_messages, _has_pending_tool_calls
      tools.py           ← consultar_wikipedia, calculadora, analizar_texto, dato_random
      preproceso.py      ← subgrafo 1: fecha ‖ clima → context_info
      subgrafos.py       ← subgrafos 2 y 3: summary + analysis
      mapreduce.py       ← extraer_temas, send_to_buscar, buscar_wikipedia_map, consolidar_contexto
      agente.py          ← nodo agente, confirmar_tools (HITL), routing
      grafo.py           ← ensambla grafo padre, SqliteSaver, compila
```
