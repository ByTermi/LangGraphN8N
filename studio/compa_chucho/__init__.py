"""
compa_chucho — Paquete del agente El Compa Chucho.

Estructura del paquete:
  config.py      → LLM (AzureChatOpenAI), SYS_MSG persona, LangSmith
  state.py       → State padre + estados privados de subgrafos
  utils.py       → _clean_messages, _has_pending_tool_calls
  tools.py       → @tool functions: wikipedia, calculadora, analizar_texto, dato_random
  preproceso.py  → subgrafo 1: fecha ‖ clima → context_info
  subgrafos.py   → subgrafo 2 (summary) + subgrafo 3 (analysis)
  mapreduce.py   → extraer_temas, send_to_buscar, buscar_wikipedia_map, consolidar_contexto
  agente.py      → nodo agente, confirmar_tools (HITL), funciones de routing
  grafo.py       → ensamblaje final, SqliteSaver, graph compilado

Importar 'graph' desde aquí es suficiente para ejecutar el agente:
  from compa_chucho import graph
  graph.stream({"messages": [...]}, config, stream_mode="values")

La compilación del grafo (y la generación del graph.png) ocurren al importar
este paquete, concretamente al ejecutar el código de módulo en grafo.py.
"""

from .grafo import graph

__all__ = ["graph"]
