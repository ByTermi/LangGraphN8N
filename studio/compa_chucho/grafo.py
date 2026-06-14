"""
grafo.py — Ensamblaje del grafo padre y configuración de persistencia.

CONCEPTO: GRAFO PADRE
──────────────────────────────────────────────────────────────────────────────
El grafo padre coordina todos los nodos y subgrafos. Aquí se define la
"arquitectura" completa del agente: qué nodos existen, en qué orden se
ejecutan y bajo qué condiciones.

Flujo completo por cada turno del usuario:
─────────────────────────────────────────────────────────────────────────────
START
  │
  ▼
preproceso_subgraph          (SUBGRAFO 1: fecha ‖ clima → context_info)
  │
  ▼
agente                       (LLM: genera respuesta o tool_calls)
  │
  ├── [si hay tool_calls] ──►  confirmar_tools  (HITL: interrupt/resume)
  │                                  │
  │                          [aprobado] → tools (ToolNode ejecuta herramientas)
  │                          [cancelado] → agente  (bucle con cancelación)
  │                                  │
  │                            tools ──► agente   (bucle hasta respuesta final)
  │
  └── [respuesta final, fan-out paralelo] ─────────────────────────────────
        │                    │                     │
        ▼                    ▼                     ▼
  summary_subgraph    analysis_subgraph      extraer_temas
  (SUBGRAFO 2)        (SUBGRAFO 3)           (gateway MAP-REDUCE)
        │                    │                     │
       END                  END             send_to_buscar
                                                   │
                                    buscar_wikipedia_map × N  (MAP, paralelo)
                                                   │
                                        consolidar_contexto  (REDUCE)
                                                   │
                                                  END
─────────────────────────────────────────────────────────────────────────────

CONCEPTO: UPDATE STATE / PERSISTENCIA (SqliteSaver)
──────────────────────────────────────────────────────────────────────────────
SqliteSaver guarda un checkpoint del estado en SQLite después de cada nodo.
Esto permite:
  1. Conversaciones multi-turno: el historial de messages se acumula entre
     llamadas a graph.stream() porque el estado persiste en disco.
  2. HITL: cuando interrupt() pausa el grafo, el estado queda guardado.
     Command(resume=...) lo restaura y el nodo sigue desde donde paró.
  3. Recuperación ante fallos: si el proceso se cae a mitad, se puede
     reanudar desde el último checkpoint.

Cada "conversación" se identifica por thread_id. Cambiando el thread_id
en config se inicia una conversación nueva e independiente.
"""

import os
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from .agente import agente, confirmar_tools, route_from_agente, route_from_confirmar
from .mapreduce import buscar_wikipedia_map, consolidar_contexto, extraer_temas, send_to_buscar
from .preproceso import preproceso_subgraph
from .state import State
from .subgrafos import analysis_subgraph, summary_subgraph
from .tools import TOOLS


# =============================================================================
# BASE DE DATOS — persistencia del estado entre turnos
# =============================================================================

# La DB se crea en langgraph-con-todo/data/compa_chucho.db
# (dos niveles arriba de este fichero: studio/compa_chucho/ → studio/ → raíz)
_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "compa_chucho.db")
os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)  # crea la carpeta data/ si no existe


# =============================================================================
# DEFINICIÓN DEL GRAFO
# =============================================================================

builder = StateGraph(State)  # StateGraph toma el tipo del estado padre

# --- Registrar todos los nodos ---
# Los subgrafos compilados se añaden igual que cualquier función.
# ToolNode es un nodo prebuilt que ejecuta automáticamente las @tool functions.
builder.add_node("preproceso", preproceso_subgraph)      # subgrafo 1: contexto
builder.add_node("agente", agente)                       # nodo LLM principal
builder.add_node("confirmar_tools", confirmar_tools)     # HITL: interrupt/resume
builder.add_node("tools", ToolNode(TOOLS))               # ejecutor de herramientas
builder.add_node("summary_subgraph", summary_subgraph)   # subgrafo 2: resumen
builder.add_node("analysis_subgraph", analysis_subgraph) # subgrafo 3: métricas
builder.add_node("extraer_temas", extraer_temas)             # gateway map-reduce
builder.add_node("buscar_wikipedia_map", buscar_wikipedia_map)  # nodo MAP (N copias)
builder.add_node("consolidar_contexto", consolidar_contexto)    # nodo REDUCE

# --- Definir aristas (el flujo) ---

# Inicio: siempre pasa por preproceso para obtener fecha y clima frescos
builder.add_edge(START, "preproceso")
builder.add_edge("preproceso", "agente")

# Después del agente: routing condicional
#   route_from_agente() devuelve ["confirmar_tools"] o la lista de 3 ramas paralelas.
#   El tercer argumento es la lista de TODOS los posibles nodos destino.
builder.add_conditional_edges(
    "agente",
    route_from_agente,
    ["confirmar_tools", "summary_subgraph", "analysis_subgraph", "extraer_temas"],
)

# Después del HITL: aprobado → tools, cancelado → agente (bucle)
builder.add_conditional_edges(
    "confirmar_tools",
    route_from_confirmar,
    ["tools", "agente"],
)

# Después de ejecutar tools: volver siempre al agente para procesar los resultados
builder.add_edge("tools", "agente")

# Las tres ramas paralelas terminan independientemente en END
builder.add_edge("summary_subgraph", END)
builder.add_edge("analysis_subgraph", END)

# Map-reduce: extraer_temas → send_to_buscar → [buscar_wikipedia_map × N] → consolidar_contexto → END
# send_to_buscar puede devolver Sends (MAP) o ["consolidar_contexto"] si no hay temas.
builder.add_conditional_edges(
    "extraer_temas",
    send_to_buscar,
    ["buscar_wikipedia_map", "consolidar_contexto"],  # posibles destinos
)
builder.add_edge("buscar_wikipedia_map", "consolidar_contexto")
builder.add_edge("consolidar_contexto", END)


# =============================================================================
# COMPILACIÓN — une todo con persistencia
# =============================================================================

# check_same_thread=False permite usar la conexión desde cualquier hilo
# (necesario porque LangGraph puede ejecutar nodos en paralelo).
_conn = sqlite3.connect(_DB_PATH, check_same_thread=False)
_memory = SqliteSaver(_conn)  # checkpointer: guarda estado en SQLite

# compile() valida el grafo (nodos sin conexión, ciclos incorrectos, etc.)
# y devuelve un CompiledGraph que ya es executable con .stream() o .invoke().
graph = builder.compile(checkpointer=_memory)


# =============================================================================
# IMAGEN DEL GRAFO (se genera al importar este módulo)
# =============================================================================

# draw_mermaid_png() genera una imagen PNG del grafo usando Mermaid.
# xray=1 muestra el interior de los subgrafos en la imagen (no solo el nodo).
# Se guarda en langgraph-con-todo/graph.png para documentación y el vídeo.
_graph_png = os.path.join(os.path.dirname(__file__), "..", "..", "graph.png")
try:
    with open(_graph_png, "wb") as _f:
        _f.write(graph.get_graph(xray=1).draw_mermaid_png())
except Exception:
    # Si no está instalado el binario de mermaid o falla la conexión,
    # simplemente no se genera la imagen (no es crítico para el funcionamiento).
    pass
