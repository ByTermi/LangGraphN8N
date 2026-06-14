"""
subgrafos.py — Subgrafos 2 y 3: resumen de conversación y análisis de métricas.

Ambos subgrafos se ejecutan EN PARALELO al final de cada turno, junto con el
gateway del map-reduce (extraer_temas). El fan-out desde el nodo "agente" lanza
las tres ramas a la vez; cada una termina independientemente en END.

SUBGRAFO 2 — summary_subgraph
  Propósito: mantener un resumen acumulado de la conversación para que el agente
  no necesite leer todos los mensajes históricos cada vez (ahorra tokens).
  Flujo:  filter_messages → call_llm

  Estado privado: clean_messages (versión del historial sin tool_calls/ToolMessages).
  Compartido entrada: messages (historial completo), summary (resumen anterior).
  Compartido salida:  summary (resumen actualizado), parallel_outputs.

SUBGRAFO 3 — analysis_subgraph
  Propósito: analizar el patrón de uso del usuario (qué herramientas usa más,
  cuántos mensajes ha enviado, etc.) y generar un insight de una frase.
  Flujo:  extract_metrics → generate_insight

  Estado privado: metrics (dict con conteos).
  Compartido entrada: messages (historial completo).
  Compartido salida:  parallel_outputs.
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from .config import llm
from .state import (
    AnalysisSubgraphOutputState,
    AnalysisSubgraphState,
    SummarySubgraphOutputState,
    SummarySubgraphState,
)
from .utils import _clean_messages


# =============================================================================
# SUBGRAFO 2 — Resumen de conversación
# =============================================================================

def filter_messages_node(state: SummarySubgraphState) -> dict:
    """Nodo 1: limpia el historial antes de pasarlo al LLM para resumir.

    Por qué limpiar: los AIMessages con tool_calls y los ToolMessages son
    "mensajes de infraestructura" — no aportan valor al resumen y confunden
    al LLM si se los pasamos en este contexto.
    Usamos _clean_messages para quitar huérfanos/duplicados, y encima
    filtramos explícitamente los mensajes de tool calls.

    El resultado se guarda en clean_messages, un campo PRIVADO del subgrafo.
    """
    messages = state.get("messages") or []
    # Primero limpieza general (huérfanos, duplicados)
    clean = _clean_messages(messages)
    # Luego eliminar mensajes de tool calls (no aportan al resumen)
    clean = [
        msg for msg in clean
        if not (isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None))
        and not isinstance(msg, ToolMessage)
    ]
    return {"clean_messages": clean}


def call_llm_node(state: SummarySubgraphState) -> dict:
    """Nodo 2: amplía o crea el resumen con el LLM.

    Estrategia:
      - Si ya hay un resumen previo → pide al LLM que lo amplíe con los
        mensajes nuevos. Así el resumen crece incrementalmente.
      - Si no hay resumen → pide al LLM que cree uno desde cero.

    El campo summary se devuelve al padre (está en output_schema).
    También añade un string a parallel_outputs para que main.py lo muestre.
    """
    clean = state.get("clean_messages") or []
    summary = state.get("summary") or ""

    if not clean:
        # Sin mensajes, no hay nada que resumir
        return {"summary": summary, "parallel_outputs": []}

    # Construir el prompt según si ya existe resumen previo o no
    prompt = (
        f"Resumen previo: {summary}\n\nAmplía el resumen con los nuevos mensajes:"
        if summary
        else "Crea un resumen de la conversación anterior:"
    )

    response = llm.invoke(clean + [HumanMessage(content=prompt)])
    return {
        "summary": response.content,
        # Los primeros 100 chars del resumen como output visible en terminal
        "parallel_outputs": [f"[summary] {response.content[:100]}"],
    }


# Compilar subgrafo 2
_summary_builder = StateGraph(SummarySubgraphState, output_schema=SummarySubgraphOutputState)
_summary_builder.add_node("filter_messages", filter_messages_node)
_summary_builder.add_node("call_llm", call_llm_node)
_summary_builder.add_edge(START, "filter_messages")
_summary_builder.add_edge("filter_messages", "call_llm")
_summary_builder.add_edge("call_llm", END)
summary_subgraph = _summary_builder.compile()


# =============================================================================
# SUBGRAFO 3 — Análisis de métricas de conversación
# =============================================================================

def extract_metrics_node(state: AnalysisSubgraphState) -> dict:
    """Nodo 1: recorre el historial y cuenta mensajes por rol y herramientas usadas.

    Construye un dict de métricas sin llamar al LLM (es una operación puramente
    computacional). El dict se guarda en metrics, un campo PRIVADO.

    Métricas recogidas:
      total_msgs   número total de mensajes en el historial
      role_counts  cuántos mensajes hay por tipo (HumanMessage, AIMessage, ToolMessage...)
      tool_counts  cuántas veces se llamó a cada herramienta
    """
    messages = state.get("messages") or []
    tool_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}

    for msg in messages:
        # Contar por tipo de mensaje
        role = type(msg).__name__
        role_counts[role] = role_counts.get(role, 0) + 1

        # Contar llamadas a herramientas (solo en AIMessages con tool_calls)
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "?")
                tool_counts[name] = tool_counts.get(name, 0) + 1

    return {
        "metrics": {
            "total_msgs": len(messages),
            "role_counts": role_counts,
            "tool_counts": tool_counts,
        }
    }


def generate_insight_node(state: AnalysisSubgraphState) -> dict:
    """Nodo 2: pide al LLM que genere una frase de insight a partir de las métricas.

    El LLM recibe el dict de métricas y genera UNA frase describiendo el patrón
    de uso del usuario (p.ej. "El usuario prefiere consultar Wikipedia y hace
    preguntas largas"). Es un análisis cualitativo a partir de datos cuantitativos.
    """
    metrics = state.get("metrics") or {}
    if not metrics:
        return {"parallel_outputs": ["[analysis] sin datos"]}

    prompt = (
        f"Dado este resumen de métricas de una conversación con El Compa Chucho, "
        f"escribe UNA sola frase en español que describa el patrón de uso del usuario. "
        f"Sé directo y conciso.\n\nMétricas: {metrics}"
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"parallel_outputs": [f"[analysis] {response.content.strip()}"]}


# Compilar subgrafo 3
_analysis_builder = StateGraph(AnalysisSubgraphState, output_schema=AnalysisSubgraphOutputState)
_analysis_builder.add_node("extract_metrics", extract_metrics_node)
_analysis_builder.add_node("generate_insight", generate_insight_node)
_analysis_builder.add_edge(START, "extract_metrics")
_analysis_builder.add_edge("extract_metrics", "generate_insight")
_analysis_builder.add_edge("generate_insight", END)
analysis_subgraph = _analysis_builder.compile()
