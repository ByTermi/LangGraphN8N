"""
agente.py — Nodo principal del agente y lógica de Human-in-the-Loop (HITL).

CONCEPTO: HUMAN-IN-THE-LOOP (HITL)
──────────────────────────────────────────────────────────────────────────────
Human-in-the-loop significa que un humano puede intervenir en medio de la
ejecución del grafo. LangGraph lo implementa con interrupt() y Command(resume):

  1. interrupt(valor)
     - Pausa el grafo en ese punto exacto.
     - Guarda el checkpoint del estado actual en la base de datos (SqliteSaver).
     - Devuelve el control al código que llamó a graph.stream().
     - 'valor' es lo que se muestra al humano para que tome la decisión.

  2. Command(resume=respuesta)
     - Reanuda el grafo desde el checkpoint guardado.
     - 'respuesta' es el valor que interrupt() devuelve cuando se reanuda.
     - El nodo continúa ejecutándose desde donde se paró.

En este agente usamos HITL para pedir confirmación ANTES de ejecutar
cualquier herramienta. El usuario decide si aprobar o cancelar.

Por qué necesitamos checkpointer para HITL:
  Sin SqliteSaver no hay checkpoint donde guardar el estado pausado.
  Con SqliteSaver, aunque el programa se cierre y se reabra, el estado
  sigue disponible y se podría reanudar (aunque en este agente no lo hacemos).

CONCEPTO: ROUTING / ARISTAS CONDICIONALES
──────────────────────────────────────────────────────────────────────────────
Los nodos de routing (route_from_agente, route_from_confirmar) no modifican
el estado. Solo devuelven strings (o listas de strings) que LangGraph
interpreta como los nombres de los nodos a ejecutar a continuación.

Devolver una LISTA → fan-out paralelo (varias ramas a la vez).
Devolver un STRING → ir a un único nodo siguiente.
"""

from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.types import interrupt

from .config import SYS_MSG, llm
from .state import State
from .tools import TOOLS
from .utils import _clean_messages, _has_pending_tool_calls

# bind_tools informa al LLM de qué herramientas existen y cómo llamarlas.
# Internamente añade la descripción de cada tool al contexto del LLM para que
# pueda generar tool_calls en sus respuestas AIMessage.
llm_with_tools = llm.bind_tools(TOOLS)


def agente(state: State) -> dict:
    """Nodo central: invoca el LLM con el historial limpio y el contexto enriquecido.

    Estrategia:
      1. Limpiar el historial (quitar huérfanos y duplicados con _clean_messages).
      2. Construir el SystemMessage con la personalidad + contexto fecha/clima + resumen.
      3. Llamar al LLM con bind_tools → puede devolver una respuesta normal
         o un AIMessage con tool_calls si quiere usar herramientas.
      4. Añadir la respuesta del LLM al historial (operator es add_messages).

    El nodo route_from_agente decide qué ocurre después:
      - Si hay tool_calls → va a confirmar_tools (HITL).
      - Si no → fan-out paralelo a los 3 subgrafos de análisis.

    Args:
        state: Estado actual del grafo (messages, summary, context_info, etc.)

    Returns:
        Dict con {"messages": [respuesta_llm]} que se añade al historial.
    """
    clean = _clean_messages(state["messages"])
    summary = state.get("summary") or ""
    context_info = state.get("context_info") or ""
    contexto_wikipedia = state.get("contexto_wikipedia") or ""

    # Construir el SystemMessage concatenando la personalidad con el contexto dinámico
    extras = []
    if context_info:
        extras.append(context_info)          # fecha y clima de Guadalajara
    if contexto_wikipedia:
        extras.append(contexto_wikipedia)    # extractos Wikipedia del turno anterior
    if summary:
        extras.append(f"Resumen de la conversación: {summary}")  # historia previa

    if extras:
        # Enriquecer el SYS_MSG base con el contexto de este turno
        sys_content = SYS_MSG.content + "\n\n" + "\n".join(extras)
        ctx = [SystemMessage(content=sys_content)]
    else:
        ctx = [SYS_MSG]  # primer turno sin contexto aún

    # Invocar el LLM — devuelve AIMessage (con o sin tool_calls)
    return {"messages": [llm_with_tools.invoke(ctx + clean)]}


def confirmar_tools(state: State) -> dict:
    """Nodo HITL: pausa el grafo y pide al humano que apruebe o cancele los tool calls.

    Flujo:
      1. Lee el último AIMessage para saber qué herramientas quiere llamar el LLM.
      2. Llama a interrupt() con un mensaje descriptivo → el grafo SE PAUSA aquí.
      3. main.py detecta la pausa, muestra el mensaje al usuario, recoge s/n.
      4. main.py llama a graph.stream(Command(resume=respuesta), config).
      5. El grafo REANUDA aquí: interrupt() devuelve 'respuesta'.
      6. Si aprobado → devuelve tool_approval=True, route_from_confirmar irá a tools.
      7. Si cancelado → inyecta ToolMessages de cancelación + tool_approval=False,
         route_from_confirmar vuelve al nodo agente para que el LLM reformule.

    Por qué inyectar ToolMessages si se cancela:
      El LLM emitió un AIMessage con tool_calls. Si no hay ToolMessages
      correspondientes, el historial queda inconsistente y la próxima llamada
      al LLM fallará con error 400. Los ToolMessages de cancelación resuelven
      los tool_calls "diciendo" que fueron cancelados.

    Args:
        state: Estado actual (el último mensaje es el AIMessage con tool_calls).

    Returns:
        Dict con tool_approval (bool) y, si cancelado, ToolMessages de cancelación.
    """
    last_msg = state["messages"][-1]

    # Extraer nombres e IDs de los tool_calls del AIMessage
    # (pueden ser dict o ToolCall dataclass según la versión de langchain)
    tool_names = [
        tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "?")
        for tc in last_msg.tool_calls
    ]
    tool_call_ids = [
        tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
        for tc in last_msg.tool_calls
    ]

    # Pausa del grafo — el valor se muestra en terminal por main.py
    decision = interrupt(
        f"El Compa quiere usar: {', '.join(tool_names)}. ¿Apruebas? (s/n)"
    )
    # Cuando main.py llame a Command(resume=respuesta), 'decision' tendrá ese valor
    approved = decision.strip().lower() in ("s", "si", "sí", "yes", "y", "1")

    if not approved:
        # Cancelación: inyectar un ToolMessage por cada tool_call pendiente
        cancel_msgs = [
            ToolMessage(
                content="[Herramienta cancelada por el usuario]",
                tool_call_id=cid,
            )
            for cid in tool_call_ids
            if cid
        ]
        return {"messages": cancel_msgs, "tool_approval": False}

    # Aprobación: no añadir mensajes, solo marcar la aprobación
    return {"tool_approval": True}


def route_from_agente(state: State) -> list[str]:
    """Función de routing: decide qué nodos ejecutar después del agente.

    Si el LLM ha pedido herramientas (hay tool_calls sin resolver):
      → ir a confirmar_tools para pedir aprobación humana (HITL).
    Si el LLM ha dado una respuesta final (sin tool_calls):
      → fan-out paralelo a 3 ramas de análisis post-turno.

    Devuelve una LISTA → LangGraph interpreta que todas las ramas
    deben ejecutarse a la vez (paralelización).
    """
    if _has_pending_tool_calls(state["messages"]):
        return ["confirmar_tools"]  # hay tool_calls → HITL
    # Respuesta final → fan-out a los 3 análisis en paralelo
    return ["summary_subgraph", "analysis_subgraph", "extraer_temas"]


def route_from_confirmar(state: State) -> str:
    """Función de routing: decide si ejecutar tools o volver al agente.

    Se ejecuta justo después de que confirmar_tools haya resuelto el interrupt().

    Aprobado (tool_approval=True)  → ir a tools (ToolNode ejecuta las herramientas).
    Cancelado (tool_approval=False) → volver a agente (el LLM ve los ToolMessages
                                      de cancelación y reformulará su respuesta).

    Devuelve un STRING → un único nodo siguiente.
    """
    return "tools" if state.get("tool_approval", True) else "agente"
