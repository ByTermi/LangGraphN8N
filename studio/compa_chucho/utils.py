"""
utils.py — Funciones auxiliares para limpiar el historial de mensajes.

LangGraph acumula TODOS los mensajes en el estado (HumanMessage, AIMessage,
ToolMessage...). Antes de enviar ese historial al LLM necesitamos limpiarlo
para evitar errores de la API y conversaciones inconsistentes.

Problemas que resuelven estas funciones:
  1. ToolMessages huérfanos: un ToolMessage sin su AIMessage padre
     (con tool_calls) hace que la API de OpenAI devuelva un error 400.
  2. HumanMessages duplicados: si el mismo mensaje aparece dos veces
     consecutivos, el LLM se confunde y repite respuestas.
  3. Tool calls pendientes: necesitamos detectar si el último AIMessage
     tiene tool_calls sin resolver para saber si mandar al ToolNode.
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def _clean_messages(messages: list) -> list:
    """Devuelve una copia del historial sin inconsistencias.

    Elimina:
      - ToolMessages cuyo tool_call_id no tiene un AIMessage padre → huérfanos.
      - HumanMessages consecutivos con el mismo contenido → duplicados.

    Por qué importa esto:
      La API de Azure OpenAI exige que todo ToolMessage tenga un AIMessage
      previo que referencie ese tool_call_id. Si falta, la llamada falla.
      Los duplicados ocurren cuando el grafo reanuda desde un checkpoint
      e inyecta el mismo mensaje de entrada dos veces.

    Args:
        messages: Lista cruda de mensajes del estado.

    Returns:
        Lista limpia, conservando el orden original.
    """
    clean = []
    last_human_content = None

    def has_pending_tool_call_id(tool_call_id: str) -> bool:
        """Comprueba si algún AIMessage anterior en 'clean' tiene este tool_call_id."""
        for prev_msg in reversed(clean):
            if getattr(prev_msg, "tool_calls", None):
                for call in prev_msg.tool_calls:
                    # Los tool_calls pueden ser dict o ToolCall (dataclass)
                    cid = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
                    if cid == tool_call_id:
                        return True
        return False

    for msg in messages:
        if isinstance(msg, HumanMessage):
            # Saltar si es idéntico al último HumanMessage (duplicado)
            if msg.content == last_human_content:
                continue
            clean.append(msg)
            last_human_content = msg.content

        elif isinstance(msg, ToolMessage):
            # Solo incluir si existe el AIMessage padre que lo originó
            if msg.tool_call_id and has_pending_tool_call_id(msg.tool_call_id):
                clean.append(msg)
            # Si es huérfano, se descarta silenciosamente

        else:
            # AIMessage, SystemMessage, etc. → siempre se incluyen
            clean.append(msg)

    return clean


def _has_pending_tool_calls(messages: list) -> bool:
    """Comprueba si hay tool_calls del LLM que todavía no han sido ejecutados.

    Cómo funciona:
      1. Recorre los mensajes construyendo un conjunto de tool_call_ids "prometidos"
         (los que aparecen en AIMessages con tool_calls).
      2. Cada ToolMessage que encuentra descarta el id del conjunto.
      3. Si al final el conjunto no está vacío → hay llamadas pendientes.

    Esto controla el bucle agente → tools → agente: mientras haya tool_calls
    sin resolver, el grafo sigue enviando al ToolNode en vez de terminar el turno.

    Args:
        messages: Lista de mensajes del estado (puede incluir tool calls ya resueltos).

    Returns:
        True si hay al menos un tool_call sin su ToolMessage correspondiente.
    """
    pending: set = set()

    for msg in messages:
        # AIMessage con tool_calls → añadir sus ids al conjunto "pendientes"
        if getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                cid = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
                if cid:
                    pending.add(cid)

        # ToolMessage → el tool_call fue ejecutado, quitar del conjunto
        if type(msg).__name__ == "ToolMessage":
            cid = getattr(msg, "tool_call_id", None)
            if cid:
                pending.discard(cid)

    return bool(pending)
