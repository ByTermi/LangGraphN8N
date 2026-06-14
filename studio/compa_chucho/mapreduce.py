"""
mapreduce.py — Patrón Map-Reduce con la Send API de LangGraph.

CONCEPTO: MAP-REDUCE
──────────────────────────────────────────────────────────────────────────────
Map-Reduce es un patrón para procesar una colección de elementos en paralelo:

  GATEWAY  → extrae los N elementos a procesar y los pone en el estado.
  MAP      → procesa UN elemento (el nodo se lanza N veces en paralelo).
  REDUCE   → agrega todos los resultados del MAP en un único resultado final.

En LangGraph se implementa con la Send API:
  - La función de arista (send_to_buscar) devuelve una lista de objetos Send.
  - Cada Send("nodo", estado_privado) lanza una copia independiente del nodo
    con su propio estado.
  - Los resultados se acumulan en el estado padre gracias a Annotated[List, operator.add].
  - El nodo REDUCE (consolidar_contexto) recibe TODOS los resultados acumulados.

Flujo completo:
  extraer_temas ──edge fn──► [buscar_wikipedia_map × N] ──► consolidar_contexto ──► END
                Send API           (en paralelo)                    REDUCE

Utilidad real:
  Extrae temas/entidades del último mensaje del usuario, busca cada uno en
  Wikipedia en paralelo y acumula los extractos en contexto_wikipedia.
  El agente inyecta ese contexto en su system prompt en el siguiente turno,
  enriqueciendo sus respuestas sin coste extra de latencia (corre en paralelo
  con summary_subgraph y analysis_subgraph).
"""

import re

from langchain_core.messages import HumanMessage
from langgraph.types import Send

from .state import State, WikiMapState
from .tools import consultar_wikipedia

# Stop words comunes en español — se filtran en el GATEWAY para no buscar
# artículos, preposiciones y palabras genéricas que no son temas útiles.
_STOP_WORDS = {
    "para", "como", "esto", "esta", "este", "pero", "porque", "cuando",
    "donde", "desde", "hasta", "sobre", "entre", "según", "cuál", "cuáles",
    "qué", "cómo", "quién", "quiénes", "cuándo", "cuánto", "cuántos",
    "tiene", "hacer", "haber", "puede", "podría", "quiero", "necesito",
    "dime", "dame", "habla", "cuéntame", "explica", "todos", "todas",
    "algún", "alguna", "ningún", "ninguna", "mucho", "muchos", "poco",
    "también", "además", "aunque", "mientras", "después", "antes",
}


# =============================================================================
# GATEWAY — extrae los temas que procesará el MAP
# =============================================================================

def extraer_temas(state: State) -> dict:
    """Nodo gateway: extrae temas/entidades del último HumanMessage.

    Filtra stop words y palabras cortas para quedarse solo con términos
    de contenido (sustantivos, nombres propios, conceptos) que tengan
    sentido como consultas de Wikipedia.

    Limita a 3 temas para no disparar demasiadas llamadas en paralelo.

    Ejemplo:
      Usuario: "Cuéntame sobre Einstein y la relatividad"
      → temas: ["Einstein", "relatividad"]
    """
    messages = state.get("messages") or []

    # Solo el último HumanMessage — lo que acaba de preguntar el usuario
    last_human = next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage)),
        None,
    )
    if not last_human:
        return {"temas_wikipedia": []}

    # Extraer palabras ≥5 chars que no sean stop words
    words = re.findall(r"[a-záéíóúüñA-ZÁÉÍÓÚÜÑ]{5,}", last_human.content)
    seen: set = set()
    temas = []
    for w in words:
        key = w.lower()
        if key not in _STOP_WORDS and key not in seen and len(temas) < 3:
            seen.add(key)
            temas.append(w)

    return {"temas_wikipedia": temas}


# =============================================================================
# EDGE FUNCTION — lanza los Sends (inicia el MAP)
# =============================================================================

def send_to_buscar(state: State):
    """Función de arista: convierte temas_wikipedia en una lista de Send.

    LangGraph llama a esta función para decidir qué nodos ejecutar a continuación.
    En vez de devolver un string, devuelve una lista de objetos Send.
    Cada Send("buscar_wikipedia_map", {"tema": t}) lanza una copia del nodo
    buscar_wikipedia_map con el estado privado indicado.

    Todas las copias se ejecutan EN PARALELO. Sus resultados se van acumulando
    en wiki_extractos (operator.add) hasta que consolidar_contexto puede leerlos.

    Si no hay temas, salta el MAP y va directo al REDUCE.
    """
    temas = state.get("temas_wikipedia") or []

    if not temas:
        return ["consolidar_contexto"]

    # Un Send por tema → N copias de buscar_wikipedia_map en paralelo
    return [
        Send("buscar_wikipedia_map", {"tema": t})
        for t in temas
    ]


# =============================================================================
# NODO MAP — se ejecuta N veces en paralelo, una por tema
# =============================================================================

def buscar_wikipedia_map(state: WikiMapState) -> dict:
    """Nodo MAP: busca UN tema en Wikipedia.

    Cada instancia recibe su propio WikiMapState con un tema distinto.
    Llama directamente a consultar_wikipedia (sin pasar por el LLM) para
    obtener el extracto de Wikipedia del tema.

    El resultado se añade a wiki_extractos en el estado padre.
    Como wiki_extractos usa Annotated[List, operator.add], cada instancia
    AÑADE su resultado sin sobrescribir los de las demás.

    Args:
        state: WikiMapState con 'tema'.

    Returns:
        Dict con wiki_extractos (lista de un elemento para operator.add).
    """
    tema = state["tema"]
    # Llamada directa a la tool — no pasa por el LLM ni por ToolNode
    resultado = consultar_wikipedia.invoke({"query": tema})
    return {
        "wiki_extractos": [f"[{tema}]\n{resultado}"]
    }


# =============================================================================
# NODO REDUCE — agrega todos los resultados del MAP
# =============================================================================

def consolidar_contexto(state: State) -> dict:
    """Nodo REDUCE: consolida todos los extractos de Wikipedia en contexto_wikipedia.

    Se ejecuta UNA SOLA VEZ, después de que TODAS las copias de buscar_wikipedia_map
    han terminado. En ese momento, wiki_extractos tiene los resultados de todas
    las instancias del MAP concatenados (gracias a operator.add).

    No usa LLM — hace un join directo para no añadir latencia.
    El resultado (contexto_wikipedia) se inyecta en el system prompt del agente
    en el siguiente turno.
    """
    extractos = state.get("wiki_extractos") or []

    if not extractos:
        return {"contexto_wikipedia": ""}

    contexto = "Contexto de Wikipedia sobre temas mencionados:\n\n" + "\n\n".join(extractos)
    return {"contexto_wikipedia": contexto}
