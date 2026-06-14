"""
preproceso.py — Subgrafo 1: enriquecimiento de contexto antes de hablar con el LLM.

CONCEPTO: SUBGRAFOS
──────────────────────────────────────────────────────────────────────────────
Un subgrafo es un StateGraph compilado que se añade como un NODO NORMAL al
grafo padre. Desde fuera parece un nodo más; por dentro tiene su propio flujo.

Ventajas:
  - Encapsulan lógica compleja en un bloque reutilizable.
  - Tienen estado PRIVADO: campos que no existen en el padre y que desaparecen
    cuando el subgrafo termina. El padre no los ve ni los contamina.
  - output_schema define exactamente qué le devuelven al padre.

Este subgrafo recoge fecha y clima EN PARALELO antes de que el agente hable.

CONCEPTO: PARALELIZACIÓN (fan-out / fan-in)
──────────────────────────────────────────────────────────────────────────────
Cuando dos nodos no dependen el uno del otro, LangGraph puede ejecutarlos
en paralelo. El patrón es:

  START → [nodo_A, nodo_B]      ← fan-out: ambos arrancan a la vez
  [nodo_A, nodo_B] → nodo_C    ← fan-in: nodo_C espera a que AMBOS terminen

En código:
  builder.add_edge(START, "nodo_A")   # arrancan en paralelo
  builder.add_edge(START, "nodo_B")
  builder.add_edge("nodo_A", "nodo_C")  # nodo_C espera a ambos
  builder.add_edge("nodo_B", "nodo_C")

LangGraph detecta automáticamente que nodo_C tiene dos aristas entrantes
y actúa como barrera (barrier sync): espera a que ambas lleguen.

Estado del subgrafo:
  Entrada del padre → context_info (puede estar vacío al primer turno)
  PRIVADOS          → fecha_str, clima_str
  Salida al padre   → context_info (sobrescrito con datos frescos)
"""

from datetime import datetime

import requests
from langgraph.graph import END, START, StateGraph

from .state import PreprocesSubgraphOutputState, PreprocesSubgraphState


# =============================================================================
# NODOS DEL SUBGRAFO (se ejecutan en paralelo desde START)
# =============================================================================

def obtener_fecha(state: PreprocesSubgraphState) -> dict:
    """Rama paralela A: genera un string legible con la fecha y hora actuales.

    No hace ninguna llamada externa — es instantáneo.
    Escribe en fecha_str, un campo PRIVADO del subgrafo.
    """
    now = datetime.now()
    dias = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
    dia = dias[now.weekday()]
    return {
        "fecha_str": f"Hoy es {dia} {now.strftime('%d/%m/%Y')} a las {now.strftime('%H:%M')} (hora local)"
    }


def obtener_clima(state: PreprocesSubgraphState) -> dict:
    """Rama paralela B: consulta el clima actual de Guadalajara, Jalisco.

    Usa wttr.in, una API pública sin autenticación que devuelve el clima
    en texto plano con el formato '?format=3':
      "Guadalajara, Mexico: ⛅  +28°C"

    Si falla (timeout, sin internet...) devuelve un string de fallback.
    Escribe en clima_str, un campo PRIVADO del subgrafo.
    """
    try:
        resp = requests.get("https://wttr.in/Guadalajara,Mexico?format=3", timeout=6)
        clima = resp.text.strip()
    except Exception:
        clima = "clima no disponible"
    return {"clima_str": clima}


def enriquecer(state: PreprocesSubgraphState) -> dict:
    """Nodo de fan-in: combina fecha y clima en un string de contexto.

    LangGraph ejecuta este nodo SOLO cuando AMBAS ramas paralelas han terminado
    y han escrito fecha_str y clima_str en el estado del subgrafo.

    El resultado (context_info) está en output_schema → se devuelve al padre.
    El padre lo inyecta al principio del SystemMessage para que el LLM sepa
    la fecha y el tiempo sin tener que consultarlo.
    """
    fecha = state.get("fecha_str") or ""
    clima = state.get("clima_str") or "no disponible"
    return {
        "context_info": f"[CONTEXTO: {fecha}. Clima en Guadalajara ahora mismo: {clima}]"
    }


# =============================================================================
# COMPILACIÓN DEL SUBGRAFO
# =============================================================================

_preproceso_builder = StateGraph(
    PreprocesSubgraphState,           # estado interno del subgrafo
    output_schema=PreprocesSubgraphOutputState  # qué devuelve al padre
)

_preproceso_builder.add_node("obtener_fecha", obtener_fecha)
_preproceso_builder.add_node("obtener_clima", obtener_clima)
_preproceso_builder.add_node("enriquecer", enriquecer)

# Fan-out paralelo: ambos nodos arrancan desde START simultáneamente
_preproceso_builder.add_edge(START, "obtener_fecha")
_preproceso_builder.add_edge(START, "obtener_clima")

# Fan-in: enriquecer espera a que ambas ramas completen
_preproceso_builder.add_edge("obtener_fecha", "enriquecer")
_preproceso_builder.add_edge("obtener_clima", "enriquecer")

_preproceso_builder.add_edge("enriquecer", END)

# compile() convierte el builder en un Runnable que puede añadirse al padre
preproceso_subgraph = _preproceso_builder.compile()
