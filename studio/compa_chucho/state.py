"""
state.py — Definición de todos los estados del grafo y subgrafos.

En LangGraph, el "estado" es un diccionario tipado que fluye por todos los nodos.
Cada nodo recibe el estado actual, hace su trabajo y devuelve un diccionario
con los campos que quiere actualizar. LangGraph fusiona esos cambios en el estado.

Hay dos tipos de campos en el estado:
  - Campos normales (str, bool, dict...): el nuevo valor REEMPLAZA al antiguo.
  - Campos con Annotated + reducer: el reducer decide cómo fusionar.
    Usamos `operator.add` para listas → los nuevos elementos se AÑADEN a los existentes.

Los subgrafos tienen su propio estado. Los campos que coinciden en nombre con el
estado padre se comparten (se pasan al subgrafo y/o se devuelven al padre).
Los campos que SOLO existen en el subgrafo son privados (no contaminan al padre).
"""

import operator
from typing import List

from typing_extensions import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import MessagesState


# =============================================================================
# ESTADO PRINCIPAL — fluye por todos los nodos del grafo padre
# =============================================================================

class State(MessagesState):
    """Estado global del agente El Compa Chucho.

    Hereda de MessagesState, que ya incluye:
        messages: Annotated[List[BaseMessage], add_messages]
    El reducer add_messages AÑADE mensajes nuevos en vez de reemplazar la lista.
    Eso permite mantener el historial completo de la conversación.

    Campos propios:
        summary         Resumen acumulado de la conversación (lo genera summary_subgraph).
                        Es un str normal → cada actualización reemplaza el anterior.

        parallel_outputs Lista de strings generados en paralelo (resumen + análisis).
                        Annotated con operator.add → cada subgrafo AÑADE sus strings,
                        nunca se pierden los de las otras ramas paralelas.

        context_info    Contexto enriquecido con fecha y clima (lo genera preproceso).
                        Se reemplaza en cada turno con datos frescos.

        tool_approval   True si el usuario aprobó ejecutar las herramientas, False si no.
                        Lo establece confirmar_tools (nodo HITL).

        temas_wikipedia  Temas/entidades extraídos del último mensaje del usuario.
                        Gateway del map-reduce → se pasa a send_to_buscar.

        wiki_extractos  Resultados del MAP: cada copia de buscar_wikipedia_map añade
                        su extracto de Wikipedia. operator.add porque N nodos paralelos
                        escriben a la vez.

        contexto_wikipedia  Contexto consolidado del REDUCE: todos los extractos de
                        Wikipedia unidos. Se inyecta en el system prompt del agente
                        en el siguiente turno para enriquecer sus respuestas.
    """

    summary: str
    parallel_outputs: Annotated[List[str], operator.add]
    context_info: str
    tool_approval: bool
    temas_wikipedia: List[str]
    wiki_extractos: Annotated[List[str], operator.add]
    contexto_wikipedia: str


# =============================================================================
# ESTADOS DE SUBGRAFOS
# Cada subgrafo tiene su propio TypedDict.
# Regla: campos con el mismo nombre que en State → compartidos con el padre.
#        campos que NO existen en State → privados del subgrafo.
# =============================================================================

class PreprocesSubgraphState(TypedDict):
    """Estado del subgrafo de pre-procesamiento (fecha + clima).

    context_info  Compartido: el subgrafo escribe aquí y el padre lo lee.
    fecha_str     PRIVADO: solo existe dentro del subgrafo, el padre no lo ve.
    clima_str     PRIVADO: igual que fecha_str.
    """

    context_info: str   # compartido con padre (salida)
    fecha_str: str      # privado — resultado del nodo obtener_fecha
    clima_str: str      # privado — resultado del nodo obtener_clima


class PreprocesSubgraphOutputState(TypedDict):
    """Esquema de salida del subgrafo de preproceso.

    output_schema define QUÉ campos del subgrafo se escriben de vuelta al padre.
    Solo context_info sale; fecha_str y clima_str quedan dentro del subgrafo.
    """

    context_info: str


class SummarySubgraphState(TypedDict):
    """Estado del subgrafo generador de resúmenes.

    messages       Compartido: el subgrafo lee el historial del padre.
    summary        Compartido: el subgrafo lo lee y lo devuelve actualizado.
    clean_messages PRIVADO: versión limpia del historial, solo vive aquí.
    """

    messages: List[BaseMessage]        # compartido con padre (entrada)
    summary: str                       # compartido con padre (entrada + salida)
    clean_messages: List[BaseMessage]  # privado — historial sin tool calls


class SummarySubgraphOutputState(TypedDict):
    """Campos que el summary_subgraph devuelve al padre."""

    summary: str               # resumen actualizado
    parallel_outputs: List[str]  # se añadirá al acumulador del padre


class AnalysisSubgraphState(TypedDict):
    """Estado del subgrafo de análisis de métricas.

    messages  Compartido: lee el historial para contar roles y herramientas.
    metrics   PRIVADO: dict de métricas calculadas, no sale al padre.
    """

    messages: List[BaseMessage]  # compartido con padre (entrada)
    metrics: dict                # privado — dict con conteos


class AnalysisSubgraphOutputState(TypedDict):
    """Campos que el analysis_subgraph devuelve al padre."""

    parallel_outputs: List[str]  # se añadirá al acumulador del padre


class WikiMapState(TypedDict):
    """Estado privado de cada invocación Send en el map-reduce.

    La Send API crea una copia de buscar_wikipedia_map por cada tema.
    Cada copia recibe su propio WikiMapState con un tema distinto.
    Este estado NO existe en el grafo padre — es completamente privado del MAP.
    """

    tema: str   # término a buscar en Wikipedia
