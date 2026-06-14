"""
main.py — Punto de entrada del agente. Bucle de teclado + gestión de HITL.

Este fichero es el único que el usuario ejecuta directamente:
    python main.py

Responsabilidades:
  1. Crear una configuración de sesión (thread_id único por ejecución).
  2. Recoger mensajes del usuario por teclado.
  3. Enviar cada mensaje al grafo con graph.stream().
  4. Mostrar los mensajes del agente en tiempo real (stream_mode="values").
  5. Detectar y gestionar interrupciones HITL (interrupt/resume).
  6. Mostrar el reporte de análisis al final de cada turno.

CONCEPTO: THREAD_ID Y MEMORIA MULTI-TURNO
──────────────────────────────────────────────────────────────────────────────
El thread_id identifica una "conversación". Con el mismo thread_id:
  - LangGraph carga el checkpoint guardado en SQLite.
  - El historial de messages se acumula (add_messages no reemplaza, añade).
  - El agente recuerda todo lo que se dijo antes.

Con un thread_id distinto → conversación nueva sin memoria.
En este script generamos un UUID al arrancar → cada ejecución es una sesión nueva.
Para continuar una conversación existente, habría que pasar el thread_id antiguo.

CONCEPTO: STREAM_MODE="VALUES"
──────────────────────────────────────────────────────────────────────────────
graph.stream() tiene varios modos:
  - "values": emite el estado COMPLETO después de cada nodo.
  - "updates": emite solo los CAMBIOS después de cada nodo.
  - "messages": emite token a token (streaming del LLM).

Usamos "values" para poder leer state["messages"][-1] y mostrar el último
mensaje, igual que hace el original agente_sqlite.
"""

import sys
import uuid

# Configurar stdout para UTF-8 (necesario en Windows para mostrar emojis y tildes)
sys.stdout.reconfigure(encoding="utf-8")

from langchain_core.messages import HumanMessage
from langgraph.types import Command  # Command(resume=...) reanuda un interrupt()

# Prompt diseñado para ejercitar DOS mecanismos a la vez:
#   1. Las 4 tools vía HITL (el LLM las llama explícitamente).
#   2. El map-reduce Wikipedia: extraer_temas extrae palabras ≥5 chars del
#      HumanMessage. Al poner "Fotosíntesis", "Einstein", "relatividad" al
#      inicio (antes del límite de 3), el map-reduce busca esos 3 temas en
#      paralelo y el agente tendrá ese contexto disponible en el turno siguiente.
SUPER_PROMPT = (
    "Fotosíntesis, Einstein, relatividad — quiero entender estos temas. "
    "Pero primero, usa TODAS tus herramientas:\n"
    "1. Busca en Wikipedia: 'fotosíntesis'.\n"
    "2. Calcula sqrt(1764) + 3 * (7 + 5).\n"
    "3. Analiza este texto — ¿es palíndromo?: 'Anilina'.\n"
    "4. Dame un dato curioso random de internet.\n"
    "Usa: consultar_wikipedia, calculadora, analizar_texto, dato_random. Todas."
)

# Importar el grafo compilado (esto también genera graph.png si es posible)
from compa_chucho import graph


def _stream(stream_input, config: dict, seen_ids: set) -> None:
    """Itera sobre los eventos del grafo y muestra los mensajes nuevos.

    stream_input puede ser:
      - dict con {"messages": [HumanMessage(...)]} para un turno nuevo.
      - Command(resume=respuesta) para reanudar un interrupt().

    seen_ids evita mostrar el mismo mensaje dos veces si el estado se emite
    varias veces (puede ocurrir cuando múltiples nodos escriben al estado).

    Args:
        stream_input: Input para graph.stream() (dict o Command).
        config:       Configuración con thread_id para el checkpoint.
        seen_ids:     Conjunto de IDs de mensajes ya mostrados (se modifica in-place).
    """
    for event in graph.stream(stream_input, config, stream_mode="values"):
        msgs = event.get("messages") or []
        if not msgs:
            continue  # algunos eventos no tienen mensajes (actualizaciones de otros campos)

        last = msgs[-1]
        # Usar el id del mensaje como clave; si no tiene, usar id() del objeto
        key = getattr(last, "id", None) or id(last)

        if key not in seen_ids:
            seen_ids.add(key)
            last.pretty_print()  # muestra el mensaje con formato legible en terminal


def run_turn(config: dict, user_input: str) -> None:
    """Ejecuta un turno completo de conversación, gestionando HITL si hay interrupciones.

    Flujo:
      1. Enviar el mensaje del usuario al grafo.
      2. Mostrar la respuesta del agente conforme llega (stream).
      3. Comprobar si el grafo se ha pausado por interrupt() (HITL).
      4. Si hay interrupt: mostrar la pregunta al usuario, recoger s/n, reanudar.
      5. Repetir 3-4 hasta que no haya más interrupciones (el grafo llegó a END).

    El while loop es necesario porque puede haber múltiples interrupciones en un
    turno (p.ej. el LLM pide herramienta A, apruebas, ejecuta, pide herramienta B,
    vuelves a aprobar...).

    Args:
        config:     Configuración con thread_id.
        user_input: Texto introducido por el usuario.
    """
    seen_ids: set = set()

    # Primer stream: turno nuevo con el mensaje del usuario
    _stream({"messages": [HumanMessage(content=user_input)]}, config, seen_ids)

    # Comprobar si el grafo está pausado esperando respuesta humana
    state = graph.get_state(config)

    while state.tasks:
        # state.tasks contiene las tareas pendientes (nodos que no han terminado).
        # Cada tarea puede tener una lista de .interrupts (objetos Interrupt).
        all_interrupts = [
            intr
            for task in state.tasks
            for intr in task.interrupts
        ]

        if not all_interrupts:
            # Hay tareas pendientes pero sin interrupts → el grafo está procesando.
            # En la práctica no debería ocurrir aquí, pero es una salvaguarda.
            break

        # Mostrar la pregunta del interrupt (el valor que se pasó a interrupt())
        print(f"\n[HITL] {all_interrupts[0].value}")

        try:
            human_response = input("Tu respuesta > ").strip()
        except EOFError:
            # En entornos sin stdin (tests, pipes) → cancelar por defecto
            human_response = "n"

        # Reanudar el grafo pasando la respuesta del usuario
        # Command(resume=...) hace que interrupt() devuelva human_response
        _stream(Command(resume=human_response), config, seen_ids)

        # Volver a comprobar si hay más interruptions
        state = graph.get_state(config)


def run_update_state_demo(config: dict) -> None:
    """Demo de update_state: inyecta SUPER_PROMPT en el checkpoint sin pasar por stream().

    CONCEPTO: UPDATE_STATE
    ──────────────────────────────────────────────────────────────────────────────
    update_state() modifica el checkpoint directamente desde fuera del grafo.
    No ejecuta ningún nodo — solo escribe en la base de datos del checkpointer.

    Diferencia clave con stream():
      - stream({"messages": [msg]}, config) → añade msg Y ejecuta el grafo.
      - update_state(config, {"messages": [msg]}) → solo añade msg al checkpoint.
        Luego stream(None, config) reanuda la ejecución desde ese estado.

    as_node="__start__" indica que la actualización ocurre como si viniera del
    nodo inicial, por lo que el grafo continuará desde 'preproceso' al reanudar.
    """
    print("\n[update_state] Inyectando super-prompt directamente en el checkpoint...")
    print(f"  → {SUPER_PROMPT[:80]}...\n")

    # Modifica el estado del checkpoint SIN ejecutar el grafo.
    # add_messages (el reducer de State.messages) AÑADE el HumanMessage al historial.
    # as_node="__start__" → el grafo reanudará desde el primer nodo real ('preproceso').
    graph.update_state(
        config,
        {"messages": [HumanMessage(content=SUPER_PROMPT)]},
        as_node="__start__",
    )

    seen_ids: set = set()
    # stream(None) reanuda desde el checkpoint modificado por update_state.
    # El grafo ve SUPER_PROMPT como el último HumanMessage y arranca desde 'preproceso'.
    _stream(None, config, seen_ids)

    # Gestión de HITL idéntica a run_turn (el LLM pedirá aprobación para cada tool)
    state = graph.get_state(config)
    while state.tasks:
        all_interrupts = [
            intr
            for task in state.tasks
            for intr in task.interrupts
        ]
        if not all_interrupts:
            break
        print(f"\n[HITL] {all_interrupts[0].value}")
        try:
            human_response = input("Tu respuesta > ").strip()
        except EOFError:
            human_response = "s"
        _stream(Command(resume=human_response), config, seen_ids)
        state = graph.get_state(config)


def print_turn_report(config: dict) -> None:
    """Muestra el resumen de análisis al final del turno.

    Al final de cada turno (cuando el agente ha dado su respuesta), los
    subgrafos de análisis y el map-reduce habrán actualizado el estado.
    Esta función lee esos valores y los muestra en terminal.

    parallel_outputs: strings generados por summary_subgraph y analysis_subgraph.
    contexto_wikipedia: contexto Wikipedia generado por el map-reduce.
    """
    values = graph.get_state(config).values

    # Mostrar los últimos 4 parallel_outputs (se acumulan entre turnos con operator.add)
    parallel = values.get("parallel_outputs", [])
    if parallel:
        print("\n" + "─" * 60)
        print("Parallel outputs (resumen + análisis):")
        for out in parallel[-4:]:
            print(f"  • {out}")

    # Mostrar el contexto Wikipedia generado por el map-reduce si existe
    contexto = values.get("contexto_wikipedia", "")
    if contexto:
        print(f"\n{'─'*60}\nWikipedia context (map-reduce):\n{contexto}\n{'─'*60}")


def main() -> None:
    """Punto de entrada: bucle principal de la conversación por teclado.

    Crea un thread_id único para esta sesión y entra en el bucle interactivo.
    El usuario escribe mensajes y recibe respuestas de El Compa Chucho.
    'salir', 'exit', 'quit' o 'q' terminan el programa.
    Ctrl+C también termina limpiamente.
    """
    # Nuevo UUID por sesión → cada ejecución es una conversación independiente
    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}

    print("=" * 60)
    print("🌮  El Compa Chucho — Agente LangGraph  🌮")
    print(f"   Thread ID: {thread_id}")
    print("   Escribe 'salir' para terminar.")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("Tú > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n¡Órale, cuídese compa!")
            break

        if not user_input:
            continue  # ignorar líneas vacías

        if user_input.lower() in ("salir", "exit", "quit", "q"):
            print("¡Fierro compa, nos vidrios!")
            break

        if user_input == "!tools":
            # Demo de update_state: inyecta SUPER_PROMPT en el checkpoint
            # y reanuda el grafo sin pasar el mensaje por stream().
            run_update_state_demo(config)
            print_turn_report(config)
            print()
            continue

        run_turn(config, user_input)
        print_turn_report(config)
        print()  # línea en blanco entre turnos


if __name__ == "__main__":
    main()
