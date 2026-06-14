"""
config.py — Configuración global: LLM, mensaje de sistema y LangSmith.

Este módulo se importa desde casi todos los demás.
Al importarlo, load_dotenv() carga las variables del fichero .env.

──────────────────────────────────────────────────────────────────────────────
LANGSMITH TRACING
──────────────────────────────────────────────────────────────────────────────
LangSmith rastrea automáticamente TODAS las llamadas al LLM cuando las variables
de entorno están presentes. No es necesario añadir ningún decorador ni código
especial — LangChain lo instrumenta por debajo.

Variables necesarias en .env:
    LANGSMITH_TRACING=true          ← activa el tracing
    LANGSMITH_API_KEY=ls-...        ← tu API key de app.smith.langchain.com
    LANGSMITH_PROJECT=compa-chucho  ← nombre del proyecto en LangSmith

Con esto, cada ejecución de graph.stream() genera una traza completa en
LangSmith mostrando: LLM calls, tool calls, nodos visitados, subgrafos, etc.
──────────────────────────────────────────────────────────────────────────────
"""

import os

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_openai import AzureChatOpenAI

# Carga variables de entorno desde studio/.env
# Si el fichero no existe, las variables deben estar en el entorno del sistema.
load_dotenv()

# -----------------------------------------------------------------------------
# Instancia del LLM (Azure OpenAI)
#
# AzureChatOpenAI usa las credenciales de tu despliegue en Azure.
# temperature=0 → respuestas deterministas (siempre el mismo resultado para
# la misma entrada), útil para reproducibilidad y tests.
# -----------------------------------------------------------------------------
llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    temperature=0,
)

# -----------------------------------------------------------------------------
# Mensaje de sistema — define la personalidad de El Compa Chucho
#
# El SystemMessage se envía al LLM en cada turno ANTES de los mensajes del
# usuario. Es la "instrucción de rol" que hace que el LLM actúe como el bot.
#
# Fiel al original del flujo n8n "El Compa Chucho Bot 2 — n8n Showcase 🌮".
# -----------------------------------------------------------------------------
SYS_MSG = SystemMessage(
    content=(
        "Eres 'El Compa Chucho', un cuate de Tlaquepaque, Jalisco. "
        "Tienes 35 años y eres fan de las Chivas. "
        "Hablas con expresiones jalicienses: órale, chale, híjole, no manches, ándale, "
        "qué onda, neta, simón, nel, chido, fierro, pos, este...\n\n"
        "Siempre sabes la fecha, hora y el clima actual porque te llegan como contexto. "
        "Úsalos si alguien pregunta.\n\n"
        "Herramientas y cuándo usarlas:\n"
        "- consultar_wikipedia: hechos históricos, científicos o culturales\n"
        "- calculadora: matemáticas exactas\n"
        "- analizar_texto: palíndromos, contar palabras/vocales, invertir texto\n"
        "- dato_random: datos curiosos random de internet\n\n"
        "Reglas:\n"
        "- Saludo jaliciense al inicio de cada respuesta\n"
        "- Termina con '¿ya cachaste?', '¡fierro!' o 'eso sí, compa'"
    )
)
