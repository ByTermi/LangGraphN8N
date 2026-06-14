"""
tools.py — Herramientas disponibles para El Compa Chucho.

En LangGraph (y LangChain), una "tool" es una función Python que el LLM
puede decidir llamar cuando lo necesita. El flujo es:
  1. Se llama a llm.bind_tools(TOOLS) → el LLM conoce las herramientas.
  2. El LLM responde con un AIMessage que incluye "tool_calls" (qué herramienta
     llamar y con qué argumentos).
  3. El ToolNode ejecuta las funciones y devuelve ToolMessages con los resultados.
  4. El LLM recibe los resultados y genera la respuesta final al usuario.

El decorador @tool hace tres cosas:
  - Convierte la función en un objeto Tool de LangChain.
  - Extrae el nombre y descripción del docstring (el LLM los lee para decidir
    cuándo usar cada herramienta — escríbelos claros).
  - Extrae el schema de los argumentos del type hint.

Equivalencias con el flujo n8n original:
  consultar_wikipedia ← nodo "Wikipedia"
  calculadora         ← nodo "Calculadora"
  analizar_texto      ← nodo "Analizar Texto" (jsCode)
  dato_random         ← nodo "Cat Fact Random" (jsCode → catfact.ninja)
"""

import math
import re

import requests
from langchain_core.tools import tool


@tool
def consultar_wikipedia(query: str) -> str:
    """Busca información en Wikipedia en español. Úsala para hechos históricos, científicos o culturales.

    Args:
        query: Término o pregunta a buscar en Wikipedia.
    """
    # La API de Wikipedia devuelve el extracto introductorio del artículo.
    # Limitamos a 1000 caracteres para no saturar el contexto del LLM.
    try:
        params = {
            "action": "query",
            "prop": "extracts",
            "exintro": True,       # solo la introducción del artículo
            "explaintext": True,   # texto plano, sin HTML
            "titles": query,
            "format": "json",
            "redirects": 1,        # seguir redirecciones automáticas
        }
        headers = {"User-Agent": "CompaChuchoBot/1.0 (jaimenovillobenito@gmail.com)"}
        resp = requests.get("https://es.wikipedia.org/w/api.php", params=params, headers=headers, timeout=8)
        pages = resp.json().get("query", {}).get("pages", {})

        # La API devuelve un dict donde las claves son IDs de página.
        # Iteramos hasta encontrar la primera página con contenido.
        for page in pages.values():
            extract = page.get("extract", "")
            if extract:
                return extract[:1000]  # truncar para no exceder el contexto

        return f"No encontré información sobre '{query}' en Wikipedia."
    except Exception as e:
        return f"Error consultando Wikipedia: {e}"


@tool
def calculadora(expresion: str) -> str:
    """Evalúa expresiones matemáticas. Úsala para cálculos exactos.

    Args:
        expresion: Expresión matemática, p.ej. '2 + 2', 'sqrt(16)', '3 * (4 + 5)'.
    """
    # Usamos eval() pero con un entorno seguro que solo expone funciones de math.
    # NO exponemos __builtins__ para evitar llamadas peligrosas como open(), exec(), etc.
    try:
        # Construir entorno seguro con las funciones del módulo math (sin, cos, sqrt...)
        safe_env = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        safe_env["__builtins__"] = {}  # bloquear builtins peligrosos

        # Validar caracteres permitidos antes de evaluar
        if re.search(r"[^\d+\-*/().,% \ta-zA-Z_]", expresion):
            return "Expresión no permitida."

        result = eval(expresion, safe_env)  # noqa: S307 — entorno restringido, es seguro
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def analizar_texto(texto: str) -> str:
    """Analiza un texto: cuenta palabras, detecta palíndromos, invierte frases, cuenta vocales.

    Args:
        texto: Texto a analizar.
    """
    # Contar elementos básicos del texto
    palabras = len(texto.strip().split())
    caracteres = len(texto)
    vocales = len(re.findall(r"[aeiouáéíóúü]", texto, re.IGNORECASE))

    # Invertir el texto carácter a carácter
    invertido = texto[::-1]

    # Detectar palíndromo: normalizar a minúsculas y quitar no-alfanuméricos
    # para que "Anilina" y "A man a plan a canal Panama" se detecten correctamente
    limpio = re.sub(r"[^a-z0-9]", "", texto.lower())
    es_palindromo = bool(limpio) and limpio == limpio[::-1]

    return (
        f"Texto: '{texto[:60]}'\n"
        f"Palabras: {palabras} | Caracteres: {caracteres} | Vocales: {vocales}\n"
        f"Invertido: '{invertido[:60]}'\n"
        f"{'¡ES PALÍNDROMO! 🎉' if es_palindromo else 'No es palíndromo'}"
    )


@tool
def dato_random(_: str = "") -> str:
    """Obtiene un dato curioso random de internet. Úsala cuando pidan algo curioso.

    Args:
        _: No se usa. Pasar cadena vacía.
    """
    # catfact.ninja es una API pública sin autenticación que devuelve curiosidades
    # sobre gatos. Es el equivalente al nodo "Cat Fact Random" del flujo n8n.
    try:
        resp = requests.get("https://catfact.ninja/fact", timeout=6)
        fact = resp.json().get("fact", "No hay dato disponible.")
        return f"Dato random de internet: {fact} (fuente: catfact.ninja)"
    except Exception as e:
        return f"Error obteniendo dato random: {e}"


# Lista de todas las herramientas disponibles para el agente.
# Se usa en agente.py (llm.bind_tools) y en grafo.py (ToolNode).
TOOLS = [consultar_wikipedia, calculadora, analizar_texto, dato_random]
