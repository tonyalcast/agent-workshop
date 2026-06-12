"""Tools del agente: clima (API externa), calculadora y búsqueda RAG.

Cada tool tiene: (1) una función Python y (2) un schema JSON que el LLM lee
para decidir cuándo y cómo llamarla.
"""
import json

import requests


# ---------- Tool 1: clima (Open-Meteo, gratis y sin API key) ----------

def obtener_clima(ciudad: str) -> str:
    # Geocodificar la ciudad -> lat/lon
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": ciudad, "count": 1, "language": "es"},
        timeout=10,
    ).json()
    if not geo.get("results"):
        return f"No encontré la ciudad '{ciudad}'."
    lugar = geo["results"][0]

    # Clima actual en esa coordenada
    clima = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lugar["latitude"],
            "longitude": lugar["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        },
        timeout=10,
    ).json()["current"]

    return (
        f"Clima en {lugar['name']}, {lugar.get('country', '')}: "
        f"{clima['temperature_2m']}°C, humedad {clima['relative_humidity_2m']}%, "
        f"viento {clima['wind_speed_10m']} km/h."
    )


# ---------- Tool 2: calculadora ----------

def calcular(expresion: str) -> str:
    # Solo caracteres aritméticos: evita ejecutar código arbitrario
    permitidos = set("0123456789+-*/(). ")
    if not set(expresion) <= permitidos:
        return "Expresión inválida: solo se permiten números y + - * / ( )."
    try:
        return f"{expresion} = {eval(expresion)}"
    except Exception as e:
        return f"Error al calcular: {e}"


# ---------- Tool 3: búsqueda en la base de conocimiento (RAG) ----------

def buscar_conocimiento(pregunta: str) -> str:
    import chromadb
    from chromadb.utils import embedding_functions

    try:
        cliente = chromadb.PersistentClient(path="./chroma_db")
        coleccion = cliente.get_collection(
            name="documentos",
            embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            ),
        )
    except Exception:
        return "Base de conocimiento no inicializada. Ejecuta primero: python ingest.py"

    # Los 3 fragmentos más cercanos en el espacio vectorial (similitud coseno)
    resultados = coleccion.query(query_texts=[pregunta], n_results=3)
    fragmentos = []
    for doc, meta in zip(resultados["documents"][0], resultados["metadatas"][0]):
        fragmentos.append(f"[{meta['fuente']}, página {meta['pagina']}]\n{doc}")
    return "\n\n---\n\n".join(fragmentos)


# ---------- Schemas: lo que el LLM "ve" de cada tool ----------

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "obtener_clima",
            "description": "Consulta el clima actual de una ciudad (temperatura en °C, humedad y viento).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ciudad": {"type": "string", "description": "Nombre de la ciudad, ej. 'Bogotá'"},
                },
                "required": ["ciudad"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calcular",
            "description": "Evalúa una expresión aritmética. Útil para conversiones, ej. Celsius a Fahrenheit: (C * 9/5) + 32.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expresion": {"type": "string", "description": "Expresión aritmética, ej. '(25 * 9/5) + 32'"},
                },
                "required": ["expresion"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "buscar_conocimiento",
            "description": "Busca en los documentos PDF indexados (reglamentos, manuales). Devuelve fragmentos con fuente y página.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pregunta": {"type": "string", "description": "Pregunta o términos a buscar en los documentos"},
                },
                "required": ["pregunta"],
            },
        },
    },
]

# Mapa nombre -> función, para ejecutar lo que pida el LLM
FUNCIONES = {
    "obtener_clima": obtener_clima,
    "calcular": calcular,
    "buscar_conocimiento": buscar_conocimiento,
}


def ejecutar_tool(nombre: str, argumentos_json: str) -> str:
    """Ejecuta la tool pedida por el LLM y devuelve el resultado como texto."""
    funcion = FUNCIONES.get(nombre)
    if funcion is None:
        return f"Tool desconocida: {nombre}"
    try:
        argumentos = json.loads(argumentos_json)
        return funcion(**argumentos)
    except Exception as e:
        return f"Error ejecutando {nombre}: {e}"
