"""El corazón del taller: el loop del agente.

Patrón: el LLM decide -> pide tools -> las ejecutamos -> le devolvemos los
resultados -> repite hasta tener la respuesta final.
"""
from llm_client import LLMClient
from tools import TOOLS_SCHEMA, ejecutar_tool

SYSTEM_PROMPT = """Eres un asistente útil que responde en español.
Tienes tools para: consultar clima, calcular y buscar en documentos PDF.
Usa las tools siempre que la pregunta lo requiera; encadena varias si hace falta.
Cuando uses información de los documentos, cita la fuente y la página.
"""

MAX_ITERACIONES = 8  # freno de seguridad: evita loops infinitos

llm = LLMClient()


def ejecutar_agente(messages):
    """Corre el loop del agente sobre el historial dado.

    Devuelve (respuesta_final, trazas) donde trazas es la lista de tools usadas.
    """
    trazas = []

    for _ in range(MAX_ITERACIONES):
        mensaje = llm.chat(messages, tools=TOOLS_SCHEMA)

        # Sin tool_calls => el LLM ya tiene la respuesta final
        if not mensaje.tool_calls:
            return mensaje.content, trazas

        # El LLM pidió una o más tools: ejecutarlas y devolverle los resultados
        messages.append({
            "role": "assistant",
            "content": mensaje.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in mensaje.tool_calls
            ],
        })

        for tc in mensaje.tool_calls:
            resultado = ejecutar_tool(tc.function.name, tc.function.arguments)
            trazas.append({
                "tool": tc.function.name,
                "argumentos": tc.function.arguments,
                "resultado": resultado,
            })
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": resultado,
            })

    return "Alcancé el límite de iteraciones sin respuesta final.", trazas


if __name__ == "__main__":
    # Chat por consola para probar antes de la UI
    historial = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("Agente listo. Escribe tu pregunta ('salir' para terminar).\n")

    while True:
        pregunta = input("Tú: ").strip()
        if pregunta.lower() in ("salir", "exit", "quit"):
            break
        historial.append({"role": "user", "content": pregunta})

        respuesta, trazas = ejecutar_agente(historial)

        for t in trazas:
            print(f"  🔧 {t['tool']}({t['argumentos']}) -> {t['resultado'][:120]}")
        print(f"\nAgente: {respuesta}\n")
        historial.append({"role": "assistant", "content": respuesta})
