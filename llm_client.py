"""Cliente LLM: contrato propio que desacopla del proveedor.

Si mañana cambiamos Groq por otro proveedor, solo se toca este archivo.
"""
import os

from dotenv import load_dotenv

load_dotenv()

MODELO = "llama-3.3-70b-versatile"


class LLMClient:
    def __init__(self):
        self.mock = os.getenv("MOCK", "0") == "1"
        if not self.mock:
            from groq import Groq  # import perezoso: en mock no hace falta
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError("Falta GROQ_API_KEY en .env (copia .env.example)")
            self.client = Groq(api_key=api_key)

    def chat(self, messages, tools=None):
        """Recibe historial de mensajes; devuelve el mensaje del asistente.

        El mensaje puede traer .content (texto) o .tool_calls (peticiones de tools).
        """
        if self.mock:
            return _MockMessage()

        respuesta = self.client.chat.completions.create(
            model=MODELO,
            messages=messages,
            tools=tools,
            temperature=0.2,  # baja: queremos un agente predecible
        )
        return respuesta.choices[0].message


class _MockMessage:
    """Respuesta fija para probar sin API key (MOCK=1)."""
    content = "Hola, soy una respuesta simulada (modo MOCK). Configura GROQ_API_KEY para usar el modelo real."
    tool_calls = None
