"""UI del agente con Streamlit: chat con trazas visibles de las tools."""
import streamlit as st

from agente import SYSTEM_PROMPT, ejecutar_agente

st.set_page_config(page_title="Agente de IA - Taller", page_icon="🤖")
st.title("🤖 Agente de IA — Taller E2E")
st.caption("Clima en vivo + calculadora + RAG sobre PDFs, con tool calling encadenado.")

# Historial persistente entre interacciones de la UI
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
if "trazas" not in st.session_state:
    st.session_state.trazas = {}  # índice del mensaje -> tools usadas

# Pintar la conversación previa (sin el system prompt)
for i, msg in enumerate(st.session_state.messages):
    if msg["role"] == "system" or "tool_calls" in msg or msg["role"] == "tool":
        continue
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Trazas asociadas a esta respuesta del asistente
        for t in st.session_state.trazas.get(i, []):
            with st.expander(f"🔧 {t['tool']}({t['argumentos']})"):
                st.code(t["resultado"])

# Entrada del usuario
if pregunta := st.chat_input("Pregúntame algo (clima, cálculos, reglamento)..."):
    st.session_state.messages.append({"role": "user", "content": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)

    with st.chat_message("assistant"):
        with st.spinner("Pensando y usando tools..."):
            respuesta, trazas = ejecutar_agente(st.session_state.messages)

        for t in trazas:
            with st.expander(f"🔧 {t['tool']}({t['argumentos']})"):
                st.code(t["resultado"])
        st.markdown(respuesta)

    st.session_state.messages.append({"role": "assistant", "content": respuesta})
    st.session_state.trazas[len(st.session_state.messages) - 1] = trazas

# Barra lateral con ayuda
with st.sidebar:
    st.header("Prueba el agente")
    st.markdown(
        "**Pregunta de éxito (3 tools):**\n\n"
        "_¿Qué temperatura hace en Miami y cuánto es en Fahrenheit? "
        "¿Y cuál es el horario de la biblioteca según el reglamento?_"
    )
    if st.button("🗑️ Reiniciar conversación"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.session_state.trazas = {}
        st.rerun()
