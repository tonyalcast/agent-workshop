from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

TAMANO_CHUNK = 800   # caracteres por fragmento
SOLAPAMIENTO = 150   # solape entre fragmentos: no cortar ideas a la mitad

def trocear(texto: str):
    """Divide el texto en fragmentos con solapamiento."""
    chunks = []
    inicio = 0
    while inicio < len(texto):
        chunks.append(texto[inicio:inicio + TAMANO_CHUNK])
        inicio += TAMANO_CHUNK - SOLAPAMIENTO
    return chunks


def main():
    carpeta = Path("docs")
    pdfs = sorted(carpeta.glob("*.pdf"))
    if not pdfs:
        print("No hay PDFs en ./docs.")
        return

    # El modelo de embeddings convierte texto -> vector de 384 dimensiones
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    cliente = chromadb.PersistentClient(path="./chroma_db")

    # Recrear la colección para que la ingesta sea repetible
    try:
        cliente.delete_collection("documentos")
    except Exception:
        pass
    coleccion = cliente.create_collection(name="documentos", embedding_function=embedder)

    total = 0
    for pdf in pdfs:
        reader = PdfReader(pdf)
        for num_pagina, pagina in enumerate(reader.pages, start=1):
            texto = (pagina.extract_text() or "").strip()
            if not texto:
                continue
            for i, chunk in enumerate(trocear(texto)):
                coleccion.add(
                    ids=[f"{pdf.stem}-p{num_pagina}-c{i}"],
                    documents=[chunk],
                    metadatas=[{"fuente": pdf.name, "pagina": num_pagina}],
                )
                total += 1
        print(f"✓ {pdf.name}: {len(reader.pages)} páginas indexadas")

    print(f"\nListo: {total} fragmentos en ./chroma_db")



if __name__ == "__main__":
    main()