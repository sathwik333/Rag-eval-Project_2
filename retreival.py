import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

load_dotenv()

chroma_dir = 'data/chroma'
collection_name= 'hotpotqa'
top_k = 6

def load_vector_store():

    embeddings= OpenAIEmbeddings(model='text-embedding-3-small')

    vector_store= Chroma(
        persist_directory=chroma_dir,
        embedding_function=embeddings,
        collection_name=collection_name
    )

    return vector_store

def retrieve(question, vectorstore, top_k=6):
    """ retrieve the top_K chunks from the vector store"""
    result = vectorstore.similarity_search_with_score(question,k=top_k)

    chunks=[]

    for doc, score in result:
        chunks.append({
            "text": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "chunk_index": doc.metadata.get("chunk_index", 0),
            "score": round(score, 4)
        })
    return chunks

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Answer the question using the context "
     "provided below. Extract the answer directly from the context. "
     "If the answer is clearly present in the context, state it confidently. "
     "Only say 'I don't have enough information' if the answer is truly absent.\n\n"
     "Context:\n{context}"),
    ("human", "{question}")
])

def generate(question, chunks):
    '''transform chunks into context and generate the answer to the question'''

    context = "\n\n".join([
        f"[Source: {c['source']}]\n{c['text']}"
        for c in chunks
    ])

    llm = ChatOpenAI(model='gpt-4o-mini', temperature=0)
    chain= RAG_PROMPT | llm

    result = chain.invoke({'context':context, 'question': question})

    return {
        "question": question,
        "answer": result.content,
        "sources": [
            {"source": c["source"], "chunk_index": c["chunk_index"], "score": c["score"]}
            for c in chunks
        ]
    }

# --- main rag function ---
def ask(question):
    vectorstore = load_vector_store()
    chunks = retrieve(vectorstore=vectorstore, question=question)
    result = generate(question=question, chunks=chunks)
    return result

if __name__ == "__main__":
    question = "what is anfield and where is park avenue?"
    result = ask(question)
    print("Answer:", result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  - {s['source']} (chunk {s['chunk_index']}, score {s['score']})")

    

