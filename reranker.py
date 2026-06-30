import os
from dotenv import load_dotenv
from flashrank import Ranker, RerankRequest
from retreival import load_vector_store, retrieve, generate

load_dotenv()

TOP_K_RETRIEVE = 6   
TOP_K_RERANK = 3     

def load_reranker():
    print('loading reranker model')
    model= Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    return model

def rerank(reranker, question, chunks, top_k=TOP_K_RERANK):
    """
    Score each chunk against the question and rank them 
    """
    passages = [{"text": c["text"]} for c in chunks]
    request = RerankRequest(query=question, passages=passages)
    results = reranker.rerank(request)
    
    for i, chunk in enumerate(chunks):
        chunk["rerank_score"] = round(results[i]["score"], 4)
    
    reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]

def ask_with_rerank(question, reranker=None):
    
    if reranker is None:
        reranker = load_reranker()
    
    vectorstore = load_vector_store()
    
    # stage 1 - retrieve more chunks than needed
    chunks = retrieve(vectorstore=vectorstore, question=question, top_k=6)  
    
    # stage 2 - rerank and keep best ones
    reranked_chunks = rerank(reranker, question, chunks)
    
    # stage 3 - generate with reranked chunks
    result = generate(question=question, chunks=reranked_chunks)
    
    # add rerank scores to sources
    result["sources"] = [
    {
        "source": c["source"],
        "chunk_index": c["chunk_index"],
        "retrieval_score": c["score"],
        "rerank_score": c["rerank_score"],
        "text": c["text"]  # add this line
    }
    for c in reranked_chunks
]
    
    return result

if __name__ == "__main__":
    reranker = load_reranker()
    question = "Where is 101 Park Avenue located?"
    result = ask_with_rerank(question=question, reranker=reranker)
    
    print("Answer:", result["answer"])
    print("\nSources after reranking:")
    for s in result["sources"]:
        print(f"  - {s['source']}")
        print(f"    retrieval score: {s['retrieval_score']}")
        print(f"    rerank score:    {s['rerank_score']}")
