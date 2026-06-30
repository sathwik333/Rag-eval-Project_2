import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from datasets import load_dataset
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from tqdm import tqdm

load_dotenv()


Data_dir= 'data/documents'
chroma_dir= 'data/chroma'
collection_name= 'hotpotqa'
chunk_size = 500
chunk_overlap = 50
num_of_questions = 100

def load_hotpotqa_question(num_questions = num_of_questions):
    """
    Load a specified number of questions from the HotpotQA dataset. and extract unique
    wikipedia articles"""
    print("Loading HotpotQA dataset...")

    dataset = load_dataset("hotpotqa/hotpot_qa", 'fullwiki', split="train")

    articles = {}

    for item in tqdm(dataset.select(range(num_questions))):
        titles = item['context']['title']
        sentences = item['context']['sentences']

        for title, sent_list in zip(titles, sentences):
            if title not in articles:
                articles[title]= ' '.join(sent_list)

    print(f"Extracted {len(articles)} unique articles")
    return articles

def save_articles(articles):
    """Save each article as a text file in DATA_DIR."""
    os.makedirs(Data_dir, exist_ok=True)
    for title, text in articles.items():
        # clean title for use as filename
        filename = title.replace("/", "_").replace(" ", "_") + ".txt"
        path = os.path.join(Data_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"Title: {title}\n\n{text}")
    print(f"Saved {len(articles)} articles to {Data_dir}")

def chunk_and_embed():
    """chunk the articles and create embeddings and then store them in a Chroma vector store"""

    docs = []
    for filename in os.listdir(Data_dir):
        if filename.endswith(".txt"):
            path = os.path.join(Data_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
                docs.append({"source":filename, "text": text})
        
    print(f"Loaded {len(docs)} documents from {Data_dir}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, 
                                              chunk_overlap=chunk_overlap,
                                              separators=["\n\n", "\n", " ", ""])
    chunks=[]
    metadatas=[]

    for doc in tqdm(docs, desc="Chunking documents"):
        doc_chunks = splitter.split_text(doc['text'])
        for i, chunk in enumerate(doc_chunks):
            chunks.append(chunk)
            metadatas.append({"source": doc['source'], "chunk_id": i})

    print(f"Created {len(chunks)} chunks from {len(docs)} documents")

    embeddings= OpenAIEmbeddings(model='text-embedding-3-small')

    vector_store= Chroma.from_texts(
        texts= chunks,
        embedding = embeddings,
        metadatas = metadatas,
        persist_directory=chroma_dir,
        collection_name=collection_name,
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB at {chroma_dir}")
    return vector_store


def build():
    """Build the ChromaDB vector store from the HotpotQA dataset."""
    articles = load_hotpotqa_question(num_of_questions)
    save_articles(articles)
    chunk_and_embed()


if __name__ == "__main__":
    build()
    


