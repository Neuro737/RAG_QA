from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import faiss
import numpy as np
import torch
from typing import List, Tuple
from langchain.text_splitter import RecursiveCharacterTextSplitter
from openai import OpenAI
import os

# Инициализация моделей для русского языка
class RussianEmbeddingModel:
    def __init__(self):
        self.model = SentenceTransformer('intfloat/multilingual-e5-large')
        self.query_prefix = "query: "
        self.doc_prefix = "passage: "
    
    def embed(self, text: str, is_query: bool = True) -> np.ndarray:
        prefix = self.query_prefix if is_query else self.doc_prefix
        return self.model.encode(prefix + text, normalize_embeddings=True)

class RussianReranker:
    def __init__(self):
        self.model_name = "cointegrated/rubert-tiny2"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.eval()
    
    def rerank(self, query: str, documents: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
        pairs = [[query, doc] for doc in documents]
        features = self.tokenizer(pairs, padding=True, truncation=True, return_tensors="pt", max_length=512)
        
        with torch.no_grad():
            scores = self.model(**features).logits.squeeze(1).tolist()
        
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return scored_docs[:top_k]

class RussianTextProcessor:
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 400, chunk_overlap: int = 100) -> List[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "(?<=\. )", " ", ""],
            length_function=len
        )
        return splitter.split_text(text)

class FAISSIndexer:
    def __init__(self, use_gpu: bool = False):
        self.use_gpu = use_gpu
    
    def create_index(self, embeddings: np.ndarray) -> faiss.Index:
        dim = embeddings.shape[1]
        index = faiss.IndexHNSWFlat(dim, 32)
        
        if self.use_gpu and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
        
        index.add(embeddings)
        return index

class RussianRAGSystem:
    def __init__(self):
        self.embedder = RussianEmbeddingModel()
        self.reranker = RussianReranker()
        self.indexer = FAISSIndexer(use_gpu=True)
        self.llm_client = OpenAI(
            api_key="EMPTY",
            base_url="http:"  # Адрес вашего vLLM сервера
        )
    
    def load_documents(self, text_path: str, summary_path: str) -> Tuple[List[str], np.ndarray, str]:
        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = RussianTextProcessor.chunk_text(text)
        
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = f.read()
        
        embeddings = np.array([self.embedder.embed(chunk, is_query=False) for chunk in chunks])
        return chunks, embeddings, summary
    
    def retrieve(self, query: str, index: faiss.Index, chunks: List[str], k: int = 5) -> List[str]:
        query_embedding = self.embedder.embed(query, is_query=True).astype("float32").reshape(1, -1)
        
        # Первый этап: семантический поиск
        _, indices = index.search(query_embedding, k*3)  # Берем в 3 раза больше кандидатов
        candidates = [chunks[i] for i in indices[0] if i < len(chunks)]
        
        # Второй этап: реранкинг
        reranked = self.reranker.rerank(query, candidates, top_k=k)
        return [doc for doc, score in reranked]
    
    def generate_response(self, question: str, chunks: List[str], summary: str) -> str:
        prompt = self._build_prompt(question, chunks, summary)
        response = self.llm_client.chat.completions.create(
            model="Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8",
            messages=[
                {"role": "system", "content": "Вы - AI ассистент, специализирующийся на анализе документов на русском языке."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            top_p=0.9,
            max_tokens=1024
        )
        return response.choices[0].message.content
    
    def _build_prompt(self, question: str, chunks: List[str], summary: str) -> str:
        chunks_text = "\n\n".join([f"Отрывок {i+1}:\n{chunk}" for i, chunk in enumerate(chunks)])
        
        return f"""Анализ документа и ответ на вопрос:

Контекст документа:
{summary}

Релевантные отрывки:
{chunks_text}

Вопрос:
{question}

Проанализируй предоставленные отрывки и дай развернутый ответ на русском языке. В ответе:
1. Четко ответь на вопрос
2. Укажи номера отрывков, на которые ты опирался
3. Сохраняй официально-деловой стиль
4. Если информации недостаточно - укажи это

Ответ:"""

def main():
    rag = RussianRAGSystem()
    
    # Загрузка документов
    chunks, embeddings, summary = rag.load_documents(
        text_path="restored_text.txt",
        summary_path="summary.txt"
    )
    
    # Создание индекса
    normalized_embeddings = embeddings.astype("float32")
    faiss.normalize_L2(normalized_embeddings)
    index = rag.indexer.create_index(normalized_embeddings)
    
    # Пример вопроса
    question = "Когда планируется следующее повышение зарплат?"
    
    # Поиск и генерация ответа
    top_chunks = rag.retrieve(question, index, chunks, k=5)
    response = rag.generate_response(question, top_chunks, summary)
    
    print("Вопрос:", question)
    print("\nРелевантные отрывки:")
    for i, chunk in enumerate(top_chunks, 1):
        print(f"\nОтрывок {i}:\n{chunk[:200]}...")
    
    print("\nОтвет системы:")
    print(response)

if __name__ == "__main__":
    main()
