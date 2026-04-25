import asyncio
import os
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY", "")

def get_context():
    return "Paris is the capital and most populous city of France."

def generate_answer(query, context, llm):
    if context:
        prompt = f"Context: {context}\n\nQuestion: {query}\n\nAnswer based purely on the provided context:"
    else:
        prompt = f"Question: {query}\n\nAnswer:"
    
    response = llm.invoke(prompt)
    return response.content

def split_into_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]

def calculate_keyword_overlap(sentence, context):
    s_words = set(re.findall(r'\b\w+\b', sentence.lower()))
    c_words = set(re.findall(r'\b\w+\b', context.lower()))
    if not s_words: return 0.0
    return len(s_words & c_words) / len(s_words)

def detect_hallucination(answer, context, embedding_model):
    sentences = split_into_sentences(answer)
    if not sentences or not context: return None
    
    context_emb = np.array(embedding_model.embed_query(context)).reshape(1, -1)
    
    supported_count = 0
    sentence_results = []
    
    for sentence in sentences:
        sent_emb = np.array(embedding_model.embed_query(sentence)).reshape(1, -1)
        sim = cosine_similarity(sent_emb, context_emb)[0][0]
        sim = max(0.0, min(1.0, float(sim)))
        
        overlap = calculate_keyword_overlap(sentence, context)
        final_score = 0.7 * sim + 0.3 * overlap
        
        is_supported = final_score >= 0.5
        if is_supported: supported_count += 1
            
        sentence_results.append({
            "text": sentence,
            "supported": is_supported,
            "final_score": final_score
        })
        
    num_sentences = len(sentences)
    confidence = supported_count / num_sentences if num_sentences > 0 else 0
    
    return {
        "confidence": confidence,
        "sentences": sentence_results
    }

async def main():
    llm = ChatGoogleGenerativeAI(model='gemini-2.0-flash')
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    query = "What is the capital of France?"
    context = get_context()
    
    print("--- Running RAG Pipeline ---")
    print(f"Query: {query}")
    print(f"Context: {context}")
    
    answer = generate_answer(query, context, llm)
    print(f"\nAnswer: {answer}")
    
    detection = detect_hallucination(answer, context, embedding_model)
    if detection:
        print(f"\nConfidence: {detection['confidence'] * 100:.1f}%")
        for s in detection["sentences"]:
            mark = "✅" if s["supported"] else "❌"
            print(f"{mark} {s['text']} (Score: {s['final_score']:.2f})")

if __name__ == "__main__":
    asyncio.run(main())
