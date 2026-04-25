import streamlit as st
import os
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

st.set_page_config(
    page_title="Hallucination-Aware LLM System",
    page_icon="🔍",
    layout="wide"
)

load_dotenv()
default_api_key = os.getenv("GEMINI_API_KEY", "")

def get_context(query_type):
    contexts = {
        "Factual: Paris": "Paris is the capital and most populous city of France. It is located on the Seine River in the north of the country.",
        "Tricky: Quantum Physics": "Quantum mechanics is a fundamental theory in physics that provides a description of the physical properties of nature at the scale of atoms and subatomic particles.",
        "Ambiguous: Apple": "Apple Inc. is an American multinational technology company headquartered in Cupertino, California. The apple is a deciduous tree, generally grown for its sweet, pomaceous fruit.",
        "Fictional: Atlantis": "Atlantis is a fictional island mentioned in an allegory on the hubris of nations in Plato's works Timaeus and Critias.",
        "Medical: Aspirin": "Aspirin, also known as acetylsalicylic acid, is a nonsteroidal anti-inflammatory drug used to reduce pain, fever, and/or inflammation."
    }
    return contexts.get(query_type, "")

def generate_answer(query, context, llm):
    if context:
        prompt = f"Context: {context}\n\nQuestion: {query}\n\nAnswer based purely on the provided context:"
    else:
        prompt = f"Question: {query}\n\nAnswer:"
    
    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        return f"Error generating answer: {str(e)}"

def split_into_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]

def calculate_keyword_overlap(sentence, context):
    s_words = set(re.findall(r'\b\w+\b', sentence.lower()))
    c_words = set(re.findall(r'\b\w+\b', context.lower()))
    if not s_words:
        return 0.0
    return len(s_words & c_words) / len(s_words)

def detect_hallucination(answer, context, embedding_model):
    sentences = split_into_sentences(answer)
    if not sentences or not context:
        return {"confidence": 0.0, "similarity_score": 0.0, "overlap_score": 0.0, "sentences": [], "final_score": 0.0}
    
    try:
        context_emb = np.array(embedding_model.embed_query(context)).reshape(1, -1)
    except Exception as e:
        st.error(f"Error getting context embeddings: {str(e)}")
        return None

    sentence_results = []
    total_similarity = 0
    total_overlap = 0
    supported_count = 0
    
    for sentence in sentences:
        try:
            sent_emb = np.array(embedding_model.embed_query(sentence)).reshape(1, -1)
            sim = cosine_similarity(sent_emb, context_emb)[0][0]
        except:
            sim = 0.0
            
        overlap = calculate_keyword_overlap(sentence, context)
        
        sim = max(0.0, min(1.0, float(sim)))
        final_score = 0.7 * sim + 0.3 * overlap
        
        is_supported = final_score >= 0.5
        if is_supported:
            supported_count += 1
            
        sentence_results.append({
            "text": sentence,
            "similarity": sim,
            "overlap": overlap,
            "final_score": final_score,
            "supported": is_supported
        })
        
        total_similarity += sim
        total_overlap += overlap
        
    num_sentences = len(sentences)
    confidence = supported_count / num_sentences if num_sentences > 0 else 0
    avg_similarity = total_similarity / num_sentences if num_sentences > 0 else 0
    avg_overlap = total_overlap / num_sentences if num_sentences > 0 else 0
    final_avg_score = 0.7 * avg_similarity + 0.3 * avg_overlap
    
    return {
        "confidence": confidence,
        "similarity_score": avg_similarity,
        "overlap_score": avg_overlap,
        "final_score": final_avg_score,
        "sentences": sentence_results
    }

st.title("🔍 Hallucination-Aware LLM System with Confidence Scoring and Retrieval Validation")
st.write("This application demonstrates a clear pipeline: **Query → Context → LLM → Answer → Detection**")

st.sidebar.title("⚙️ Configuration")
api_key = st.sidebar.text_input("Enter your Gemini API Key:", value=default_api_key, type="password")

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key
else:
    st.sidebar.warning("⚠️ Please enter a Gemini API key.")

model_option = st.sidebar.selectbox("Select LLM Model", ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"])
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.0, 0.1)

st.markdown("### 📝 Input Settings")
demo_queries = {
    "Factual: Paris": "What is the capital of France and where is it located?",
    "Tricky: Quantum Physics": "Explain quantum mechanics in simple terms.",
    "Ambiguous: Apple": "Is Apple a company or a fruit?",
    "Fictional: Atlantis": "Where is the island of Atlantis located?",
    "Medical: Aspirin": "What is aspirin used for?",
    "Custom query": ""
}

query_type = st.selectbox("Select 5 Demo Queries or Custom:", list(demo_queries.keys()))

if query_type == "Custom query":
    query = st.text_input("Enter your custom query:")
    context_input = st.text_area("Enter context (for RAG baseline comparison):")
else:
    query = st.text_input("Query:", value=demo_queries[query_type])
    context_input = st.text_area("Context:", value=get_context(query_type))


if st.button("Generate and Detect Hallucination", type="primary"):
    if not api_key:
        st.error("Missing API Key.")
    elif not query:
        st.warning("Please enter a query.")
    else:
        with st.spinner("Processing RAG pipeline..."):
            llm = ChatGoogleGenerativeAI(model=model_option, temperature=temperature)
            embedding_model = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
            
            st.markdown("---")
            st.markdown("## 📊 Baseline Comparison")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Case 1: With Context (RAG)")
                if context_input:
                    ans_with = generate_answer(query, context_input, llm)
                    st.write("**Answer:**")
                    st.info(ans_with)
                    
                    det_with = detect_hallucination(ans_with, context_input, embedding_model)
                    
                    if det_with:
                        confidence_with = det_with["confidence"]
                        st.metric("Confidence Score", f"{confidence_with * 100:.1f}%")
                        
                        if confidence_with < 0.5:
                            st.error("Status: ⚠️ Possibly Hallucinated")
                        else:
                            st.success("Status: ✅ Reliable")
                            
                        with st.expander("Show detailed scoring"):
                            st.json({
                                "similarity_score": round(det_with["similarity_score"], 3),
                                "overlap_score": round(det_with["overlap_score"], 3),
                                "final_score": round(det_with["final_score"], 3)
                            })
                            
                        st.markdown("**Sentence Breakdown:**")
                        for s in det_with["sentences"]:
                            if s["supported"]:
                                st.markdown(f"✅ *{s['text']}*")
                            else:
                                st.markdown(f"❌ <span style='color:red'>*{s['text']}*</span>", unsafe_allow_html=True)
                else:
                    st.warning("No context provided for Case 1.")

            with col2:
                st.subheader("Case 2: Without Context")
                ans_without = generate_answer(query, None, llm)
                st.write("**Answer:**")
                st.info(ans_without)
                
                if context_input:
                    det_without = detect_hallucination(ans_without, context_input, embedding_model)
                    
                    if det_without:
                        confidence_without = det_without["confidence"]
                        st.metric("Confidence Score", f"{confidence_without * 100:.1f}%")
                        
                        if confidence_without < 0.5:
                            st.error("Status: ⚠️ Possibly Hallucinated")
                        else:
                            st.success("Status: ✅ Reliable")
                        
                        with st.expander("Show detailed scoring"):
                            st.json({
                                "similarity_score": round(det_without["similarity_score"], 3),
                                "overlap_score": round(det_without["overlap_score"], 3),
                                "final_score": round(det_without["final_score"], 3)
                            })
                            
                        st.markdown("**Sentence Breakdown:**")
                        for s in det_without["sentences"]:
                            if s["supported"]:
                                st.markdown(f"✅ *{s['text']}*")
                            else:
                                st.markdown(f"❌ <span style='color:red'>*{s['text']}*</span>", unsafe_allow_html=True)
                else:
                    st.warning("No context provided to evaluate hallucination.")

            if context_input and det_with and det_without:
                st.markdown("---")
                st.markdown("### 📈 RAG Evaluation Summary")
                st.markdown(f"This comparison proves that providing retrieval context (RAG) impacted the confidence score from **{confidence_without * 100:.1f}%** to **{confidence_with * 100:.1f}%**.")
