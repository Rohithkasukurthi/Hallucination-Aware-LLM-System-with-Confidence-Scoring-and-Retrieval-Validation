# Hallucination-Aware LLM System with Confidence Scoring and Retrieval Validation

**Owner:** Rohith Kumar Kasukurthi

This work investigates hallucination detection in retrieval-augmented LLM systems using confidence scoring and semantic validation.

## 1. Problem Statement
Large Language Models (LLMs) frequently generate plausible but factually incorrect statements, known as "hallucinations". When integrating LLMs into critical systems, we must have a reliable way to measure the trustworthiness of the generated content. Without explicit mechanisms to ground the generation and validate the outputs, LLM applications remain vulnerable to spreading misinformation.

## 2. Approach
This project implements a robust Retrieval-Augmented Generation (RAG) evaluation pipeline that makes the flow explicit:
`Query → Context → LLM → Answer → Detection`

Instead of relying solely on black-box heuristics, this application directly compares the generated answer against a known ground-truth context. It scores the response sentence-by-sentence, providing granular insights into exactly which parts of the answer are supported by the provided facts.

## 3. Architecture Diagram

```mermaid
flowchart TD
    Q[User Query] --> C[Get Context]
    Q --> LLM[LLM Generation]
    C --> LLM
    LLM --> A[Answer Sentences]
    C --> EM[Embedding Model]
    A --> EM
    EM --> SIM[Sentence-level Similarity]
    C --> KW[Keyword Overlap]
    A --> KW
    SIM --> FS[Final Sentence Score]
    KW --> FS
    FS --> DET[Hallucination Detection]
    DET --> UI[Accept / Reject & Confidence Score]
```

## 4. Multi-Signal Detection System
To provide a comprehensive confidence score, this system employs a multi-signal detection approach that combines two distinct methods:

- **Semantic Similarity (70%)**: Uses `GoogleGenerativeAIEmbeddings` and Cosine Similarity to measure the semantic closeness between each generated sentence and the source context.
- **Keyword Overlap (30%)**: A deterministic approach that calculates the exact set intersection of words between the generated sentence and the context. 

These are combined to form the final evaluation score:
`final_score = 0.7 * similarity + 0.3 * overlap`

The final sentence score dictates whether a sentence is marked as **Supported** (`[✓]`) or **Unsupported** (`[✗]`). The overall confidence score is the ratio of supported sentences to the total number of sentences.

## 5. Why RAG Helps
A core objective of this work is to empirically demonstrate how providing retrieval context reduces model hallucination.

- **Without Context → Hallucination ↑**: The model is forced to rely on parametric memory, often guessing or inventing facts, leading to low confidence scores.
- **With Context → Hallucination ↓**: The model grounds its generation in the provided text, drastically increasing factual alignment and confidence scores.

### Simple Experiment Table
Here is an example baseline comparison recorded by the system:

| Case | Confidence | Correct? |
| :--- | :--- | :--- |
| With context | 0.82 | Yes |
| Without context | 0.31 | No |

## 6. Failure Analysis
While the RAG validation pipeline is robust, systematic testing reveals critical edge cases where the detection logic struggles. This analysis is crucial for understanding the limitations of automated hallucination detection:

- **Long Answers → Lower Accuracy**: The model sometimes includes transition sentences or polite conversational filler ("Here is the information you requested."). Because these sentences have no semantic similarity to the factual context, they are incorrectly flagged as unsupported, artificially lowering the confidence score of an otherwise factual response.
- **Vague Queries → More Hallucination**: When asked an ambiguous question, the model might output factual information about the wrong subject (e.g., Apple the fruit vs Apple the company). The system correctly, but rigidly, flags the entire response as a hallucination relative to the context.

## 7. Future Work
- **Dynamic Thresholding**: Instead of a hard `0.5` cutoff for accept/reject, implement a dynamic threshold based on the complexity of the query.
- **Filler Sentence Filtering**: Implement a pre-processing step to remove or ignore conversational filler sentences from the LLM before scoring.
- **Advanced LLM-as-a-Judge**: Integrate additional LLM-as-a-Judge qualitative reasoning layers on top of the quantitative embedding scores.

---

### Installation & Usage

1. Clone the repository and navigate to the directory.
2. Create and activate a virtual environment.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the Streamlit app:
   ```bash
   python -m streamlit run streamlit_app.py
   ```
5. Enter your Gemini API Key in the sidebar and explore the 5 Demo Queries!

---
*Created and maintained by **Rohith Kumar Kasukurthi**.*
