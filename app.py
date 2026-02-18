from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import openai
import os
import time
from functools import lru_cache

app = Flask(__name__)
CORS(app)

# ============================================
# STEP 1: YOUR 72 CONTRACTS AND TERMS DOCUMENTS
# ============================================
# These are the 72 legal documents you need to search
DOCUMENTS = [
    {"id": i, "content": f"Contract document {i} - This is a sample legal contract with various terms and conditions."} 
    for i in range(72)
]

# Add some realistic legal documents for better search results
DOCUMENTS[0]["content"] = "Master Service Agreement: Liability clause states that neither party shall be liable for indirect damages. Indemnification obligations survive termination."
DOCUMENTS[1]["content"] = "Non-Disclosure Agreement: Confidential information includes trade secrets and business strategies. Term is 2 years."
DOCUMENTS[2]["content"] = "Software License Terms: License grants non-exclusive, non-transferable rights. No warranty for merchantability."
DOCUMENTS[3]["content"] = "Employment Contract: Termination requires 30 days notice. Severance equals 2 weeks per year of service."
DOCUMENTS[4]["content"] = "Partnership Agreement: Profit sharing ratio is 60-40. Dispute resolution through arbitration in Delaware."
# For the rest, keep the generic text

# ============================================
# STEP 2: SET UP EMBEDDINGS (VECTOR STORAGE)
# ============================================
# Set your OpenAI API key (get one from platform.openai.com)
openai.api_key = os.environ.get("OPENAI_API_KEY", "your-api-key-here")

@lru_cache(maxsize=1)
def get_document_embeddings():
    """Pre-compute embeddings for all 72 documents (cached)"""
    print("Computing document embeddings...")
    embeddings = []
    for doc in DOCUMENTS:
        # Get embedding from OpenAI
        response = openai.Embedding.create(
            model="text-embedding-3-small",
            input=doc["content"]
        )
        embedding = response['data'][0]['embedding']
        embeddings.append({
            "id": doc["id"],
            "content": doc["content"],
            "embedding": embedding
        })
    print(f"Computed {len(embeddings)} embeddings")
    return embeddings

def cosine_similarity(a, b):
    """Calculate cosine similarity between two vectors"""
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ============================================
# STEP 3: RE-RANKING USING LLM
# ============================================
def rerank_with_llm(query, candidates, top_n=4):
    """
    Re-rank the top candidates using an LLM for more accurate relevance scoring
    """
    reranked_results = []
    
    for candidate in candidates[:6]:  # Re-rank top 6 candidates
        # Create prompt for relevance scoring
        prompt = f"""Query: "{query}"
Document: "{candidate['content']}"

Rate the relevance of this document to the query on a scale of 0-10.
Respond with only the number (0-10)."""

        try:
            # Call OpenAI to get relevance score
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a relevance scorer. Output only a number 0-10."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=5
            )
            
            # Parse the score (convert to float 0-1)
            score_text = response.choices[0].message.content.strip()
            try:
                score = float(score_text) / 10.0  # Normalize to 0-1
            except:
                score = 0.5  # Default if parsing fails
                
        except Exception as e:
            print(f"LLM scoring error: {e}")
            score = candidate["initial_score"]  # Fall back to initial score
        
        reranked_results.append({
            "id": candidate["id"],
            "score": min(1.0, max(0.0, score)),  # Ensure between 0-1
            "content": candidate["content"],
            "metadata": {"source": "contracts_db"}
        })
    
    # Sort by new score and return top_n
    reranked_results.sort(key=lambda x: x["score"], reverse=True)
    return reranked_results[:top_n]

# ============================================
# STEP 4: THE SEARCH ENDPOINT
# ============================================
@app.route('/search', methods=['POST'])
def search():
    start_time = time.time() * 1000  # milliseconds
    
    try:
        # Get request data
        data = request.json
        query = data.get('query', '')
        k = data.get('k', 6)  # Number to retrieve initially
        rerank = data.get('rerank', True)
        rerankK = data.get('rerankK', 4)
        
        # Validate input
        if not query:
            return jsonify({"error": "Query is required"}), 400
        
        # Get embeddings (cached)
        doc_embeddings = get_document_embeddings()
        
        # Get query embedding
        query_response = openai.Embedding.create(
            model="text-embedding-3-small",
            input=query
        )
        query_embedding = query_response['data'][0]['embedding']
        
        # Calculate similarities with all docs
        results_with_scores = []
        for doc in doc_embeddings:
            similarity = cosine_similarity(query_embedding, doc["embedding"])
            results_with_scores.append({
                "id": doc["id"],
                "content": doc["content"],
                "initial_score": similarity
            })
        
        # Sort by similarity and get top k
        results_with_scores.sort(key=lambda x: x["initial_score"], reverse=True)
        top_k = results_with_scores[:k]
        
        # Re-rank if requested
        if rerank:
            final_results = rerank_with_llm(query, top_k, rerankK)
        else:
            final_results = [
                {
                    "id": r["id"],
                    "score": r["initial_score"],
                    "content": r["content"],
                    "metadata": {"source": "contracts_db"}
                }
                for r in top_k[:rerankK]
            ]
        
        # Calculate latency
        latency = (time.time() * 1000) - start_time
        
        # Return response in required format
        return jsonify({
            "results": final_results,
            "reranked": rerank,
            "metrics": {
                "latency": int(latency),
                "totalDocs": len(DOCUMENTS)
            }
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy", "docs": len(DOCUMENTS)})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)