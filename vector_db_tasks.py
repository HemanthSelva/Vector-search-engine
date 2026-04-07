import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def task1_basic_vector_search():
    print("\n" + "="*50)
    print("Task 1 - Basic Vector Search")
    print("="*50)
    
    # Generate 100 random float32 vectors of dimension 4
    d = 4
    nb = 100
    np.random.seed(42)  # For reproducibility
    xb = np.random.random((nb, d)).astype('float32')
    
    # Build a FAISS FlatL2 index
    index = faiss.IndexFlatL2(d)
    index.add(xb)
    
    # Query with a random vector
    xq = np.random.random((1, d)).astype('float32')
    
    # Find top 5 nearest neighbors
    k = 5
    distances, indices = index.search(xq, k)
    
    print("Query Vector:", xq)
    print(f"Top {k} Distances:", distances)
    print(f"Top {k} Indices:", indices)

def task2_semantic_similarity_search():
    print("\n" + "="*50)
    print("Task 2 - Semantic Similarity Search using Sentence Transformers")
    print("="*50)
    
    # Use the sentence-transformers library with model 'all-MiniLM-L6-v2'
    print("Loading model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Create a list of 6-8 meaningful text sentences about ML/AI topics
    sentences = [
        "Machine learning focuses on the development of computer programs that can access data and use it to learn for themselves.",
        "Artificial intelligence is the simulation of human intelligence processes by machines, especially computer systems.",
        "Deep learning is part of a broader family of machine learning methods based on artificial neural networks.",
        "Natural language processing is a subfield of linguistics, computer science, and AI concerned with the interactions between computers and human language.",
        "Reinforcement learning is an area of machine learning concerned with how software agents ought to take actions in an environment to maximize some notion of cumulative reward.",
        "Computer vision is an interdisciplinary scientific field that deals with how computers can gain high-level understanding from digital images or videos.",
        "A neural network is a network or circuit of biological neurons, or, in a modern sense, an artificial neural network, composed of artificial neurons."
    ]
    
    # Encode them into embeddings and store in FAISS index
    embeddings = model.encode(sentences).astype('float32')
    d = embeddings.shape[1]
    
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)
    
    # Query with a natural language question
    query = "what is deep learning"
    query_embedding = model.encode([query]).astype('float32')
    
    # Find top 3 most similar sentences
    k = 3
    distances, indices = index.search(query_embedding, k)
    
    print(f"\nQuery: '{query}'\n")
    print(f"Top {k} Most Similar Sentences:")
    for i in range(k):
        idx = indices[0][i]
        print(f"[{i+1}] Distance: {distances[0][i]:.4f} | Sentence: {sentences[idx]}")

def task3_document_retrieval_system():
    print("\n" + "="*50)
    print("Task 3 - Document Retrieval System")
    print("="*50)
    
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Simulate a small document store (10 short paragraphs)
    documents = [
        "Python is a high-level, interpreted, general-purpose programming language. Its design philosophy emphasizes code readability.",
        "Java is a class-based, object-oriented programming language that is designed to have as few implementation dependencies as possible.",
        "JavaScript is a high-level, often just-in-time compiled language that conforms to the ECMAScript standard.",
        "C++ is a general-purpose programming language created by Bjarne Stroustrup as an extension of the C programming language.",
        "Git is a free and open source distributed version control system designed to handle everything from small to very large projects with speed and efficiency.",
        "Docker is a set of platform as a service products that use OS-level virtualization to deliver software in packages called containers.",
        "Kubernetes is an open-source container-orchestration system for automating computer application deployment, scaling, and management.",
        "SQL is a domain-specific language used in programming and designed for managing data held in a relational database management system.",
        "NoSQL databases provide a mechanism for storage and retrieval of data that is modeled in means other than the tabular relations used in relational databases.",
        "Linux is a family of open-source Unix-like operating systems based on the Linux kernel, an operating system kernel first released on September 17, 1991, by Linus Torvalds."
    ]
    
    # Encode and index all documents
    embeddings = model.encode(documents).astype('float32')
    d = embeddings.shape[1]
    
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)
    
    # Accept a query and retrieve the top 2 most relevant documents
    query = "How to manage containers?"
    query_embedding = model.encode([query]).astype('float32')
    
    k = 2
    distances, indices = index.search(query_embedding, k)
    
    # Print the retrieved documents with similarity scores
    print(f"Query: '{query}'\n")
    print(f"Top {k} Retrieved Documents:")
    for i in range(k):
        idx = indices[0][i]
        print(f"[{i+1}] Distance Score: {distances[0][i]:.4f}")
        print(f"    Document: {documents[idx]}\n")

def task4_duplicate_detection():
    print("\n" + "="*50)
    print("Task 4 - Duplicate Detection")
    print("="*50)
    
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Create a list of sentences where some are paraphrases of each other
    sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "A fast, dark-colored fox leaps over a sleeping dog.", # Paraphrase of 0
        "Today is a sunny day and the weather is beautiful.",
        "It's very bright and sunny outside today.",          # Paraphrase of 2
        "I love eating pizza with extra cheese.",
        "I really enjoy consuming cheesy pizza.",             # Paraphrase of 4
        "Machine learning models require a lot of data.",
        "The cat is sleeping on the couch."
    ]
    
    # Use FAISS to find near-duplicate sentences
    embeddings = model.encode(sentences).astype('float32')
    d = embeddings.shape[1]
    
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)
    
    # We want to find pairs that are close to each other.
    # For each sentence, we search for top 2 (itself + nearest neighbor)
    k = 2
    distances, indices = index.search(embeddings, k)
    
    # Define a threshold for L2 distance (Distance below threshold = duplicate)
    # The L2 distance squared for similar sentence embeddings from this model is around 0.5-0.7.
    # We use 0.6 as a threshold.
    threshold = 0.6
    
    print(f"Finding duplicate pairs with L2 distance < {threshold}...\n")
    
    seen_pairs = set()
    found_duplicates = False
    
    for i in range(len(sentences)):
        # indices[i][0] is usually the sentence itself (distance ~ 0)
        # indices[i][1] is the closest other sentence
        dist = distances[i][1]
        neighbor_idx = indices[i][1]
        
        if dist < threshold:
            pair = tuple(sorted((i, int(neighbor_idx))))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                found_duplicates = True
                print(f"Duplicate Pair detected (Distance: {dist:.4f}):")
                print(f" - Sentence A: {sentences[pair[0]]}")
                print(f" - Sentence B: {sentences[pair[1]]}\n")
                
    if not found_duplicates:
        print("No duplicates found below the threshold.")

if __name__ == "__main__":
    task1_basic_vector_search()
    task2_semantic_similarity_search()
    task3_document_retrieval_system()
    task4_duplicate_detection()
