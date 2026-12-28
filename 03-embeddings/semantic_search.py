from sentence_transformers import SentenceTransformer, util


model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def find_closest(query_vector, embeddings, sentences):
    """Find the single sentence with the highest cosine similarity to the query."""
    closest_index = 0
    closest_score = -1

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_vector).item()

        if similarity > closest_score:
            closest_score = similarity
            closest_index = index

    return sentences[closest_index], closest_score


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    query = "I am feeling great today"

    # Convert the candidate sentences and the query into embeddings.
    # The query is passed as a one-item list so its shape is (1, 384).
    embeddings = model.encode(sentences, convert_to_tensor=True)
    query_embedding = model.encode([query], convert_to_tensor=True)

    # Approach 1: calculate similarities in a loop and keep the best match.
    closest_sentence, closest_score = find_closest(
        query_embedding[0],
        embeddings,
        sentences
    )

    print("Manual search:")
    print(f"Query: {query}")
    print(f"Closest sentence: {closest_sentence}")
    print(f"Cosine similarity: {closest_score:.4f}")

    # Approach 2: use Sentence Transformers' built-in semantic search.
    results = util.semantic_search(
        query_embedding,
        embeddings,
        top_k=2
    )

    print("\nTop 2 semantic search results:")

    # results[0] contains the ranked results for our single query.
    for result in results[0]:
        sentence = sentences[result["corpus_id"]]
        score = result["score"]

        print(f"- {sentence} (score: {score:.4f})")


if __name__ == "__main__":
    main()
