# 03 — Text Embeddings and Semantic Search

I built this project to understand how text can be converted into numerical vectors and how those vectors can help us search by meaning instead of relying only on exact keyword matches.

The idea is simple: I give the model a query and a collection of sentences. The model converts them into embeddings, compares their meaning through cosine similarity, and retrieves the closest matches.

I am sharing the implementation and explanations so that anyone learning AI Engineering can follow the process, run the code, and experiment with it.

## What is in this folder?

| File | Purpose |
|---|---|
| [`semantic_search.py`](./semantic_search.py) | Generates embeddings, finds the closest sentence manually, and retrieves the top results with `util.semantic_search()`. |
| [`requirements.txt`](./requirements.txt) | Lists the Python dependency required by this project. |
| [`.gitignore`](./.gitignore) | Keeps virtual environments, Python cache files, and local IDE settings out of Git. |

## 1. What are text embeddings?

An embedding is a numerical representation of data. In this project, I use a sentence-transformer model to convert each sentence into a vector of numbers.

For example, these two sentences use different words but express a similar idea:

- `I am happy today.`
- `I feel very good today.`

An embedding model maps each sentence to a position in a numerical vector space. Sentences with related meanings often have vectors pointing in similar directions.

The model used here is:

```text
sentence-transformers/all-MiniLM-L6-v2
```

It produces a 384-dimensional embedding for each input sentence. That means one sentence is represented by 384 numerical values.

When I encode four sentences, the resulting embedding matrix has this shape:

```text
(4, 384)
```

- `4` is the number of sentences.
- `384` is the number of values in each sentence embedding.

The values are not human-readable definitions of words. Together, they form a representation that can be compared mathematically.

## 2. What is cosine similarity?

Cosine similarity measures how similar two vectors are by comparing the angle between them.

A simple way to think about it is to imagine each embedding as an arrow:

- If two arrows point in a similar direction, their cosine similarity is high.
- If they are perpendicular, the cosine similarity is around zero.
- If they point in opposite directions, the score is negative.

The mathematical formula is:

```text
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

For normalized sentence embeddings, cosine similarity is commonly used to compare semantic representations.

A useful interpretation of the score is:

| Score | General interpretation |
|---:|---|
| Close to `1` | Vectors point in a similar direction. |
| Around `0` | Vectors are perpendicular. |
| Close to `-1` | Vectors point in opposite directions. |

These values are similarity scores, not guaranteed probabilities. A score of `0.80`, for example, does not mean there is an 80% probability that two sentences have the same meaning.

## 3. What is semantic search?

Traditional keyword search looks for matching words. Semantic search tries to retrieve content based on meaning.

For example, a user might search for:

```text
I am feeling great today
```

The candidate collection contains:

1. `That is a happy person`
2. `That is a happy dog`
3. `That is a very happy person`
4. `Today is a sunny day`

The query does not use exactly the same words as the candidates. However, an embedding model can represent the meaning of the query and the sentences as vectors. Cosine similarity can then help rank the candidates by how close their vector directions are.

This is the basic idea behind semantic search.

## 4. Step-by-step code walkthrough

### Step 1 — Import the library and load the model

```python
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
```

- `SentenceTransformer` loads the embedding model.
- `util` provides utility functions, including cosine similarity and semantic search.
- The model files are downloaded and cached locally the first time the model is used.

### Step 2 — Define the candidate sentences and the query

```python
sentences = [
    "That is a happy person",
    "That is a happy dog",
    "That is a very happy person",
    "Today is a sunny day"
]

query = "I am feeling great today"
```

- `sentences` is the collection that I want to search.
- `query` is the text that I want to find a semantic match for.

In information retrieval, the collection being searched is often called the **corpus**.

### Step 3 — Convert the sentences into embeddings

```python
embeddings = model.encode(sentences, convert_to_tensor=True)
query_embedding = model.encode([query], convert_to_tensor=True)
```

I encode the candidate sentences and the query separately.

The `convert_to_tensor=True` argument returns PyTorch tensors. I pass the query inside a one-item list so its shape is two-dimensional: one query with 384 values. This is the shape expected by `util.semantic_search()`.

The candidate embeddings have one row per sentence. The query embedding has one row because there is one query.

### Step 4 — Find the closest sentence manually

```python
def find_closest(query_vector, embeddings, sentences):
    closest_index = 0
    closest_score = -1

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_vector).item()

        if similarity > closest_score:
            closest_score = similarity
            closest_index = index

    return sentences[closest_index], closest_score
```

This function shows the logic behind a basic semantic search:

1. I start with an initial best score of `-1`.
2. `enumerate(embeddings)` lets me access each vector and its index.
3. `util.cos_sim()` calculates the cosine similarity between the current sentence vector and the query vector.
4. `.item()` extracts the single numerical value from the returned tensor.
5. If the current score is higher than the best score so far, I save that score and its sentence index.
6. After checking every sentence, I return the sentence with the highest score and the score itself.

This is useful for understanding the algorithm because I can see how each candidate is compared and how the best match is selected.

### Step 5 — Use the built-in semantic search function

```python
results = util.semantic_search(
    query_embedding,
    embeddings,
    top_k=2
)
```

Sentence Transformers provides `util.semantic_search()` to perform this retrieval step without writing the comparison loop myself.

The arguments are:

- `query_embedding`: the embedding of the text I am searching for.
- `embeddings`: the embeddings of the candidate sentences (the corpus).
- `top_k=2`: return the two highest-ranked matches.

The function calculates similarity scores and sorts the results from the highest score to the lowest score.

### Step 6 — Read and display the results

```python
for result in results[0]:
    sentence = sentences[result["corpus_id"]]
    score = result["score"]

    print(f"- {sentence} (score: {score:.4f})")
```

The result is a list containing a result list for each query. Because this example has only one query, I use `results[0]`.

Each result contains two important fields:

- `corpus_id`: the index of the matching sentence in the original `sentences` list.
- `score`: the cosine similarity score for that match.

I use `corpus_id` to retrieve the original sentence from the list. The results are already ranked, so the first item is the closest match.

## 5. Manual search vs. `util.semantic_search()`

Both approaches use the same underlying idea: compare a query embedding with the embeddings in a collection and rank the results.

| Manual approach | Built-in semantic search |
|---|---|
| I write the loop myself. | The library handles the search loop. |
| I keep track of the best score and index. | The function ranks the results automatically. |
| Useful for understanding the logic. | Useful for retrieving the top-`k` results with less code. |
| This example returns one best match. | This example returns the top two matches. |

I kept both approaches in the script to show how the basic algorithm works before using the higher-level helper function.

## 6. Where can semantic search be used?

- **Semantic search:** Find relevant information even when the query and stored text use different words.
- **RAG:** Retrieve relevant document chunks before passing them to an LLM as context.
- **Question answering:** Find passages that may contain the answer to a user's question.
- **Recommendation systems:** Retrieve items with similar textual descriptions.
- **Knowledge bases:** Search notes, support articles, policies, and internal documentation by meaning.

This example searches a small list of sentences in memory. It is a learning example, not a production vector database. Larger applications usually need persistent storage, metadata, indexing, filtering, and an evaluation process.

## 7. What I am learning from this project

By building and modifying this example, I can practise:

- What embeddings represent and why they are useful;
- loading a pretrained Sentence Transformers model;
- converting a sentence and a collection of sentences into vectors;
- understanding embedding dimensions and tensor shapes;
- measuring vector similarity with cosine similarity;
- using Python loops and `enumerate()` to find the best match;
- using `util.semantic_search()` to retrieve the top-`k` results;
- understanding `corpus_id` and similarity scores;
- seeing how semantic retrieval becomes one of the building blocks of RAG.

## 8. Run it locally

Clone the repository and move into this project folder:

```bash
git clone https://github.com/baturalppekes/ai-engineering-projects.git
cd ai-engineering-projects/03-embeddings
```

### Option A — Python virtual environment

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python semantic_search.py
```

### Option B — Pipenv

If Pipenv is installed for Python 3.12 but the `pipenv` command is not on PATH, invoke it through the Python launcher:

```powershell
py -3.12 -m pipenv install -r requirements.txt
py -3.12 -m pipenv run python semantic_search.py
```

The first run needs an internet connection to download the model files from Hugging Face. They are cached locally and reused on later runs.

The project does not need a Groq or OpenAI API key. The embedding model runs locally through Sentence Transformers.

## Project structure

```text
03-embeddings/
├── README.md
├── semantic_search.py
├── requirements.txt
└── .gitignore
```

## What I plan to try next

- Compare more sentences and queries to see how the ranking changes.
- Experiment with different embedding models.
- Search a larger text collection instead of a small hard-coded list.
- Split longer documents into chunks and retrieve the most relevant chunks.
- Store embeddings in a vector database and use them in a simple RAG application.

The next step is to connect this retrieval logic to a larger collection of documents, which will lead into the RAG project.
