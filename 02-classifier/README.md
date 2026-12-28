# 02 — Text Classification

I built these small experiments to understand how text classification works with language models. The folder currently contains two approaches: few-shot sentiment analysis with an LLM API, and zero-shot topic classification with a model from Hugging Face.

I am sharing them for people who are learning AI Engineering and want to see how the same broad task—assigning labels to text—can be approached in different ways.

## What is included?

| File | Task | Approach |
|---|---|---|
| [`sentiment_analysis.py`](./sentiment_analysis.py) | Classify a review as positive, negative, or neutral | Few-shot prompting with GPT-OSS 20B through Groq |
| [`zero_shot_topic_classification.py`](./zero_shot_topic_classification.py) | Classify text into finance, health, or sport | Zero-shot classification with DistilBERT MNLI |

The two scripts use different models and run in different ways. The first sends a request to Groq's hosted model. The second downloads and runs a Hugging Face model locally (by default, on CPU unless a device is configured).

## 1. Few-shot sentiment analysis

In `sentiment_analysis.py`, I use the Groq API with the OpenAI Python SDK. The prompt includes an instruction and three labelled examples:

| Example text | Expected label |
|---|---|
| I absolutely loved this restaurant! | positive |
| the wait time was way too long | negative |
| it was an average experience, nothing special | neutral |

When a new review is passed to `sentiment_analysis()`, these examples are sent along with it. The model uses them as in-context guidance to produce a sentiment label.

This is called **few-shot prompting**. The model is not being retrained; the examples are part of the prompt for that request.

The API client uses the `GROQ_API_KEY` environment variable and Groq's OpenAI-compatible endpoint. The model selected in the script is `openai/gpt-oss-20b`.

## 2. Zero-shot topic classification

The second experiment is in `zero_shot_topic_classification.py`.

It takes a text and assigns it to one of the candidate topics:

- `finance`
- `health`
- `sport`

For example:

```text
Input: fitness activity is good for our body
```

The classifier should rank `health` above the other candidate labels for this example. The actual scores are produced by the model when you run the script.

### Why is this zero-shot?

I provide the model with the text and the candidate labels, but I do not include labelled training examples in the prompt. I also do not fine-tune the model for these three topics.

Zero-shot does not mean that the model has never been trained. The model has already learned language patterns during its original training and NLI fine-tuning. The point is that I can ask it to classify a new text into labels supplied at inference time, without training a new classifier for this task.

### The model: DistilBERT MNLI

The script loads:

```python
pipeline(
    "zero-shot-classification",
    model="typeform/distilbert-base-uncased-mnli"
)
```

This is a DistilBERT model fine-tuned on the Multi-Genre Natural Language Inference (MNLI) task. The Transformers zero-shot classification pipeline uses the model's NLI capability to compare the input text with each candidate label.

At a high level, the pipeline forms a hypothesis for each label and checks how well the text supports it. It then ranks the candidate labels by their scores.

The model is not generating a paragraph or a new label. It is scoring the candidate labels that I provide.

### Step-by-step code walkthrough

**1. Load the pipeline**

```python
from transformers import pipeline

self.classifier = pipeline(
    "zero-shot-classification",
    model="typeform/distilbert-base-uncased-mnli"
)
```

- `pipeline` is a high-level Transformers interface for common machine learning tasks.
- `zero-shot-classification` selects the zero-shot classification task.
- `model` identifies the pretrained model that performs the classification.

The model weights are downloaded from Hugging Face the first time the script runs and cached locally for later runs.

**2. Define candidate labels**

```python
labels = ["finance", "health", "sport"]
```

These are the categories I want to compare. You can change them or add more, depending on the classification task.

**3. Classify the text**

```python
result = self.classifier(
    text,
    candidate_labels=labels
)
```

The pipeline receives the input text and candidate labels. It returns a dictionary containing:

- `sequence`: the original input text;
- `labels`: candidate labels sorted by score, from highest to lowest;
- `scores`: the corresponding scores.

The scores are relative model scores for the supplied candidates. They should not be treated as calibrated probabilities or a guarantee that the top label is correct.

**4. Display the result**

```python
for label, score in zip(result["labels"], result["scores"]):
    print(f"{label}: {score:.4f}")
```

`zip()` pairs each label with its score. The formatting `:.4f` prints the score with four digits after the decimal point.

## Few-shot and zero-shot: what is the difference?

| | Few-shot | Zero-shot |
|---|---|---|
| Examples in the prompt | Yes | No |
| Task-specific fine-tuning required | No | No |
| How the task is described | Instructions plus examples | Instructions or candidate labels |
| This repository's example | Groq + GPT-OSS sentiment analysis | DistilBERT MNLI topic classification |

These are prompting / inference approaches, not two model architectures. The examples here also use different models, so their scores should not be compared as if they were a controlled benchmark.

## Where could these approaches be used?

Sentiment analysis can help group customer reviews, survey responses, and product feedback by tone.

Topic classification can help route incoming messages to the right team. For example, a message about an invoice could be labelled finance, a question about exercise could be labelled health, and a message about a match could be labelled sport.

These scripts are learning examples. They do not currently include batch processing, a labelled evaluation dataset, confidence thresholds, or production monitoring.

## What I am learning from these examples

Working through both scripts gives me a chance to practise:

- Python classes, methods, lists, dictionaries, and function arguments;
- calling a hosted LLM through an OpenAI-compatible API;
- using environment variables to keep API credentials out of source code;
- system, user, and assistant message roles;
- few-shot prompting and in-context examples;
- Hugging Face Transformers pipelines;
- encoder-based models and Natural Language Inference (NLI);
- zero-shot classification with candidate labels;
- reading and interpreting model scores.

## Run it locally

You need Python and the packages listed in `requirements.txt`.

Clone the repository and move into this folder:

```bash
git clone https://github.com/baturalppekes/ai-engineering-projects.git
cd ai-engineering-projects/02-classifier
```

Create and activate a virtual environment on Windows PowerShell:

```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Run few-shot sentiment analysis

This script calls Groq, so create a local `.env` file using `.env.example` and add your own API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Then run:

```bash
python sentiment_analysis.py
```

### Run zero-shot topic classification

This script uses the Hugging Face model directly and does not need a Groq API key:

```bash
python zero_shot_topic_classification.py
```

The first run downloads the model files. You need an internet connection for that initial download. The files are then cached on your computer.

If the `pipenv` command is not recognized on Windows and Pipenv is installed for Python 3.12, you can run it as a Python module:

```powershell
py -3.12 -m pipenv install -r requirements.txt
py -3.12 -m pipenv run python zero_shot_topic_classification.py
```

Do not commit your real `.env` file or API key to GitHub.

## Project files

```text
02-classifier/
├── README.md
├── sentiment_analysis.py
├── zero_shot_topic_classification.py
├── requirements.txt
├── .env.example
└── .gitignore
```

## What I plan to try next

- Test zero-shot classification with different candidate labels and alternative wording.
- Run both approaches on the same collection of texts and manually review their outputs.
- Build a small labelled evaluation set and measure accuracy, precision, recall, and F1.
- Try a dedicated zero-shot classification model and compare its latency and results.
- Explore NLI labels such as entailment, contradiction, and neutral using premise-hypothesis pairs.

After these classification experiments, I plan to move on to embeddings and semantic search in the next project folder.
