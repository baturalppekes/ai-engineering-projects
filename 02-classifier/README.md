# 02 — Text Classification

I built these two small experiments to understand how text classification can be approached with language models. One uses an LLM through the Groq API to classify sentiment with examples in the prompt. The other uses a Hugging Face NLI model to assign a topic without task-specific examples.

I am sharing the code for people who are interested in AI Engineering or are just getting started. Both scripts are small enough to run locally and modify while learning how classification models work.

## What is in this folder?

| File | Task | Approach |
|---|---|---|
| [`sentiment_analysis.py`](./sentiment_analysis.py) | Classify a review as positive, negative, or neutral | Few-shot prompting with GPT-OSS 20B through Groq |
| [`zero_shot_topic_classification.py`](./zero_shot_topic_classification.py) | Classify a text as finance, health, or sport | Zero-shot classification with DistilBERT MNLI |

These examples use different models and different approaches. The first sends a request to a hosted LLM. The second downloads a pretrained model from Hugging Face and runs inference locally on the selected device.

## 1. Few-shot sentiment analysis

In `sentiment_analysis.py`, I use the Groq API with the OpenAI Python SDK. The prompt contains an instruction and three labelled examples:

| Example text | Expected label |
|---|---|
| I absolutely loved this restaurant! | positive |
| the wait time was way too long | negative |
| it was an average experience, nothing special | neutral |

When a new review is passed to `sentiment_analysis()`, these examples are sent with it. The model uses them as in-context guidance to produce a sentiment label.

This is called **few-shot prompting**. The model is not retrained; the examples are included in the prompt for that request.

The API client reads `GROQ_API_KEY` from a local `.env` file and connects to Groq's OpenAI-compatible endpoint. The selected model is `openai/gpt-oss-20b`.

## 2. Zero-shot topic classification

The second experiment is in `zero_shot_topic_classification.py`. It takes a text and compares it with three candidate topics:

- `finance`
- `health`
- `sport`

The example input is:

```text
fitness activity is good for our body
```

The model should rank `health` as the most relevant topic. The exact scores can vary with model and pipeline versions.

### Why is this zero-shot?

I provide the input text and the candidate labels, but I do not provide labelled examples for these three topics and do not fine-tune the model for this task.

Zero-shot does not mean that the model has never been trained. The model was pretrained and then fine-tuned for Natural Language Inference (NLI). The zero-shot pipeline lets me use that learned language understanding to classify new text into labels supplied at inference time.

### The model: DistilBERT MNLI

The script loads this model:

```python
from transformers import pipeline

self.classifier = pipeline(
    "zero-shot-classification",
    model="typeform/distilbert-base-uncased-mnli"
)
```

DistilBERT is a smaller, distilled version of BERT. This particular checkpoint was fine-tuned on the Multi-Genre Natural Language Inference (MNLI) task.

It is an **encoder-based model**, not a text-generating chatbot. The pipeline uses its NLI capability to compare the input text with each candidate label.

### How NLI makes zero-shot classification possible

NLI models are trained to evaluate the relationship between two pieces of text:

- **Premise:** the text provided by the user.
- **Hypothesis:** a statement that the model evaluates against the premise.

For the input `fitness activity is good for our body`, the pipeline evaluates candidate labels by creating a hypothesis for each one. With the default hypothesis template, the comparisons are similar to:

| Candidate label | Example hypothesis |
|---|---|
| finance | This example is finance. |
| health | This example is health. |
| sport | This example is sport. |

The NLI model estimates whether the premise supports each hypothesis. The zero-shot pipeline uses the entailment scores to rank the candidate labels.

In other words, the model is not being asked to generate a new category. It is comparing the text with the categories I supplied.

### Step-by-step code walkthrough

**1. Import the pipeline**

```python
from transformers import pipeline
```

The `pipeline` function is a high-level interface from Hugging Face Transformers. It handles the tokenizer, model input preparation, inference, and output formatting for a supported task.

**2. Load the model**

```python
self.classifier = pipeline(
    "zero-shot-classification",
    model="typeform/distilbert-base-uncased-mnli"
)
```

- `zero-shot-classification` selects the task.
- `model` identifies the pretrained NLI model.
- The model files are downloaded from Hugging Face the first time the script runs and cached locally for later use.

**3. Define the labels**

```python
labels = ["finance", "health", "sport"]
```

These are the topics I want the model to compare. You can replace them or add more labels for another use case.

The wording matters. Clear, distinct candidate labels usually make the task easier to interpret. For more specific categories, descriptive labels can be more useful than single broad words.

**4. Classify the input**

```python
result = self.classifier(
    text,
    candidate_labels=labels
)
```

The pipeline returns a dictionary with three main fields:

- `sequence`: the original input text;
- `labels`: candidate labels sorted from the highest score to the lowest;
- `scores`: the corresponding scores in the same order.

For the default single-label setup, the scores are normalized across the candidate labels supplied in that call. They are useful for ranking those candidates, but they should not be treated as calibrated probabilities or a guarantee that the top label is correct.

**5. Display the prediction**

```python
print(f"Predicted topic: {result['labels'][0]}")
print(f"Top score: {result['scores'][0]:.4f}")

for label, score in zip(result["labels"], result["scores"]):
    print(f"{label}: {score:.4f}")
```

Because the pipeline sorts the labels by score, `result['labels'][0]` is the highest-ranked candidate. The `zip()` function pairs each label with its score so all candidates can be displayed together.

## Few-shot vs zero-shot

| | Few-shot | Zero-shot |
|---|---|---|
| Labelled examples provided in the prompt | Yes | No |
| Task-specific fine-tuning for this example | No | No |
| What guides the classification? | Instructions and examples | Candidate labels and the model's pretrained / NLI capabilities |
| Example in this folder | Sentiment with GPT-OSS through Groq | Topic classification with DistilBERT MNLI |

These are inference approaches, not model architectures. The two scripts also use different models, so their scores should not be compared as a controlled benchmark.

## Sentiment analysis vs topic classification

The two tasks answer different questions:

- **Sentiment analysis:** What feeling or opinion does the text express? For example, positive, negative, or neutral.
- **Topic classification:** What is the text mainly about? For example, finance, health, or sport.

A text can have both a topic and a sentiment. For example, `The new running shoes are terrible` could be about sport and express negative sentiment.

## Where could these approaches be used?

Sentiment analysis can help group customer reviews, survey responses, and product feedback by tone.

Topic classification can help route incoming messages to the right team. For example, an invoice question could be routed to finance, an exercise question to health, and a match-related message to sport.

These scripts are learning examples. They do not currently include batch processing, a labelled evaluation dataset, confidence thresholds, or production monitoring.

## What I am learning from these examples

By running and modifying the scripts, I can practise:

- Python classes, methods, lists, dictionaries, and function arguments;
- connecting a Python application to a hosted LLM API;
- environment variables and keeping API credentials out of source code;
- system, user, and assistant message roles;
- few-shot prompting and in-context examples;
- Hugging Face Transformers pipelines;
- BERT and DistilBERT encoder models;
- Natural Language Inference (NLI);
- zero-shot classification with candidate labels;
- interpreting model scores and comparing classification approaches.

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

This script calls Groq. Copy `.env.example` to `.env` and add your own API key:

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

The first run downloads the model files, so an internet connection is needed. The files are cached on your computer and reused on later runs.

If you use Pipenv instead of `venv`, install the dependencies with:

```powershell
pipenv install -r requirements.txt
pipenv run python zero_shot_topic_classification.py
```

On Windows, if `pipenv` is installed for Python 3.12 but the command is not on PATH, you can invoke it as a module:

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

- Test different candidate labels and alternative wording.
- Run both approaches on the same collection of texts and review their outputs.
- Build a labelled evaluation set and measure accuracy, precision, recall, and F1.
- Compare zero-shot classification with a traditional supervised classifier.
- Explore NLI directly with premise-hypothesis pairs and the labels entailment, contradiction, and neutral.

After these classification experiments, I plan to move on to embeddings and semantic search in the next project folder.
