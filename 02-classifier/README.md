# 02 — LLM Classifier

I built this small classifier to learn how an LLM can classify text by following instructions and examples in a prompt. The first implementation focuses on sentiment analysis: given a sentence, the model returns whether its sentiment is positive, negative, or neutral.

I am sharing the code for people who are learning AI Engineering and want to see a simple example of an LLM classification task. It is intentionally small, so you can follow the API call and understand how the prompt is assembled.

## What this project does

The script takes a text input, sends it to a model through the Groq API, and prints the model's sentiment classification.

For example:

```text
Input: the movie is perfect
Output: sentiment:positive
```

The current implementation uses three labelled examples in the prompt. This is **few-shot prompting**: instead of training or fine-tuning a model, I provide examples of the expected input and output format so the model can follow the pattern when it classifies a new sentence.

## How it works

The code is in [`sentiment_analysis.py`](./sentiment_analysis.py).

### 1. Load the libraries and environment variables

```python
import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()
```

- `dotenv` loads values from a local `.env` file.
- `os` reads environment variables.
- `OpenAI` is the Python SDK client used to call the Groq API.

The API key is stored in `.env`, rather than being written directly in the code.

### 2. Initialize the Analyzer class

The `Analyzer` class keeps the model client and the prompt examples together.

```python
self.llm = OpenAI(
    api_key=os.getenv('GROQ_API_KEY'),
    base_url='https://api.groq.com/openai/v1'
)
```

The OpenAI Python SDK is configured with Groq's API endpoint. The SDK provides the client interface, while Groq hosts the model and processes the request.

### 3. Give the model instructions and examples

The `self.messages` list contains one system message and three example conversations.

The system message tells the model which labels to use: positive, negative, or neutral. The following user-assistant pairs show examples of each label:

| Example text | Expected label |
|---|---|
| I absolutely loved this restaurant! | positive |
| the wait time was way too long | negative |
| it was an average experience, nothing special | neutral |

These examples are included in the prompt as context. This is why the approach is called **few-shot prompting**. The model is not being retrained; it uses the examples provided at inference time to guide its response.

### 4. Send a new text for classification

The `sentiment_analysis(self, text)` method receives a string. It sends the examples stored in `self.messages` together with the new user message:

```python
messages=[
    *self.messages,
    {'role': 'user', 'content': text}
]
```

The `*self.messages` expression unpacks the existing list into the new list. The new text is appended as another user message.

The API request uses:

- `model='openai/gpt-oss-20b'` to select the model available through Groq.
- `temperature=0.1` to keep the output relatively consistent. A low temperature does not guarantee identical outputs in every situation.
- `messages` to send the instruction, examples, and text to classify.

The method returns the text in `response.choices[0].message.content`.

### 5. Run the application

The `main()` function creates an `Analyzer`, passes a sentence to `sentiment_analysis()`, and prints the returned classification.

The final condition:

```python
if __name__ == "__main__":
    main()
```

runs `main()` when this file is executed directly. It does not automatically run the function when the file is imported by another Python module.

## Few-shot vs zero-shot classification

This first version is a **few-shot** example because the prompt contains labelled examples.

- **Zero-shot:** give the model the classification instruction, but no labelled examples.
- **Few-shot:** give the model the instruction and a small number of labelled examples.

Trying both approaches with the same set of test sentences is a useful next experiment. You can compare whether the examples make the output more consistent for your use case.

## Where could it be used?

Sentiment classification can be a starting point for applications such as:

- sorting customer reviews into positive, negative, and neutral groups;
- analysing feedback from surveys;
- helping support teams identify negative customer experiences;
- reviewing comments about a product or service.

This script is a basic demonstration, not a production sentiment-analysis system. It does not currently process batches, store results, or measure classification quality.

## What you can learn from this project

By running and modifying the script, you can practise:

- **LLM API integration:** connecting a Python application to a hosted model.
- **Prompt engineering:** writing instructions and examples that guide model output.
- **Few-shot prompting:** using labelled examples as in-context guidance.
- **Text classification:** mapping free-form text to a defined set of labels.
- **Chat message structure:** working with system, user, and assistant roles.
- **Python fundamentals:** classes, methods, lists, dictionaries, function arguments, and environment variables.
- **Inference parameters:** understanding how temperature can affect response variability.

## Run it locally

You need Python and a Groq API key.

Clone the repository and move into the project folder:

```bash
git clone https://github.com/baturalppekes/ai-engineering-projects.git
cd ai-engineering-projects/02-classifier
```

Create and activate a virtual environment on Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

You can use `.env.example` as the template. Then run:

```bash
python sentiment_analysis.py
```

Do not commit your real `.env` file or API key to GitHub.

## Project files

```text
02-classifier/
├── README.md
├── sentiment_analysis.py
├── requirements.txt
└── .env.example
```

## Next steps

I plan to extend this folder with a few related experiments:

1. A zero-shot classifier, where the model receives labels and instructions but no labelled examples.
2. An NLI-based classifier using premise-hypothesis pairs and the labels entailment, contradiction, and neutral.
3. A small evaluation set to compare the approaches on the same examples.

These are planned extensions; they are not part of the current sentiment-analysis script yet.
