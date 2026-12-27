# Streaming chatbot with Groq

I built this project to understand what happens behind a simple LLM-powered chatbot. It runs in the terminal, sends messages to a model through the Groq API, and prints the response as it arrives.

I am sharing the project for people who are interested in AI Engineering or are just getting started. You can use the code as a small example, run it yourself, change it, and learn how the main parts of an LLM application fit together.

**Repository:** [ai-engineering-projects](https://github.com/baturalppekes/ai-engineering-projects)  
**Main file:** [chat_bot.py](./chat_bot.py)

## What I built

The chatbot keeps the messages from the current conversation and sends them to the model with each request. It also counts the tokens in each new user message, applies a simple input limit, and summarizes older messages after a number of turns.

The current version is a command-line project. It does not have a web interface, database, document search, or connections to external business applications.

## Models and tools

There are two model-related components in the code, and they do different jobs.

| Component | Name | What it does |
| --- | --- | --- |
| Chat model | `openai/gpt-oss-20b` | Generates the chatbot's answers and the conversation summaries. The request is sent to Groq. |
| Tokenizer | `meta-llama/Llama-3.1-8B-Instruct` | Splits the user's input into token IDs so the code can count them. It does not generate answers. |

### Why did I use the Llama tokenizer?

I wanted to work with tokenization and understand how an application can estimate the length of a prompt before sending it to an LLM. I used Hugging Face Transformers' `AutoTokenizer` to load the tokenizer for Meta Llama 3.1 8B Instruct.

The full Llama model is not downloaded or run for this task. The code only loads its tokenizer.

One thing to keep in mind: the chatbot's response model is GPT-OSS 20B, while the tokenizer belongs to Llama 3.1. Different models may split the same text into different tokens. So the count used for the input limit is an approximation, not the exact token count for GPT-OSS or the usage reported by Groq. If you adapt this project, use a tokenizer that matches the generation model when one is available, and compare estimates with the provider's usage data.

### Why Groq and the OpenAI Python SDK?

I use Groq to access the hosted model instead of running model weights on my own computer. Groq provides an OpenAI-compatible API, so I can use the OpenAI Python package and point it to Groq with a custom `base_url`.

This is useful when learning how to send requests to an LLM without setting up local model inference or a GPU environment.

## How the code works

The implementation is in `chat_bot.py`. The notes below follow the order in which the application is structured.

### 1. Imports and environment variables

At the top of the file, I import the packages used by the application:

- `openai` creates the API client.
- `python-dotenv` reads values from a local `.env` file.
- `transformers` loads the Llama tokenizer.
- `os` reads environment variables.
- `time` adds a short delay while streamed text is printed.

The API credentials are kept outside the Python file. The application reads `GROQ_API_KEY` and `HF_TOKEN` from the environment.

### 2. The `ChatBot` class and `__init__`

I put the chatbot's main state and methods inside a class called `ChatBot`.

When an object is created, `__init__`:

1. Creates the OpenAI client and points it to Groq's API.
2. Sets the initial system message. This tells the assistant its name and how it should respond.
3. Creates counters for input, output, and total tokens.
4. Sets the turn counter and the two limits used by the application.
5. Loads the Llama tokenizer from Hugging Face.

The `messages` list starts with a system message. As the conversation continues, user messages and assistant responses are added to this list.

### 3. Message roles and conversation history

Each message is a Python dictionary with a `role` and `content`.

The code uses three roles:

- `system` contains instructions for the assistant.
- `user` contains what the person typed.
- `assistant` contains the model's response.

The application sends the message list with each request. This is how the model receives earlier parts of the conversation. The API call does not automatically include the history stored in my Python program; the application has to send it.

### 4. Calling the model and streaming the answer: `bot()`

The `bot` method sends the user's message to Groq.

It adds the new message to the history, then calls:

```python
self.llm.chat.completions.create(
    model='openai/gpt-oss-20b',
    messages=self.messages,
    stream=True,
    stream_options={'include_usage': True}
)
```

With `stream=True`, the response arrives in chunks instead of one complete response. The code loops over those chunks, prints each text delta, and adds the text to `response_text`. Once the response is complete, it stores the assistant's answer in the conversation history.

The request also asks for usage information with `include_usage`. Whether usage data is included depends on the provider's support for that option. The counters in this project rely on that data being returned.

### 5. The chat loop and token limit: `chat()`

The `chat` method handles the terminal interaction.

It reads what the user types, ignores empty messages, and exits when the user enters `q`. Before sending a message, it runs:

```python
token_count = len(self.encoding.encode(user_input))
```

The tokenizer turns the text into token IDs. The code counts those IDs and compares the result with `prompt_limit`.

The current values are:

- `prompt_limit = 10`: maximum token count for a single new user input, according to the Llama tokenizer.
- `token_limit = 10000`: session threshold checked against the usage counters.

These values are deliberately small for experimentation. The input check only counts the new message; it does not count the full conversation history. Because the tokenizer is not the one used by GPT-OSS, it should not be treated as an exact context-window or billing check.

### 6. Summarizing the conversation: `summarize_messages()`

As more messages are added, the conversation history gets longer. Sending the entire history on every request can increase token usage.

In this project, the summarization method runs every five user turns. It waits until there are at least ten non-system messages, then separates the older messages from the latest six.

The older messages are sent to GPT-OSS with an instruction to summarize useful context. The code replaces those older messages with the summary and keeps the latest six messages.

This is a basic example of conversation history management. A summary can lose details, so it is not a perfect replacement for the original messages.

### 7. Removing older messages: `trim_messages()`

There is also a `trim_messages` method. It keeps system messages and the latest few non-system messages. By default, it keeps four.

I included this method to try a simpler way of limiting conversation history. It is not currently called by the main chat flow. The method that is active in the current version is `summarize_messages()`.

### 8. Token report and estimated cost: `report()`

When the session ends, `report` prints the messages and the token counters. It also calculates an estimated cost using the input and output rates currently written in the Python file.

Those rates are example values in the code, not a verified current Groq price. If you want to use the cost calculation for a real project, check Groq's current pricing and update the values. The estimate will also be incomplete if usage information is not returned by the streaming response.

### 9. Starting and ending the program: `main()`

The `main` function creates the chatbot and starts the chat loop. It catches a keyboard interrupt and calls `report()` in a `finally` block so the report is attempted when the program exits.

## Where could this be used?

I built this as a small general-purpose chatbot, but the same basic request-and-response pattern can be used in other projects.

For example, you could adapt it into:

- an internal assistant that answers employee questions;
- a customer support chatbot for common questions;
- a learning assistant that explains topics and asks practice questions;
- a sales assistant that helps draft messages or summarize customer conversations;
- a knowledge assistant that answers questions using company documents.

These are ideas for future versions, not features in the current code. To answer questions from private documents, for example, you would need to add a retrieval system such as RAG. To let the model take actions in other applications, you would need to add tool or function calling and control which actions it is allowed to perform.

## What you can learn from the project

If you are learning AI Engineering, I recommend opening `chat_bot.py` and following the methods alongside this README. You can use this project to get familiar with:

- **LLM APIs:** sending prompts to a hosted model and reading its response.
- **OpenAI-compatible APIs:** using the OpenAI Python package with another provider's endpoint.
- **Prompt structure:** system, user, and assistant roles.
- **Tokens and tokenization:** how text is converted into token IDs and why token counts matter.
- **Streaming:** receiving and displaying a response in chunks.
- **Conversation history:** keeping earlier messages and sending them as context.
- **Context management:** trimming messages and summarizing older parts of a conversation.
- **Python:** classes, methods, lists, dictionaries, loops, conditionals, exceptions, and environment variables.
- **Hugging Face Transformers:** loading a tokenizer from a model repository.

You do not need to understand every concept before running the project. Start by getting the chatbot working, then change one part at a time and observe what happens.

## Run it on your computer

You need Python, a Groq API key, and a Hugging Face token if access to the tokenizer repository requires authentication.

Clone the repository:

```bash
git clone https://github.com/baturalppekes/ai-engineering-projects.git
cd ai-engineering-projects/01-chatbot
```

Create and activate a virtual environment on Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the packages:

```bash
pip install -r requirements.txt
```

Create a local file named `.env` in the project folder. You can copy the structure from `.env.example`:

```env
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_huggingface_token
```

Then run:

```bash
python chat_bot.py
```

Type `q` to end the session. Keep your real `.env` file private and do not upload API keys to GitHub.

## Ideas for trying it out

Once you have run the project, here are a few changes you can make:

1. Change the system message and see how it affects the assistant's answers.
2. Increase `prompt_limit` and test messages of different lengths.
3. Change the number of recent messages kept by `trim_messages()`.
4. Change the summarization interval and compare the resulting conversation history.
5. Add error handling for invalid API keys, network errors, and rate limits.
6. Save conversation history to a file or database.
7. Build a simple web interface.
8. Add RAG so the chatbot can answer questions using a set of documents.
9. Add tool calling so the model can request specific functions.

The last few ideas require additional code and are not part of the current version.

## Project files

```text
01-chatbot/
├── README.md
├── chat_bot.py
├── requirements.txt
└── .env.example
```

## References

- [Groq API documentation](https://console.groq.com/docs/openai)
- [Groq text chat and streaming](https://console.groq.com/docs/text-chat)
- [Hugging Face Transformers: AutoTokenizer](https://huggingface.co/docs/transformers/main_classes/tokenizer)
- [Meta Llama 3.1 8B Instruct tokenizer](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
