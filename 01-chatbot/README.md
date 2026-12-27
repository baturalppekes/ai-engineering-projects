# 01 — Streaming Chatbot with Groq

A command-line chatbot built with Python, the OpenAI-compatible Groq API, and Hugging Face Transformers. This project is a hands-on introduction to the building blocks behind LLM applications: API-based inference, streaming, chat history, tokenization, context management, summarization, and usage estimation.

## 1. What this project does

The application lets a user chat with an LLM from the terminal. It:

- sends user messages and conversation history to Groq;
- streams the model's answer to the terminal as it is generated;
- keeps the conversation history so later answers can use earlier context;
- counts the user's input tokens using a Hugging Face tokenizer;
- applies a simple input-length limit and a session token budget;
- periodically summarizes older messages to keep the conversation history shorter;
- reports token usage and an estimated API cost at the end of the session.

**Important:** this is an API-based chatbot. The LLM does not run locally on the user's computer. Python sends requests to Groq, where the selected model generates the responses.

## 2. Which model is actually used? GPT-OSS vs Meta Llama

There are two different model-related components in this project. They have different jobs:

| Component | Identifier | Role in this project |
|---|---|---|
| LLM that generates answers | `openai/gpt-oss-20b` | Runs through Groq API and generates chatbot responses and conversation summaries. |
| Tokenizer | `meta-llama/Llama-3.1-8B-Instruct` | Loaded with Hugging Face `AutoTokenizer` to estimate the number of tokens in a user's input. It does **not** generate chatbot answers. |

### Why use the Meta Llama tokenizer?

The project uses `AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")` to turn the user's text into token IDs and count them. This makes it possible to demonstrate tokenization and implement a simple prompt-length check without downloading and running the full Llama model.

A tokenizer is not an LLM. It converts text into token IDs; the LLM processes those IDs and generates output. Here, the actual generation is delegated to Groq's hosted `openai/gpt-oss-20b` model.

**Accuracy note:** the tokenizer loaded here belongs to Llama 3.1, while the generation model is GPT-OSS 20B. Different models can use different tokenization rules, so this count is an approximation—not the exact token count billed by Groq. For precise usage and cost tracking, prefer the usage information returned by the inference API (when available), and use the tokenizer associated with the actual model if a compatible one is available.

### Why Groq and the OpenAI Python SDK?

Groq provides hosted inference. The project uses the OpenAI Python SDK with a custom `base_url` because Groq exposes an OpenAI-compatible API interface. This lets the application use familiar calls such as `client.chat.completions.create(...)` while sending requests to Groq.

This approach is useful when you want to experiment with LLMs without downloading model weights, setting up a GPU, or managing local inference infrastructure.

## 3. Where can this kind of chatbot be used?

This project is a basic foundation. With suitable data, security controls, integrations, and domain-specific instructions, the same architecture can be extended for:

- **Internal company assistant:** answer employee questions about policies, processes, and internal documentation.
- **Customer support:** provide first-line answers, guide users through common issues, and hand complex cases to a human.
- **Knowledge assistant:** answer questions over manuals, reports, product documentation, or other approved content. A retrieval layer such as RAG would be needed to ground answers in those sources.
- **Sales assistant:** help prepare account research, draft outreach, summarize customer conversations, and suggest follow-up actions.
- **Learning assistant:** explain concepts, generate practice questions, and support self-paced learning.
- **Workflow assistant:** collect information and, after adding tool/function calling and appropriate permissions, interact with business systems.

These are potential extensions, not features already implemented in this repository. The current version is a terminal-based general chatbot; it does not yet connect to company documents, CRM systems, websites, or external business tools.

## 4. How the code works — step by step

The main implementation is in [`chat_bot.py`](./chat_bot.py).

### Step 1 — Import libraries and load environment variables

- `openai`: provides the OpenAI-compatible client used to call Groq.
- `python-dotenv`: loads local variables from a `.env` file.
- `transformers.AutoTokenizer`: loads the Llama tokenizer for input token counting.
- `os`: reads environment variables.
- `time`: adds a small delay between streamed text chunks.

The API keys are read from environment variables rather than being written directly into the source code.

### Step 2 — Initialize the ChatBot class

The `ChatBot` class groups the chatbot's state and behavior.

In `__init__`:

1. The OpenAI client is configured with `GROQ_API_KEY` and Groq's API base URL.
2. A `system` message sets the assistant's name and response style.
3. Counters are initialized for total, input, and output tokens.
4. The iteration counter tracks how many user turns have been submitted.
5. `token_limit` sets a session-level threshold; `prompt_limit` sets the maximum accepted user-input length according to the selected tokenizer.
6. The Llama tokenizer is loaded from Hugging Face using `HF_TOKEN` where required.

### Step 3 — Understand chat roles and message history

The `messages` list stores dictionaries with a `role` and `content`:

- `system`: instructions that shape the assistant's behavior;
- `user`: the user's message;
- `assistant`: the model's response.

The full message list is sent with each chat request. This is how the model receives conversational context: the API does not automatically know the earlier turns unless the application includes them in the request.

### Step 4 — Send a request and stream the response (`bot`)

The `bot` method:

1. Adds the user's message to `self.messages`.
2. Calls `chat.completions.create` with the model name, message history, and `stream=True`.
3. Iterates over the incoming chunks.
4. Prints each available text delta immediately and appends it to `response_text`.
5. Adds the completed assistant response to the message history.
6. Calls the summarization routine after the response.

**Streaming** improves perceived responsiveness: the user sees the answer as it is generated instead of waiting for the entire response. The code also requests usage information through `stream_options={"include_usage": True}`; whether usage data is returned depends on API/model support.

### Step 5 — Count input tokens and apply limits (`chat`)

The `chat` method runs the terminal interaction loop. It:

- reads input from the user;
- exits when the user types `q`;
- ignores empty input;
- calls `self.encoding.encode(user_input)` and counts the resulting token IDs;
- rejects inputs that exceed `prompt_limit`;
- stops the session when the tracked total reaches `token_limit`;
- increments the turn counter and calls `bot`.

The current `prompt_limit` is **10 tokens** and `token_limit` is **10,000 tracked tokens**. These are learning/demo settings, not recommended production limits. Also, the prompt check counts only the new user input with the Llama tokenizer; it does not count the full message history or guarantee the exact number of tokens processed by GPT-OSS.

### Step 6 — Summarize older messages (`summarize_messages`)

To prevent the message history from growing indefinitely, the code attempts a summary every five user turns. If there are at least ten non-system messages:

1. It separates older messages from the most recent six.
2. It asks the same GPT-OSS model to summarize the older part, preserving useful facts, preferences, decisions, and context.
3. It replaces the older messages with a system-level conversation summary.
4. It keeps the original system instruction and the latest six messages.

This is a simple form of conversation memory management. A summary compresses prior context, but it may omit details; it should not be treated as a perfect record.

### Step 7 — Trim messages (`trim_messages`)

The class also contains a `trim_messages` method. It keeps system messages and only the most recent number of non-system messages (four by default). This demonstrates a simple history-trimming strategy.

**Implementation note:** the current `chat` flow does not call `trim_messages`; it is available as a separate method for experimentation. The active history-management behavior is the periodic summarization described above.

### Step 8 — Report usage and estimated cost (`report`)

At the end of the session, `report` prints the stored messages and token counters. It then calculates an estimated cost using the example input/output rates written in the code.

Those rate constants are illustrative placeholders, not a verified current price quote for GPT-OSS 20B on Groq. Update them using the applicable provider pricing before relying on the estimate. Usage counters can also remain incomplete if the API does not return usage data in the streamed response; the code should be checked against the provider's current response behavior.

### Step 9 — Start and safely finish the application (`main`)

The `main` function creates the chatbot, starts the interaction loop, handles a keyboard interrupt, and calls `report` in a `finally` block so the report is attempted when the session ends.

## 5. Setup and run

### Requirements

- Python 3.10+ (or a Python version supported by the installed dependencies)
- A Groq API key
- A Hugging Face access token if required to access the gated Llama tokenizer repository

### Install

Clone the repository and move into this project folder:

```bash
git clone https://github.com/baturalppekes/ai-engineering-projects.git
cd ai-engineering-projects/01-chatbot
```

Create and activate a virtual environment (Windows PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file based on `.env.example` and add your own credentials:

```env
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_huggingface_token
```

Run the chatbot:

```bash
python chat_bot.py
```

Type `q` to end the conversation. Do not commit your real `.env` file or API keys.

## 6. Technical concepts you can learn

By studying and modifying this project, you can practice:

1. **LLMs and inference:** what a language model does and how an application sends prompts to a hosted model.
2. **API integration:** API keys, environment variables, base URLs, client libraries, request/response flow.
3. **OpenAI-compatible APIs:** reusing a familiar SDK with a compatible provider endpoint.
4. **Tokenization:** tokens, token IDs, `AutoTokenizer`, encoding, and why token counts vary by tokenizer.
5. **Prompt engineering:** system instructions, user prompts, assistant responses, and role-based message structure.
6. **Streaming:** iterators, chunks, deltas, and incremental output.
7. **Conversation state and context windows:** storing message history and sending context with each request.
8. **Context management:** trimming older messages, summarizing conversation history, and balancing context with token budgets.
9. **Usage and cost awareness:** input/output token tracking, usage metadata, and estimating inference cost.
10. **Python application structure:** classes, constructors, instance attributes, methods, loops, conditionals, exception handling, and `finally`.
11. **Secrets management:** keeping API credentials outside source code with environment variables and `.env`.
12. **Hugging Face ecosystem:** model repositories, access tokens, and loading pretrained tokenizer assets with Transformers.

## 7. What this project does not implement yet

The following are useful next steps, but are not part of the current implementation:

- using the exact tokenizer for the generation model and validating token counts against provider usage;
- adding robust error handling, retries, and rate-limit handling for API failures;
- persisting conversations in a database;
- building a web interface or deploying the chatbot;
- connecting private documents through Retrieval-Augmented Generation (RAG);
- adding tool/function calling so the model can request Python functions or external actions;
- implementing an agent loop with tool results returned to the model;
- adding authentication, authorization, logging, monitoring, and privacy controls for production use.

## 8. Project structure

```text
01-chatbot/
├── README.md
├── chat_bot.py
├── requirements.txt
└── .env.example
```

## References

- [Groq — OpenAI Compatibility](https://console.groq.com/docs/openai)
- [Groq — Text Generation and Streaming](https://console.groq.com/docs/text-chat)
- [Hugging Face — Transformers Tokenizer](https://huggingface.co/docs/transformers/main_classes/tokenizer)
- [Hugging Face — Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)

## Status

**Implemented — learning project.** The repository contains a working command-line chatbot and this README documents its current behavior, design choices, limitations, and possible extensions.
