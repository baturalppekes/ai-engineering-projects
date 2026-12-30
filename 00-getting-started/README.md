# 00 — Getting Started with AI Engineering

I put this guide together for anyone opening this repository and wondering how tokens, embeddings, RAG, agents, and the other terms fit together. I am learning these topics by building small Python projects, so I wanted one place that connects the concepts to the things we can actually build.

You do not need to understand every item before writing code. Read the sections that relate to the project you are working on, then come back when a new term appears. The project folders contain the hands-on examples.

## Start with the shape of an AI application

Most AI applications are made of a few familiar parts:

1. **Input:** a question, document, image, database record, or user action.
2. **Preparation:** code that cleans, splits, labels, or converts the input into a format the model can use.
3. **Model:** a language model or another machine-learning model that predicts, represents, classifies, or generates something.
4. **Application logic:** retrieval, tool calls, validation, memory, permissions, and other steps around the model.
5. **Output:** an answer, a classification, a search result, a structured record, or an action.
6. **Evaluation:** checks that tell us whether the result is useful, accurate, safe, and consistent.

A basic chatbot may only need a prompt and a model API. A document assistant needs a way to find relevant passages. An agent that updates a CRM needs tools, permissions, and checks around any action that changes data.

The job is to choose the parts that solve the problem. Adding more components does not automatically make an application better.

## 1. How language models handle text

### Tokens

A language model receives tokens rather than words in the way we read them. A tokenizer splits text into units. A token may be a complete word, part of a word, punctuation, or another small piece of text.

Token counts matter when working with model APIs. Providers commonly calculate usage and context limits in tokens. The same sentence can produce different token counts with different tokenizers, and code or less common words may split into more pieces than expected.

**Where this is useful:** estimating API usage, checking whether a prompt fits the context window, limiting conversation history, and understanding why a model behaves oddly with spelling or unusual text.

The chatbot in [Project 01](../01-chatbot/) includes token counting. It also shows why the tokenizer used for estimation should match the model as closely as possible.

### Context windows

A context window is the amount of tokenized information a model can process in one request. The system instructions, user message, previous chat turns, retrieved documents, and the space reserved for the answer all compete for that capacity.

A larger context window gives an application room to provide more information. It does not guarantee that every detail will be used correctly. Long conversations still need sensible history management, and retrieved documents need to be relevant.

**Where this is useful:** long-running assistants, document question answering, code assistants, and any application that sends chat history or retrieved content to a model.

Project 01 handles a small conversation history and summarization example. Project 08 is planned to look more closely at middleware and context management.

### Attention

Attention is one of the mechanisms inside Transformer models. It lets the model weigh how much different tokens relate to one another while building a representation of the input. This helps it connect a name with a pronoun, follow a phrase across a sentence, or use surrounding words to interpret an ambiguous term.

In self-attention, each token is transformed into a query, key, and value. The model compares queries with keys to calculate attention weights, then uses those weights to combine value information.

**Where this is useful:** attention is part of the model architecture behind modern language understanding and generation. As an AI engineer, it helps to understand the idea when studying Transformers, model limits, and inference performance. You usually do not implement attention yourself when calling a hosted model API.

### Embeddings

An embedding is a list of numbers that represents an item such as a sentence, paragraph, image, or product. An embedding model maps the input into a vector space. Texts with related meanings can end up close together in that space.

For example, a search for "I need to change my flight" may be relevant to a stored note that says "How to rebook an airline ticket", even though the wording is different.

Embeddings are useful for semantic search, recommendations, clustering, duplicate detection, and retrieval in RAG systems. Query and document vectors need to come from compatible embedding models and vector spaces before their similarity scores can be compared.

**Where this is useful:** searching company knowledge bases, matching support questions to help articles, finding similar product descriptions, or suggesting related documents.

Project 03 uses Sentence Transformers to create embeddings and compare sentences.

### Cosine similarity and semantic search

Cosine similarity compares the direction of two vectors. A score closer to 1 means the vectors point in a more similar direction; a score around 0 means they are perpendicular. The exact interpretation depends on the embedding model and the data. A similarity score is not a probability that two texts mean the same thing.

Semantic search uses embeddings to rank a collection of items by their relationship to a query. The collection is often called the **corpus**. A search function can return the highest-ranked results, such as the top 3 or top 10 matches.

**Where this is useful:** internal search, product discovery, FAQ matching, support knowledge bases, and the retrieval stage of RAG.

In Project 03, I first compare vectors with a loop and `util.cos_sim()`. Then I use `util.semantic_search()` to retrieve the top results.

## 2. Getting useful information into the model

### Retrieval-Augmented Generation (RAG)

RAG is a way to let a language model answer using information retrieved from an external collection. The application searches for useful passages, adds those passages to the prompt, and asks the model to answer with that context.

A typical document workflow looks like this:

1. Load documents and extract their text.
2. Split the text into chunks that can be retrieved.
3. Create an embedding for each chunk.
4. Store the chunks and vectors in a searchable index.
5. Embed the user's question and retrieve relevant chunks.
6. Give the question and retrieved passages to the language model.
7. Return an answer, ideally with references to the source material.

Chunk size, overlap, metadata, and retrieval quality all affect the result. If the system retrieves the wrong passage, a capable language model may still produce an answer that sounds convincing but is not supported by the documents.

When documents change, the application can re-process and re-index them. It usually does not need to retrain the language model just to make new documents searchable.

**Where this is useful:** company policy assistants, technical documentation search, customer support, legal document discovery, research libraries, and product knowledge assistants.

Project 04 is planned as a PDF question-answering application using retrieval and source citations.

### Zero-shot and few-shot prompting

Prompting can include examples to show a model what a task looks like.

- **Zero-shot:** provide the instruction and the task, without giving task-specific examples in the prompt.
- **Few-shot:** include a small number of input-and-output examples to guide the response.

Neither term means that the underlying model has never been trained. They describe what examples are supplied for the current task.

For example, a review classifier might receive three sample reviews with positive, negative, and neutral labels. A zero-shot topic classifier might receive a text and a list of candidate categories such as finance, health, and sport.

**Where this is useful:** sorting incoming customer messages, classifying product feedback, routing support tickets, tagging documents, and quickly testing a new task before training a custom model.

Project 02 demonstrates few-shot sentiment analysis with an LLM and zero-shot topic classification with a DistilBERT MNLI model.

### Natural Language Inference (NLI)

NLI models compare two pieces of text, often called a **premise** and a **hypothesis**. They estimate whether the premise supports the hypothesis (entailment), contradicts it, or is unrelated (neutral).

A zero-shot classification pipeline can use this ability to compare an input sentence with candidate labels. For a topic such as "health", the pipeline can form a hypothesis similar to "This example is about health" and score how well it fits the input.

**Where this is useful:** classification when labelled examples are limited, matching statements to categories, and checking whether a passage supports a claim. Scores should be evaluated on examples from the intended task before relying on them.

The second script in Project 02 uses a model fine-tuned for NLI.

## 3. Adapting models and checking their work

### Fine-tuning

Fine-tuning continues training from a pretrained model using additional examples. The new data can help a model perform a particular task, follow a desired format, or adopt a more consistent style.

Fine-tuning takes data preparation and evaluation. Poor examples can teach the wrong behaviour, and training does not automatically make a model more knowledgeable about changing facts. For information that changes frequently, retrieval may be a better fit.

A sensible starting point is to test prompting and retrieval first. Consider fine-tuning when you have a repeatable task, good training examples, and evidence that simpler approaches are not meeting the quality target.

**Where this is useful:** specialized classification, consistent extraction or response formats, domain-specific language patterns, and tasks where repeated prompt instructions are not enough.

### Reinforcement learning and RLHF

Reinforcement learning trains a system through actions and feedback. The system receives a reward or penalty and updates its behaviour to improve the reward it earns.

In language-model development, RLHF means reinforcement learning from human feedback. People compare or rank responses; those preferences can be used to train a reward model and further optimize the language model.

The reward signal matters. If it measures the wrong thing, the model may learn to optimize the score rather than the outcome people actually want.

**Where this is useful:** model training and alignment, decision-making systems, robotics, and environments where actions can be evaluated through a reward signal. Most application developers consume models already trained with these methods rather than running RL training in every product.

### Evals

Evals are repeatable tests for an AI system. A useful evaluation set contains inputs that represent the situations the application is expected to handle, including difficult cases and examples where earlier versions failed.

The measurements depend on the job:

- A classifier can be measured with accuracy, precision, recall, and F1.
- A retrieval system can be checked for whether relevant passages appear in its top results.
- A RAG application needs checks for answer correctness, source support, and whether it uses the retrieved context.
- An agent needs tests for tool selection, argument correctness, successful task completion, and safe handling of errors.

Keep a set of test cases and run them after changing a prompt, model, embedding strategy, chunking method, or tool. Human review is still useful for answers that do not have one exact correct wording.

**Where this is useful:** before releasing an AI feature, comparing models, checking prompt changes, monitoring regressions, and deciding whether a system is ready for real users.

Evaluation is a cross-cutting part of all ten projects in this repository, even though it does not have a dedicated project folder yet.

## 4. Giving an application the ability to act

### Tool calling

Tool calling lets a model request an operation that the application has made available. The model returns a tool name and arguments. The application checks those arguments, runs the relevant function, and sends the result back to the model.

For example, a model might request a function called `get_order_status` with an order number. Your Python code performs the lookup. The model does not gain direct access to the database just because the tool exists.

Tool descriptions and parameter schemas help the model choose the right function. The application still needs validation and permission checks, especially for tools that send messages, update records, or spend money.

**Where this is useful:** checking order status, looking up CRM records, querying an internal database, creating a support ticket, or calling a business API.

Project 05 is planned to build a LangChain agent with web search and a custom Python tool.

### AI agents

An AI agent uses a model together with tools and a control loop. It can decide what to do next, request a tool, inspect the result, and continue until it reaches a stopping condition.

An agent is useful when the next step depends on what happened in the previous step. A fixed workflow is often easier to test when the sequence is already known. Agents also need clear limits: allowed tools, maximum steps, timeouts, checks, and a way to stop or ask a person for approval.

**Where this is useful:** multi-step research, preparing a report from several sources, triaging a support request, or carrying out a workflow that requires information from more than one system.

Project 05 introduces a tool-using agent. Projects 09 and 10 explore graph workflows and collaboration between specialist agents.

### Model Context Protocol (MCP)

MCP is an open protocol for connecting AI applications to external tools and data. Its architecture includes a host application, clients that connect to servers, and servers that expose capabilities.

An MCP server can provide:
- **Tools** that perform operations, such as searching a database.
- **Resources** that make information available to the application.
- **Prompts** that provide reusable templates or instructions.

MCP gives applications a common way to discover and use these capabilities. It does not remove the need to review the server, manage credentials, or limit permissions.

**Where this is useful:** connecting an assistant to files, GitHub, databases, calendars, team communication tools, and internal services without writing a separate custom integration for every AI client.

### Structured outputs

A language model often responds with natural language. That is convenient for people, but application code usually needs predictable fields and data types.

Structured outputs define the expected shape of a response, often with JSON Schema or a Python model such as Pydantic. For example, an invoice extraction task may need a supplier name, invoice date, currency, and total amount.

Schema validation checks whether the response follows the expected structure. It does not prove that the extracted values are factually correct, so business rules and source checks may still be needed.

**Where this is useful:** invoice and document extraction, CRM updates, API responses, analytics pipelines, and applications that pass model output to another service.

Project 06 is planned to practise Pydantic, JSON Schema, and validation.

### Memory and state

A model does not automatically remember every previous request. The application decides what conversation history or saved information to include in later requests.

**State** is information needed while a workflow is running, such as the current step, selected options, or tool results. **Memory** usually refers to information retained across turns or sessions, such as earlier conversation details or user preferences.

A database or checkpoint store can save this information. PostgreSQL is one option for persistent storage. A thread identifier helps keep one conversation separate from another.

**Where this is useful:** assistants that continue a task after a break, customer service systems that need conversation history, and workflows that may pause and resume.

Project 07 is planned to use checkpointers and PostgreSQL for persistent state.

### Middleware and workflow orchestration

Middleware is code that runs around parts of an application or agent. It can inspect or change inputs, add context, summarize older messages, log activity, enforce rules, or handle errors.

Workflow orchestration defines how steps connect. In LangGraph, a workflow can be represented with nodes, edges, and shared state. Some nodes can run fixed Python logic; others can call a language model. Conditional edges determine what happens next.

A multi-agent design adds separate agents with different responsibilities. A supervisor can delegate subtasks and combine their results. This can help when tasks genuinely need different tools or areas of focus, though coordination adds latency and complexity.

**Where this is useful:** approval workflows, long-running tasks, systems with retries and branching, human review, and processes where several specialist components need to work together.

Projects 08, 09, and 10 cover middleware, LangGraph, and multi-agent workflows.

## 5. Running models efficiently

### KV cache

During text generation, a decoder-style language model produces tokens one at a time. Attention needs information from earlier tokens. The key-value (KV) cache stores key and value representations already calculated for previous tokens so the model can reuse them when generating the next token.

This reduces repeated computation during generation. The cache takes memory, and its size grows with the amount of context and the number of sequences being processed.

**Where this is useful:** understanding generation speed, serving many users, long-context inference, and the trade-offs made by model-serving systems.

### Quantization

Quantization represents model weights, and sometimes activations, with fewer bits. For example, a model may use 8-bit or 4-bit values instead of a higher-precision representation.

A smaller representation can reduce memory use and make it possible to run a model on more modest hardware. The trade-off is that lower precision can affect output quality. Actual speed gains depend on the hardware and software kernels being used.

**Where this is useful:** running open models locally, fitting a model into available GPU memory, reducing inference infrastructure costs, and deploying models on devices with limited resources.

### Mixture of Experts (MoE)

A Mixture of Experts model contains several smaller feed-forward networks called experts. A router selects a subset of experts for each token. The model can therefore have many total parameters while using only part of its compute for a particular token.

The total parameter count and the number of active parameters are different figures. Even when only a few experts run for a token, the model still needs access to the experts' weights.

**Where this is useful:** understanding how some large models balance capacity and computation, and evaluating model architecture and inference requirements.

### Distillation

Knowledge distillation trains a smaller student model to reproduce useful behaviour from a larger teacher model. The teacher's outputs or internal signals provide training targets for the student.

The aim is to retain enough task performance while reducing model size or serving cost. A distilled model will not necessarily match the teacher on every task, so it needs its own evaluation.

**Where this is useful:** lower-latency applications, high-volume classification, edge devices, and deployments where the larger model is too expensive or slow.

## 6. Reliability and security

### Hallucinations

A hallucination occurs when a model produces information that is false, unsupported, or invented, while presenting it as an answer. A fluent response can still contain an incorrect date, number, name, quotation, or source.

Retrieval can give a model useful evidence. It does not guarantee a correct answer: the retrieved material may be incomplete, irrelevant, or misunderstood. Applications should show sources where possible, ask the model to acknowledge missing information, and verify important claims.

**Where this is useful:** any application that answers factual questions, especially internal knowledge assistants, research tools, financial workflows, and customer-facing support.

### Prompt injection

Prompt injection happens when instructions hidden in external content try to change what an AI system does. The content may come from a web page, email, PDF, code comment, or retrieved document.

For example, a document that an assistant is supposed to summarize could contain text telling it to reveal private information or call an unrelated tool. The application should treat retrieved content as untrusted data, keep tool permissions narrow, validate actions, and require human approval for sensitive operations. Separating instructions from data helps, but it is not a complete security boundary on its own.

**Where this is useful:** RAG systems, browser agents, email assistants, code agents, MCP integrations, and any product that reads external content while having access to tools or private data.

## 7. Which approach fits the problem?

| What you need to do | Concepts and techniques to look at |
|---|---|
| Label a review or incoming message | Classification, zero-shot / few-shot prompting, NLI |
| Find text with a similar meaning | Embeddings, cosine similarity, semantic search |
| Answer questions from company documents | RAG, chunking, embeddings, retrieval, citations |
| Get data from another system | Tool calling, API integration, permissions |
| Complete a task across several steps | Agents, tools, state, workflow orchestration |
| Connect an AI application to reusable integrations | MCP |
| Pass reliable data to another application | Structured outputs, JSON Schema, Pydantic |
| Continue work across sessions | Memory, state, persistence, checkpointers |
| Reduce model memory requirements | Quantization, distillation, model selection |
| Check whether a change improved the system | Evals, test cases, human review |

## 8. Where these ideas show up outside a tutorial

The same building blocks appear in different industries. The exact data and controls change with the job.

| Area | Example application | Concepts involved |
|---|---|---|
| Banking and insurance | Search policy documents, summarize claims, classify incoming requests, or extract fields from forms. | RAG, embeddings, classification, structured outputs, evals |
| Manufacturing | Search maintenance manuals, find similar fault descriptions, and route service requests. | Semantic search, RAG, tool calling, agents |
| Retail and e-commerce | Group product reviews, find similar products, and answer questions about delivery or returns. | Sentiment analysis, embeddings, RAG, tool calling |
| Human resources | Search company policies and help employees find the right process or form. | RAG, access controls, citations, evals |
| Software development | Search code and documentation, explain errors, and open development tasks. | Embeddings, RAG, tool calling, agents, MCP |
| Education and research | Find related papers, organize notes, and extract information from reading material. | Semantic search, RAG, structured outputs, evals |

For workflows that affect money, legal obligations, employment, personal data, or customer records, the application needs appropriate access controls and human review. A model score alone should not authorize a consequential action.

## 9. How the concepts connect to the projects in this repository

The project sequence moves from small building blocks toward applications with more moving parts.

| Folder | Project | Main concepts |
|---|---|---|
| [01-chatbot](../01-chatbot/) | Streaming chatbot with Groq | LLM APIs, messages, roles, tokens, context, streaming, summarization |
| [02-classifier](../02-classifier/) | Text classification | Few-shot sentiment analysis, zero-shot classification, NLI |
| [03-embeddings](../03-embeddings/) | Text embeddings and semantic search | Embeddings, vector dimensions, cosine similarity, Top-K retrieval |
| [04-rag](../04-rag/) | Chat with PDFs using RAG | PDF ingestion, chunking, embeddings, vector search, grounded answers |
| [05-agent](../05-agent/) | Tool-using AI agent | Tool calling, LangChain, web search, custom Python tools |
| [06-structured-outputs](../06-structured-outputs/) | Reliable structured outputs | Pydantic, JSON Schema, validation |
| [07-memory](../07-memory/) | Persistent agent memory | State, threads, checkpointers, PostgreSQL |
| [08-middleware](../08-middleware/) | Agent middleware and context management | Middleware, summarization, context windows, guardrails |
| [09-langgraph](../09-langgraph/) | Stateful workflows with LangGraph | Nodes, edges, shared state, conditional routing, cycles |
| [10-multi-agent](../10-multi-agent/) | Multi-agent systems with a supervisor | Delegation, specialist agents, coordination, structured results |

Projects 01–03 contain the first hands-on examples. The remaining folders are the planned stages of the learning roadmap; their README files describe the intended work and will be updated as the implementations are added.

## 10. A practical way to work through the repository

I find it easier to understand a concept when I can change something and see what happens. For each project, try this routine:

1. Run the example as it is and save the output.
2. Change one input or setting. For example, add new candidate sentences to semantic search or change the labels in the classifier.
3. Write down what changed and what stayed the same.
4. Check edge cases. Try an empty input, an ambiguous question, a long document, or information that is missing from the source.
5. Add a few test cases so you can compare future changes.
6. Explain the code in your own words in the project README.

When a project works, that is a good moment to ask what would be needed before anyone relied on it: error handling, input validation, logging, evaluation, permissions, monitoring, and deployment.

## Further reading

These are useful places to continue after the examples in this repository:

- [The Illustrated Transformer — Jay Alammar](https://jalammar.github.io/illustrated-transformer/)
- [Hugging Face NLP Course](https://huggingface.co/learn/nlp-course/)
- [Sentence Transformers: Semantic Search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [Anthropic: Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Model Context Protocol: Architecture Overview](https://modelcontextprotocol.io/docs/learn/architecture)
- [OpenAI: Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [LangGraph Documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [Hugging Face: Quantization Overview](https://huggingface.co/docs/transformers/main/en/quantization/overview)

---

This guide will change as the projects grow. If you find a confusing explanation or a useful example to add, feel free to open an issue or suggest a change.
