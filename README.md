# juce-llm

[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/Conceptual-Machines/juce-llm/main.svg)](https://results.pre-commit.ci/latest/github/Conceptual-Machines/juce-llm/main)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A JUCE module for LLM API integration. Provides a unified interface for text generation,
structured output, and executable tool calls across multiple providers, using JUCE's native HTTP
and JSON — zero external dependencies.

## Providers

| Implementation | Providers | Notes |
|---|---|---|
| **OpenAI Chat Completions** | OpenAI, DeepSeek, OpenRouter, local llama-server, Ollama, LM Studio | Any OpenAI-compatible endpoint |
| **OpenAI Responses API** | GPT-5+ | Reasoning models, `reasoning.effort` support |
| **Anthropic Messages** | Claude models | |
| **Gemini native** | Gemini models | `generateContent` endpoint |

## Models

`llm::modelCatalog()` lists the hosted models the library knows (Anthropic,
OpenAI, Google, DeepSeek), each with its wire API, tier and temperature gate.
`llm::makeConfig` turns an entry into a ready `ProviderConfig`:

```cpp
auto& model = llm::defaultModel (llm::Vendor::Anthropic);            // Claude Sonnet 5.6
auto client = llm::LLMClientFactory::create (llm::makeConfig (model, apiKey));

for (auto& m : llm::modelsFor (llm::Vendor::OpenAI))                 // current models only
    picker.addItem (m.label, ...);
```

| Vendor | Current models |
|---|---|
| Anthropic | `claude-fable-5-2`, `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5` |
| OpenAI | `gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna` |
| Google | `gemini-4-argon`, `gemini-3.8-flash`, `gemini-3.5-flash-lite` |
| DeepSeek | `deepseek-v4-pro`, `deepseek-v4-flash` |

Superseded models stay in the catalog flagged `legacy`. OpenRouter and local
servers take free-text ids: build their `ProviderConfig` by hand.

## Usage

```cpp
#include <juce_llm/juce_llm.h>

// Create a client
llm::ProviderConfig config;
config.provider = llm::Provider::OpenAIChat;
config.baseUrl = "https://openrouter.ai/api/v1";
config.apiKey = "sk-or-...";
config.model = "meta-llama/llama-3.3-70b-instruct";

auto client = llm::LLMClientFactory::create (config);

// Send a request (synchronous — call from any thread)
llm::Request request;
request.systemPrompt = "You are a helpful assistant.";
request.userMessage = "Hello!";

auto response = client->sendRequest (request);

if (response.success)
    DBG (response.text);
else
    DBG ("Error: " + response.error);
```

### Structured output

Use `Schema` to get JSON responses matching a defined structure:

```cpp
llm::Request request;
request.systemPrompt = "Extract chord info from the user's request.";
request.userMessage = "Give me a jazz progression in Bb";
request.schema = llm::Schema::object ({
    { "chords", llm::Schema::array (llm::Schema::string()) },
    { "key",    llm::Schema::string() },
    { "tempo",  llm::Schema::number() }
});

auto response = client->sendRequest (request);
auto json = juce::JSON::parse (response.text);

auto key = json["key"].toString();        // "Bb"
auto chords = json["chords"].getArray();  // ["Bbmaj7", "Eb7", ...]
```

### Executable tools

The same definition works with OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and
Gemini:

```cpp
llm::Request request;
request.userMessage = "What is the weather in London?";
request.tools = {{
    "get_weather",
    "Get the current weather for a city",
    llm::Schema::object ({{ "city", llm::Schema::string() }})
}};

auto response = client->sendRequest (request);
for (const auto& call : response.toolCalls)
{
    if (! call.isValid())
        continue; // call.error contains malformed-argument details

    llm::ToolResult result;
    result.callId = call.id;
    result.name = call.name;
    result.content = getWeather (call.arguments["city"].toString());
    conversation.addToolResult (std::move (result));
}

request.userMessage = {};
response = client->continueConversation (conversation, request);
```

To run such rounds until the work is done, see [Agents](#agents).

Assistant calls and tool results survive `Conversation::toVar()` / `fromVar()`. For streaming agent
loops, use `sendStreamingRequestDetailed()` to receive `StreamDelta` events; the returned
`Response` contains assembled calls even when argument JSON arrived in fragments or calls were
interleaved.

`Request::grammar` remains a constrained-output mechanism. OpenAI Responses maps it to a custom
grammar tool internally, but it is returned as response text and never as an executable
`ToolCall`.

### Cancelling a request

A request blocks its thread. To stop one from elsewhere, give it a token. The check runs on another
thread, and the response fails with the error `Cancelled`:

```cpp
request.cancellation = llm::CancellationToken ([&] { return stopPressed.load(); });
```

### Data interface

For custom HTTP transport, use the data interface directly:

```cpp
auto client = llm::LLMClientFactory::create (config);

auto body    = client->buildRequestBody (request);   // JSON string
auto url     = client->getEndpointUrl();              // URL string
auto headers = client->getHeaders();                  // StringPairArray

// ... your HTTP transport ...

auto response = client->parseResponseBody (jsonResponseString);
```

## Agents

`juce_agents` is a second module in this repository: a bounded agent loop on top of `juce_llm`. You
give it a model, tools and a budget. It calls the model, runs the tool calls, returns the results,
and stops when the model answers or a limit is reached. Apps that only want model calls don't link
it.

```cpp
#include <juce_agents/juce_agents.h>

using namespace llm::agents;

// Runs the calls. Arguments come from the model, so check them here.
class TodoTools : public ToolExecutor
{
public:
    ToolOutcome execute (const ToolCallRequest& request, const llm::CancellationToken&) override
    {
        if (request.call.name == "todo.list")
            return { .result = juce::var (todos.joinIntoString ("\n")) };

        const auto text = request.call.arguments["text"].toString();
        if (text.isEmpty())
            return { .result = std::unexpected (ToolError { "invalid_text", "The text is empty", {} }) };

        todos.add (text);
        return { .result = "Added" };
    }

    juce::StringArray todos;
};

juce::String planTheParty (const llm::LLMClient& client, std::atomic<bool>& stopPressed)
{
    const AgentDefinition agent {
        .id = "todo",
        .systemPrompt = "Act by calling tools. When the work is done, reply with a short summary.",
        .tools = {
            { .definition = { "todo.list", "List the todos", llm::Schema::object ({}) } },
            { .definition = { "todo.add", "Add a todo",
                              llm::Schema::object ({ { "text", llm::Schema::string() } }) },
              .access = ToolAccess::Mutation },
        },
        .budget = { .maxSteps = 6, .maxMutations = 10 },
    };

    TodoTools tools;
    LlmToolModel model (client, { .onText = [] (const juce::String& text) { DBG (text); return true; } });
    AgentRuntime runtime (model, tools, {
        .approve = [] (const ApprovalRequest& request) -> ApprovalDecision {
            return { .approved = request.call.name == "todo.add", .reason = "Only todos" };
        },
    });

    // Blocks until the run ends, so call it from a background thread.
    const auto result = runtime.run (agent, { .userMessage = "Plan a party" },
                                     llm::CancellationToken ([&] { return stopPressed.load(); }));

    return result.completed() ? result.finalText
                              : "Stopped: " + result.detail;
}
```

- **Every run ends with a reason.** `result.reason` tells a finished run from a cancel, a model
  error, and each limit: steps, tokens, mutations, wall time and repeated calls. `result.trace` has
  every step with its calls and their outcomes.
- **Errors go back to the model.** A tool that fails, a refused approval and a call the agent may not
  make become error results, which the model can correct or explain. They don't end the run.
- **Cancelling reaches the request.** A cancel and the time limit also end a model request in
  flight, within about a second.
- **The conversation stays valid.** After any ending, pass `result.conversation` to the next run to
  go on from there.
- **Revisions are optional.** If your document has a version number, return it as
  `ToolOutcome::revision`. The loop passes the newest one to each call, and uses it to tell a
  repeated call from one made after a change.
- **`Hooks::open`** chooses how a run starts. A small local model can make the calls for a common
  request without asking the large one (`RunPlan`), or offer it fewer tools (`OfferOnly`).

## Local llama-server

```cpp
llm::ProviderConfig config;
config.provider = llm::Provider::OpenAIChat;
config.baseUrl = "http://127.0.0.1:8080/v1";
config.model = "local";
config.grammar = myGBNFGrammar;  // Optional GBNF constraint

auto client = llm::LLMClientFactory::create (config);
```

## Adding to your project

### CMake (recommended)

```cmake
add_subdirectory(path/to/juce-llm)
target_link_libraries(MyTarget PRIVATE juce_llm)      # model calls
target_link_libraries(MyTarget PRIVATE juce_agents)   # and the agent loop
```

### As a JUCE module

Add the `juce_llm` folder to your module search paths. The module depends only on `juce_core`.
`juce_agents` is the same, and depends on `juce_core` and `juce_llm`.

## Requirements

- C++20 for `juce_llm`, C++23 for `juce_agents` (GCC 13, Clang 18 with libc++, or later)
- JUCE 7+

## License

MIT
