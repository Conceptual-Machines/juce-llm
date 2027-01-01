#include <juce_agents/juce_agents.h>

#include <atomic>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

using namespace llm::agents;
using llm::CancellationToken;
using llm::Conversation;
using llm::Message;
using llm::ToolCall;

namespace {

//==============================================================================
int passed = 0;
int failed = 0;

void check(const juce::String& name, bool condition) {
    std::cout << "  " << name << " ... " << (condition ? "PASS" : "FAIL") << std::endl;
    ++(condition ? passed : failed);
}

void section(const juce::String& text) {
    std::cout << std::endl << text << std::endl;
}

//==============================================================================
juce::var object(std::initializer_list<std::pair<juce::Identifier, juce::var>> properties) {
    auto* value = new juce::DynamicObject();
    for (const auto& [name, property] : properties)
        value->setProperty(name, property);
    return value;
}

ToolCall call(juce::String id, juce::String name, juce::var arguments = object({})) {
    ToolCall result;
    result.id = std::move(id);
    result.name = std::move(name);
    result.arguments = std::move(arguments);
    return result;
}

Tool readTool(juce::String name) {
    return {.definition = {std::move(name), "read", object({})}};
}

Tool mutationTool(juce::String name) {
    return {.definition = {std::move(name), "write", object({})}, .access = ToolAccess::Mutation};
}

AgentDefinition agentWith(std::vector<Tool> tools, RunBudget budget = {}) {
    return {.id = "editor",
            .systemPrompt = "Use tools and finish.",
            .context = object({{"view", "outline"}}),
            .tools = std::move(tools),
            .budget = budget};
}

ModelReply says(juce::String text, std::size_t tokens = 0) {
    return {.text = std::move(text), .tokensUsed = tokens};
}

ModelReply calls(std::vector<ToolCall> toolCalls, std::size_t tokens = 0) {
    return {.toolCalls = std::move(toolCalls), .tokensUsed = tokens};
}

ToolOutcome succeeds(juce::var content, Revision revision = {}) {
    return {.result = std::move(content), .revision = revision};
}

ToolOutcome fails(juce::String code, juce::String message, Revision revision = {}) {
    return {.result = std::unexpected(ToolError{std::move(code), std::move(message), {}}),
            .revision = revision};
}

/** Answers step N with the Nth reply, and repeats the last one. */
class ScriptedModel final : public Model {
  public:
    using Step = std::function<ModelResult(const ModelRequest&)>;

    ScriptedModel(std::initializer_list<ModelReply> replies) {
        for (const auto& reply : replies)
            script_.push_back([reply](const ModelRequest&) { return reply; });
    }
    explicit ScriptedModel(Step everyStep) : script_{std::move(everyStep)} {}

    ModelResult generate(const ModelRequest& request, const CancellationToken&) override {
        requests.push_back(request);
        return script_[std::min(requests.size(), script_.size()) - 1](request);
    }

    std::vector<ModelRequest> requests;

  private:
    std::vector<Step> script_;
};

class ScriptedTools final : public ToolExecutor {
  public:
    using Handler = std::function<ToolOutcome(const ToolCallRequest&)>;

    explicit ScriptedTools(Handler handler = {}) : handler_(std::move(handler)) {}

    ToolOutcome execute(const ToolCallRequest& request, const CancellationToken&) override {
        requests.push_back(request);
        return handler_ ? handler_(request) : succeeds("ok");
    }

    std::vector<ToolCallRequest> requests;

  private:
    Handler handler_;
};

/** Bumps the revision with every call, as a tool that edits a document does. */
ToolOutcome bumpsRevision(const ToolCallRequest& request) {
    return succeeds("ok", request.revision.value_or(0) + 1);
}

juce::String errorCode(const CallTrace& trace) {
    return trace.outcome.result ? juce::String() : trace.outcome.result.error().code;
}

/** Providers reject a history in which a tool call has no result. */
bool everyCallIsAnswered(const Conversation& conversation) {
    std::vector<juce::String> open;
    for (const auto& message : conversation.messages) {
        if (message.role != "tool" && !open.empty())
            return false;
        for (const auto& toolCall : message.toolCalls)
            open.push_back(toolCall.id);
        for (const auto& result : message.toolResults)
            std::erase(open, result.callId);
    }
    return open.empty();
}

/** The checks that hold for every run that stops short. */
void checkStopped(const RunResult& result, TerminalReason reason) {
    check(juce::String("stops with ") + toString(reason), result.reason == reason);
    check("says why", result.detail.isNotEmpty() && result.finalText.isEmpty());
    check("leaves a conversation that can go on", everyCallIsAnswered(result.conversation));
}

//==============================================================================
void testMultiStepTask() {
    section("A multi-step task with two tools");

    ScriptedModel model{calls({call("c1", "item.create", object({{"name", "Bass"}}))}, 12),
                        calls({call("c2", "note.create", object({{"itemId", 42}}))}, 9),
                        says("Created an item and a note.", 5)};
    ScriptedTools tools([](const ToolCallRequest& request) {
        return request.call.name == "item.create" ? succeeds(object({{"itemId", 42}}), 11)
                                                  : succeeds(object({{"noteId", 99}}), 12);
    });

    const auto result =
        AgentRuntime(model, tools)
            .run(agentWith({mutationTool("item.create"), mutationTool("note.create")}),
                 {.userMessage = "Create an item with a note.",
                  .revision = 10,
                  .permissions = {.principal = "console", .scopes = {"write"}}});

    check("completes", result.completed() && result.detail.isEmpty());
    check("returns the final text", result.finalText == "Created an item and a note.");
    check("counts steps, mutations and tokens",
          result.steps == 3 && result.mutations == 2 && result.tokensUsed == 26);
    check(
        "passes each tool result to the next step",
        static_cast<int>(
            model.requests[1].conversation.messages.back().toolResults.front().content["itemId"]) ==
            42);
    check("passes the newest revision on",
          tools.requests[0].revision == 10 && tools.requests[1].revision == 11 &&
              model.requests[2].revision == 12 && result.revision == 12);
    check("passes the permissions on", tools.requests[0].permissions.principal == "console" &&
                                           tools.requests[0].permissions.scopes.size() == 1);
    check("passes the context on", model.requests[0].context["view"].toString() == "outline");
    check("traces each step", result.trace.size() == 3 && result.trace[0].revisionBefore == 10 &&
                                  result.trace[0].revisionAfter == 11 &&
                                  result.trace[1].revisionAfter == 12);
    check("keeps the whole conversation",
          result.conversation.messages.size() == 6 && everyCallIsAnswered(result.conversation));
}

void testSequentialBatch() {
    section("Several calls in one step");

    ScriptedModel model{calls({call("c1", "item.mute", object({{"id", 1}})),
                               call("c2", "item.mute", object({{"id", 2}}))}),
                        says("Muted both.")};
    ScriptedTools tools(bumpsRevision);
    const auto result = AgentRuntime(model, tools)
                            .run(agentWith({mutationTool("item.mute")}),
                                 {.userMessage = "Mute both.", .revision = 20});

    check("runs them in order, each at a fresh revision",
          result.completed() && tools.requests.size() == 2 && tools.requests[0].revision == 20 &&
              tools.requests[1].revision == 21 && result.revision == 22);
    check("returns the results in one turn",
          model.requests[1].conversation.messages.back().toolResults.size() == 2);
}

//==============================================================================
/** Runs one refused or failed call, which the model then answers. */
void checkGoesBackToModel(const juce::String& what, const juce::String& code, ToolCall toolCall,
                          const AgentDefinition& agent, ScriptedTools& tools, Hooks hooks = {}) {
    ScriptedModel model{calls({std::move(toolCall)}), says("Could not do it.")};
    const auto result =
        AgentRuntime(model, tools, std::move(hooks)).run(agent, {.userMessage = "Do it."});

    const auto& toolResult = model.requests[1].conversation.messages.back().toolResults.front();
    check(what + " goes back to the model as " + code,
          result.completed() && result.steps == 2 && errorCode(result.trace[0].calls[0]) == code &&
              toolResult.isError && toolResult.content.toString().startsWith(code + ": "));
}

void testRefusedAndFailedCalls() {
    section("Calls that are refused or fail");

    const auto agent = agentWith({mutationTool("item.delete")});
    const auto deletion = call("c1", "item.delete", object({{"id", 7}}));

    ScriptedTools unused;
    checkGoesBackToModel("a refused approval", "approval_denied", deletion, agent, unused,
                         {.approve = [](const ApprovalRequest& request) {
                             check("the approval hook sees the call",
                                   request.tool.definition.name == "item.delete" &&
                                       request.call.id == "c1");
                             return ApprovalDecision{.approved = false, .reason = "Ask first"};
                         }});
    checkGoesBackToModel("a failed approval hook", "approval_error", deletion, agent, unused,
                         {.approve = [](const ApprovalRequest&) -> ApprovalDecision {
                             throw std::runtime_error("approval unavailable");
                         }});
    checkGoesBackToModel("a tool the agent does not have", "tool_not_allowed",
                         call("c1", "project.delete"), agent, unused);
    checkGoesBackToModel("a call without an id", "invalid_tool_call", call({}, "item.delete"),
                         agent, unused);
    check("none of them reaches the executor", unused.requests.empty());

    ScriptedTools failing([](const ToolCallRequest&) { return fails("not_found", "No item 7"); });
    checkGoesBackToModel("a failed tool", "not_found", deletion, agent, failing);

    ScriptedTools throwing(
        [](const ToolCallRequest&) -> ToolOutcome { throw std::runtime_error("lost"); });
    checkGoesBackToModel("a tool that throws", "execution_error", deletion, agent, throwing);
}

void testMalformedArguments() {
    section("Malformed arguments");

    auto malformed = call("c1", "item.get", {});
    malformed.rawArguments = "{\"id\":";
    malformed.error = "Malformed tool arguments: {\"id\":";
    ScriptedTools tools;
    checkGoesBackToModel("a call cut short", "invalid_arguments", malformed,
                         agentWith({readTool("item.get")}), tools);

    ScriptedModel model{calls({malformed}), says("Done.")};
    const auto result =
        AgentRuntime(model, tools).run(agentWith({readTool("item.get")}), {.userMessage = "Go."});
    const auto& recorded = result.conversation.messages[1].toolCalls[0];
    check("the history keeps the call with arguments a provider accepts",
          recorded.rawArguments == "{}" && recorded.arguments.isObject());
}

void testRepair() {
    section("A model that corrects its calls");

    ScriptedModel model{calls({call("c1", "item.get", object({{"id", 999}}))}),
                        calls({call("c1", "item.get", object({{"id", 2}}))}),
                        calls({call("c2", "item.get", object({{"id", 7}}))}), says("Found it.")};
    ScriptedTools tools([](const ToolCallRequest& request) {
        return static_cast<int>(request.call.arguments["id"]) == 999
                   ? fails("not_found", "No such item", 3)
                   : succeeds("item", 3);
    });
    const auto result =
        AgentRuntime(model, tools)
            .run(agentWith({readTool("item.get")}), {.userMessage = "Find it.", .revision = 3});
    check("completes after a failed call and a reused id",
          result.completed() && result.steps == 4 && tools.requests.size() == 2);
    check("a reused id is an error",
          errorCode(result.trace[1].calls[0]) == "duplicate_tool_call_id");
}

void testRevisions() {
    section("Revisions");

    ScriptedModel model{calls({call("c1", "item.get")}), says("Done.")};
    ScriptedTools older([](const ToolCallRequest&) { return succeeds("x", 4); });
    const auto regressed =
        AgentRuntime(model, older)
            .run(agentWith({readTool("item.get")}), {.userMessage = "Go.", .revision = 5});
    check("an older revision is an error",
          errorCode(regressed.trace[0].calls[0]) == "revision_regressed" &&
              regressed.revision == 5);

    int step = 0;
    ScriptedModel readsAndWrites([&step](const ModelRequest&) -> ModelResult {
        ++step;
        if (step == 7)
            return says("Done.");
        return calls({call(juce::String(step), step % 2 == 0 ? "item.add" : "items.list")});
    });
    ScriptedTools tools;
    const auto result = AgentRuntime(readsAndWrites, tools)
                            .run(agentWith({readTool("items.list"), mutationTool("item.add")}),
                                 {.userMessage = "Add three."});
    check("without revisions, reading again after a change is not a repeated call",
          result.completed() && !result.revision);
}

//==============================================================================
void testBudgets() {
    section("Limits");

    int step = 0;
    const auto newCallEachStep = [&step](const ModelRequest&) -> ModelResult {
        ++step;
        return calls({call("c" + juce::String(step), "item.create", object({{"n", step}}))}, 10);
    };
    const auto run = [&](RunBudget budget, ScriptedTools& tools) {
        ScriptedModel model(newCallEachStep);
        return AgentRuntime(model, tools)
            .run(agentWith({mutationTool("item.create")}, budget), {.userMessage = "Create."});
    };

    ScriptedTools stepTools;
    checkStopped(run({.maxSteps = 2}, stepTools), TerminalReason::StepLimit);
    check("runs the steps it had", stepTools.requests.size() == 2);

    ScriptedTools mutationTools;
    const auto mutations = run({.maxMutations = 1}, mutationTools);
    checkStopped(mutations, TerminalReason::MutationLimit);
    check("the call over the limit does not run",
          mutationTools.requests.size() == 1 && mutations.mutations == 1 &&
              errorCode(mutations.trace.back().calls[0]) == "mutation_limit");

    ScriptedTools tokenTools;
    checkStopped(run({.maxTokens = 15}, tokenTools), TerminalReason::TokenLimit);

    ScriptedModel lateAnswer{says("Done", 11)};
    checkStopped(AgentRuntime(lateAnswer, tokenTools)
                     .run(agentWith({}, {.maxTokens = 10}), {.userMessage = "Go."}),
                 TerminalReason::TokenLimit);
}

void testRepeatedCalls() {
    section("A model that repeats a failing call");

    int step = 0;
    ScriptedModel model([&step](const ModelRequest&) -> ModelResult {
        return calls({call("retry-" + juce::String(++step), "item.get", object({{"id", 404}}))});
    });
    ScriptedTools tools([](const ToolCallRequest&) { return fails("not_found", "Missing", 8); });
    const auto result =
        AgentRuntime(model, tools)
            .run(agentWith({readTool("item.get")}), {.userMessage = "Find it.", .revision = 8});
    checkStopped(result, TerminalReason::RepeatedToolCall);
    check("stops at the third one", result.steps == 3 && tools.requests.size() == 2);
}

void testWallTime() {
    section("The time limit");

    auto now = Clock::time_point{};
    const Hooks hooks{.now = [&now] { return now; }};
    const RunBudget oneSecond{.maxWallTime = std::chrono::seconds(1)};

    ScriptedTools slow([&now](const ToolCallRequest& request) {
        now += std::chrono::seconds(2);
        return bumpsRevision(request);
    });
    ScriptedModel batch{calls({call("c1", "item.mute", object({{"id", 1}})),
                               call("c2", "item.mute", object({{"id", 2}}))})};
    const auto midBatch = AgentRuntime(batch, slow, hooks)
                              .run(agentWith({mutationTool("item.mute")}, oneSecond),
                                   {.userMessage = "Mute both.", .revision = 5});
    checkStopped(midBatch, TerminalReason::TimeLimit);
    check("the finished call keeps its result, and the other says why it has none",
          slow.requests.size() == 1 && midBatch.revision == 6 &&
              midBatch.trace[0].calls[0].outcome.result.has_value() &&
              errorCode(midBatch.trace[0].calls[1]) == "time_limit");

    ScriptedModel slowModel([&now](const ModelRequest&) -> ModelResult {
        now += std::chrono::seconds(2);
        return says("Too late");
    });
    checkStopped(
        AgentRuntime(slowModel, slow, hooks).run(agentWith({}, oneSecond), {.userMessage = "Go."}),
        TerminalReason::TimeLimit);
}

void testCancellation() {
    section("Cancelling");

    std::atomic<bool> cancelled = true;
    const CancellationToken token([&cancelled] { return cancelled.load(); });
    ScriptedTools tools;

    ScriptedModel unused{says("Too late")};
    const auto before =
        AgentRuntime(unused, tools).run(agentWith({}), {.userMessage = "Go."}, token);
    checkStopped(before, TerminalReason::Cancelled);
    check("before the first step, nothing is sent", unused.requests.empty() && before.steps == 0);

    cancelled = false;
    ScriptedModel model([&cancelled](const ModelRequest&) -> ModelResult {
        cancelled = true;
        return says("Too late");
    });
    checkStopped(AgentRuntime(model, tools).run(agentWith({}), {.userMessage = "Go."}, token),
                 TerminalReason::Cancelled);

    cancelled = false;
    ScriptedModel batch{calls({call("c1", "item.delete", object({{"id", 1}})),
                               call("c2", "item.delete", object({{"id", 2}}))})};
    const Hooks cancelsWhenAsked{.approve = [&cancelled](const ApprovalRequest&) {
        cancelled = true;
        return ApprovalDecision{};
    }};
    const auto atApproval =
        AgentRuntime(batch, tools, cancelsWhenAsked)
            .run(agentWith({mutationTool("item.delete")}), {.userMessage = "Delete both."}, token);
    checkStopped(atApproval, TerminalReason::Cancelled);
    check("from the approval, no call runs",
          tools.requests.empty() && atApproval.mutations == 0 &&
              errorCode(atApproval.trace[0].calls[0]) == "cancelled" &&
              errorCode(atApproval.trace[0].calls[1]) == "cancelled");

    cancelled = false;
    ScriptedModel next{says("Hello again.")};
    const auto resumed =
        AgentRuntime(next, tools)
            .run(agentWith({}),
                 {.userMessage = "Never mind.", .conversation = atApproval.conversation}, token);
    check("the conversation goes on in a new run",
          resumed.completed() && next.requests[0].conversation.messages.size() == 4);
}

void testParallelMutations() {
    section("Parallel calls");

    auto reply = calls({call("c1", "item.mute"), call("c2", "item.get")});
    reply.execution = ModelReply::Execution::Parallel;
    ScriptedModel model{reply};
    ScriptedTools tools;
    const auto result = AgentRuntime(model, tools)
                            .run(agentWith({mutationTool("item.mute"), readTool("item.get")}),
                                 {.userMessage = "Mute and look."});
    checkStopped(result, TerminalReason::UnsafeParallelMutation);
    check("none of the batch runs", tools.requests.empty() && result.trace[0].calls.size() == 2);

    auto reads = calls({call("c1", "item.get", object({{"id", 1}})), call("c2", "item.get")});
    reads.execution = ModelReply::Execution::Parallel;
    ScriptedModel reader{reads, says("Done.")};
    check("reads are allowed", AgentRuntime(reader, tools)
                                   .run(agentWith({readTool("item.get")}), {.userMessage = "Look."})
                                   .completed());
}

void testModelFailures() {
    section("A model that fails");

    ScriptedTools tools;
    const auto run = [&tools](ScriptedModel::Step step) {
        ScriptedModel model(std::move(step));
        return AgentRuntime(model, tools).run(agentWith({}), {.userMessage = "Go."});
    };
    const auto refused =
        run([](const ModelRequest&) -> ModelResult { return std::unexpected("HTTP 429"); });
    checkStopped(refused, TerminalReason::ModelError);
    check("keeps the model's error", refused.detail == "HTTP 429");

    checkStopped(
        run([](const ModelRequest&) -> ModelResult { throw std::runtime_error("no network"); }),
        TerminalReason::ModelError);

    const auto empty = run([](const ModelRequest&) -> ModelResult { return ModelReply{}; });
    checkStopped(empty, TerminalReason::InvalidModelResponse);
    check("an empty reply stays out of the conversation", empty.conversation.messages.size() == 1);
}

//==============================================================================
void testOpeningHook() {
    section("The opening hook");

    const auto agent = agentWith({readTool("item.get"), mutationTool("item.mute")});
    const auto opensWith = [](Opening opening) {
        return Hooks{.open = [opening](const AgentDefinition& definition, const RunInput& input,
                                       const CancellationToken&) {
            check("sees the agent and the request",
                  definition.tools.size() == 2 && input.userMessage == "Mute it.");
            return opening;
        }};
    };
    const auto planned = RunPlan{.calls = {call("plan-1", "item.mute")}, .reply = "OK"};

    ScriptedTools tools(bumpsRevision);
    ScriptedModel model{says("Done by the model.")};

    const auto direct = AgentRuntime(model, tools, opensWith(planned))
                            .run(agent, {.userMessage = "Mute it.", .revision = 22});
    check("a plan that works needs no model", direct.completed() && direct.finalText == "OK" &&
                                                  model.requests.empty() && direct.steps == 1 &&
                                                  direct.mutations == 1 && direct.revision == 23 &&
                                                  direct.trace[0].planned);

    auto denied = opensWith(planned);
    denied.approve = [](const ApprovalRequest&) { return ApprovalDecision{.approved = false}; };
    Conversation chained;
    chained.lastResponseId = "resp-1";
    const auto fallback = AgentRuntime(model, tools, denied)
                              .run(agent, {.userMessage = "Mute it.", .conversation = chained});
    check("a plan goes through approval, and the model takes over when it fails",
          fallback.completed() && fallback.finalText == "Done by the model." &&
              fallback.steps == 2 && fallback.mutations == 0 &&
              errorCode(fallback.trace[0].calls[0]) == "approval_denied");
    check("the provider then gets the history, since it never saw the plan",
          model.requests.back().conversation.lastResponseId.isEmpty());

    const auto narrowed = AgentRuntime(model, tools, opensWith(OfferOnly{{"item.mute", "other"}}))
                              .run(agent, {.userMessage = "Mute it."});
    check("the model can be offered fewer tools",
          narrowed.completed() && model.requests.back().tools.size() == 1 &&
              model.requests.back().tools[0].definition.name == "item.mute");

    for (const auto& opening :
         {Opening{AskModel{}}, Opening{OfferOnly{{"other"}}}, Opening{RunPlan{}}}) {
        const auto result =
            AgentRuntime(model, tools, opensWith(opening)).run(agent, {.userMessage = "Mute it."});
        check("otherwise the run starts with the model and every tool",
              result.completed() && result.steps == 1 && model.requests.back().tools.size() == 2);
    }

    const Hooks broken{
        .open = [](const AgentDefinition&, const RunInput&, const CancellationToken&) -> Opening {
            throw std::runtime_error("no local model");
        }};
    check("a hook that throws does not end the run",
          AgentRuntime(model, tools, broken).run(agent, {.userMessage = "Mute it."}).completed());
}

void testErrorDescriptions() {
    section("Error descriptions");

    juce::Array<juce::var> issues;
    for (int i = 0; i < 7; ++i)
        issues.add(object({{"path", "a" + juce::String(i)}, {"message", "bad"}}));
    const auto text = describe({"invalid", "Wrong arguments", issues});
    check("names the first five problems", text.startsWith("invalid: Wrong arguments\na0: bad") &&
                                               text.contains("a4: bad") &&
                                               !text.contains("a5: bad"));
    check("counts the rest", text.endsWith("(2 more)"));
    check("has reasons in snake_case",
          std::string_view(toString(TerminalReason::Completed)) == "completed");
}

//==============================================================================
/** Records the request it gets and answers with a scripted response. */
class CapturingClient final : public llm::LLMClient {
  public:
    CapturingClient() : LLMClient(llm::ProviderConfig{}) {}

    mutable llm::Request request;
    llm::Response response;
    std::vector<llm::StreamDelta> deltas;

    llm::Response sendRequest(const llm::Request& sent) const override {
        request = sent;
        return response;
    }
    llm::Response sendStreamingRequestDetailed(const llm::Request& sent,
                                               llm::StreamDeltaCallback onDelta) const override {
        request = sent;
        for (const auto& delta : deltas)
            if (!onDelta(delta))
                return {};
        return response;
    }
    juce::String getName() const override {
        return "capturing";
    }
    juce::String buildRequestBody(const llm::Request&) const override {
        return {};
    }
    juce::String getEndpointUrl() const override {
        return {};
    }
    juce::StringPairArray getHeaders() const override {
        return {};
    }
    llm::Response parseResponseBody(const juce::String&) const override {
        return {};
    }
};

void testLlmToolModel() {
    section("LlmToolModel");

    CapturingClient client;
    client.response.success = true;
    client.response.text = "done";
    client.response.id = "resp-2";
    client.response.totalTokens = 321;
    client.response.toolCalls = {call("c9", "items_list")};

    Message assistant("assistant", "checking");
    assistant.toolCalls = {call("c1", "items.list")};
    ModelRequest request{.systemPrompt = "Be brief.",
                         .context = object({{"view", "outline"}}),
                         .tools = {readTool("items.list"), mutationTool("items_list")}};
    request.conversation.messages = {{"user", "hi"}, assistant};
    request.conversation.addToolResult({"c1", "items.list", object({{"ok", true}})});
    request.conversation.messages.push_back({"user", "and now?"});
    request.conversation.lastResponseId = "resp-1";

    LlmToolModel model(client);
    const auto reply = model.generate(request, {});
    const auto& sent = client.request;
    check("adds the context to the system prompt",
          sent.systemPrompt.startsWith("Be brief.\n\n[Context]\n") &&
              sent.systemPrompt.contains("outline"));
    check("sends names that providers accept, each its own",
          sent.tools[0].name == "items_list" && sent.tools[1].name == "items_list_2" &&
              sent.messages[1].toolCalls[0].name == "items_list" &&
              sent.messages[2].toolResults[0].name == "items_list");
    check("marks the tools that only read",
          static_cast<bool>(sent.tools[0].annotations["readOnlyHint"]) &&
              !static_cast<bool>(sent.tools[1].annotations["readOnlyHint"]));
    check("sends the last user turn as the message",
          sent.userMessage == "and now?" && sent.messages.size() == 3);
    check("chains the response",
          sent.previousResponseId == "resp-1" && reply->responseId == "resp-2");
    check("maps the reply", reply && reply->text == "done" && reply->tokensUsed == 321 &&
                                reply->toolCalls[0].name == "items.list");

    client.response.success = false;
    client.response.error = "HTTP 500";
    check("maps an error", model.generate(request, {}).error() == "HTTP 500");
}

void testLlmToolModelStreaming() {
    section("LlmToolModel, streaming");

    using enum llm::StreamDeltaType;
    CapturingClient client;
    client.response.success = true;
    client.response.text = "Analysing.";
    client.deltas = {{.type = Thinking, .text = "Find it first."},
                     {.type = Text, .text = "Analys"},
                     {.type = ToolCallStart, .toolName = "items_analyse"},
                     {.type = ToolCallArguments, .argumentsDelta = "{\"id"},
                     {.type = ToolCallArguments, .argumentsDelta = "\":1}"},
                     {.type = ResponseInfo, .totalTokens = 5},
                     {.type = Text, .text = "ing."}};

    juce::String text, thinking, toolName, arguments;
    LlmToolModel model(client, {.onText =
                                    [&](const juce::String& piece) {
                                        text << piece;
                                        return true;
                                    },
                                .onThinking = [&](const auto& piece) { thinking << piece; },
                                .onToolCall = [&](const auto& name) { toolName = name; },
                                .onToolArguments = [&](const auto& piece) { arguments << piece; }});
    const ModelRequest request{.tools = {readTool("items.analyse")}};
    const auto reply = model.generate(request, {});
    check("streams the text", text == "Analysing." && reply->text == "Analysing.");
    check("streams the thinking", thinking == "Find it first.");
    check("streams each tool call", toolName == "items.analyse" && arguments == "{\"id\":1}");

    LlmToolModel stopsAtOnce(client, {.onText = [](const juce::String&) { return false; }});
    check("a text handler can stop the request", !stopsAtOnce.generate(request, {}));
}

//==============================================================================
/** Accepts connections and answers each with `response`, then leaves it open. */
class SilentServer {
  public:
    explicit SilentServer(juce::String response) : response_(std::move(response)) {
        listener_.createListener(0, "127.0.0.1");
        thread_ = std::thread([this] {
            while (auto* connection = listener_.waitForNextConnection()) {
                connection->write(response_.toRawUTF8(),
                                  static_cast<int>(response_.getNumBytesAsUTF8()));
                connections_.add(connection);
            }
        });
    }

    ~SilentServer() {
        listener_.close();
        thread_.join();
    }

    juce::String url() const {
        return "http://127.0.0.1:" + juce::String(listener_.getBoundPort());
    }

  private:
    juce::String response_;
    juce::StreamingSocket listener_;
    juce::OwnedArray<juce::StreamingSocket> connections_;
    std::thread thread_;
};

/** Runs against a provider that never finishes its answer, and expects to be out quickly. */
void checkInterrupted(const juce::String& what, const SilentServer& server, StreamHandlers handlers,
                      TerminalReason reason) {
    llm::ProviderConfig config;
    config.provider = llm::Provider::OpenAIChat;
    config.baseUrl = server.url();
    config.model = "silent";
    const auto client = llm::LLMClientFactory::create(config);
    LlmToolModel model(*client, std::move(handlers));
    ScriptedTools tools;

    const auto start = Clock::now();
    const auto elapsed = [start] { return Clock::now() - start; };
    const bool cancels = reason == TerminalReason::Cancelled;
    const CancellationToken token(
        [&] { return cancels && elapsed() > std::chrono::milliseconds(200); });
    const RunBudget budget{.maxWallTime = std::chrono::milliseconds(cancels ? 60'000 : 200)};
    const auto result =
        AgentRuntime(model, tools).run(agentWith({}, budget), {.userMessage = "Hi."}, token);
    check(what, result.reason == reason && elapsed() < std::chrono::seconds(5));
}

void testRequestInFlight() {
    section("A request in flight");

    const SilentServer silent{{}};
    const SilentServer stalled{"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
                               "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n"};
    const StreamHandlers streaming{.onText = [](const juce::String&) { return true; }};

    checkInterrupted("a cancel ends it before the answer", silent, {}, TerminalReason::Cancelled);
    checkInterrupted("a cancel ends it in the middle of a stream", stalled, streaming,
                     TerminalReason::Cancelled);
    checkInterrupted("the time limit ends it too", silent, streaming, TerminalReason::TimeLimit);
}

}  // namespace

//==============================================================================
int main() {
    testMultiStepTask();
    testSequentialBatch();
    testRefusedAndFailedCalls();
    testMalformedArguments();
    testRepair();
    testRevisions();
    testBudgets();
    testRepeatedCalls();
    testWallTime();
    testCancellation();
    testParallelMutations();
    testModelFailures();
    testOpeningHook();
    testErrorDescriptions();
    testLlmToolModel();
    testLlmToolModelStreaming();
    testRequestInFlight();

    std::cout << std::endl << passed << " passed, " << failed << " failed" << std::endl;
    return failed > 0 ? 1 : 0;
}
