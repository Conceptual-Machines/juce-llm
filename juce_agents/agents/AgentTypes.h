#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <variant>
#include <vector>

namespace llm::agents {

/** A version number of whatever the tools work on, such as a document. It only
    ever grows. Apps that have none leave it out everywhere. */
using Revision = std::optional<std::uint64_t>;

//==============================================================================
/** Mutations count against a budget and go through the approval hook. */
enum class ToolAccess { Read, Mutation };

struct Tool {
    ToolDefinition definition;
    ToolAccess access = ToolAccess::Read;
};

/** Why a tool call failed, as the model reads it. `details` may hold an array
    of {path, message} objects, one for each problem in the arguments. */
struct ToolError {
    juce::String code;
    juce::String message;
    juce::var details;
};

/** "code: message", then the first few problems from the details. */
juce::String describe(const ToolError& error);

/** What a tool call came to: content for the model, or an error it can act on. */
struct ToolOutcome {
    std::expected<juce::var, ToolError> result;
    Revision revision;  // after the call, whether it succeeded or not
};

//==============================================================================
struct RunBudget {
    std::size_t maxSteps = 8;
    std::size_t maxTokens = 32'000;
    std::size_t maxMutations = 8;
    std::size_t maxIdenticalCalls = 2;  // with nothing changed in between
    std::chrono::milliseconds maxWallTime = std::chrono::minutes(2);
};

struct AgentDefinition {
    juce::String id;
    juce::String systemPrompt;
    juce::var context;  // appended to the system prompt as JSON
    std::vector<Tool> tools;
    RunBudget budget;
};

/** Who the run acts for. The loop only hands it to the executor and the hooks. */
struct Permissions {
    juce::String principal;
    std::vector<juce::String> scopes;
};

struct RunInput {
    juce::String userMessage;
    Conversation conversation;  // earlier turns, such as a previous RunResult's
    Revision revision;
    Permissions permissions;
};

//==============================================================================
struct ModelRequest {
    juce::String agentId;
    juce::String systemPrompt;
    juce::var context;
    std::vector<Tool> tools;
    Conversation conversation;
    Revision revision;
    std::size_t remainingSteps = 0;
    std::size_t remainingTokens = 0;
    std::size_t remainingMutations = 0;
};

struct ModelReply {
    /** Parallel marks calls the provider wants run at the same time. The loop
        runs them in order, and refuses such a batch if it holds a mutation. */
    enum class Execution { Sequential, Parallel };

    juce::String text;
    std::vector<ToolCall> toolCalls;
    juce::String responseId;
    std::size_t tokensUsed = 0;
    Execution execution = Execution::Sequential;
};

/** The model's reply, or why there is none. */
using ModelResult = std::expected<ModelReply, juce::String>;

class Model {
  public:
    virtual ~Model() = default;

    /** `cancellation` also asks to stop when the run is out of time. */
    virtual ModelResult generate(const ModelRequest& request,
                                 const CancellationToken& cancellation) = 0;
};

//==============================================================================
struct ToolCallRequest {
    ToolCall call;
    Revision revision;  // the last one the run has seen
    Permissions permissions;
    std::chrono::steady_clock::time_point deadline;
    /** Set by an executor that wraps another, to hear how a long call is going. */
    std::function<void(double progress, const juce::String& stage)> onProgress;
};

class ToolExecutor {
  public:
    virtual ~ToolExecutor() = default;
    virtual ToolOutcome execute(const ToolCallRequest& request,
                                const CancellationToken& cancellation) = 0;
};

//==============================================================================
enum class TerminalReason {
    Completed,
    Cancelled,
    StepLimit,
    TokenLimit,
    MutationLimit,
    TimeLimit,
    RepeatedToolCall,
    UnsafeParallelMutation,
    ModelError,
    InvalidModelResponse,
};

/** The reason in snake_case, which is also the error code of the calls it left unrun. */
const char* toString(TerminalReason reason);

struct CallTrace {
    ToolCall call;
    ToolOutcome outcome;
};

struct StepTrace {
    std::size_t index = 0;
    bool planned = false;  // the opening hook chose these calls, not the model
    Revision revisionBefore;
    Revision revisionAfter;
    std::size_t tokensUsed = 0;
    juce::String text;
    std::vector<CallTrace> calls;
};

struct RunResult {
    TerminalReason reason = TerminalReason::InvalidModelResponse;
    juce::String finalText;
    juce::String detail;  // why the run stopped short; empty when it completed
    Revision revision;
    std::size_t steps = 0;
    std::size_t tokensUsed = 0;
    std::size_t mutations = 0;
    /** Every tool call in it has a result, so it can go into the next run. */
    Conversation conversation;
    std::vector<StepTrace> trace;

    bool completed() const {
        return reason == TerminalReason::Completed;
    }
};

}  // namespace llm::agents
