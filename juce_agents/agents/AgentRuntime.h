#pragma once

namespace llm::agents {

//==============================================================================
struct ApprovalRequest {
    Tool tool;
    ToolCall call;
    Revision revision;
    Permissions permissions;
};

struct ApprovalDecision {
    bool approved = true;
    juce::String reason;
};

/** Asked before each mutation. A refusal goes back to the model, which can go on
    without the change. */
using ApprovalHook = std::function<ApprovalDecision(const ApprovalRequest&)>;

//==============================================================================
/** Start with the model, as a run without the hook does. */
struct AskModel {};

/** Start with the model, but offer it only these of the agent's tools. */
struct OfferOnly {
    std::vector<juce::String> toolNames;
};

/** Make these calls first, under the same checks as the model's own. If they all
    succeed the run completes with `reply`; if not, the model takes over. */
struct RunPlan {
    std::vector<ToolCall> calls;
    juce::String reply;
};

using Opening = std::variant<AskModel, OfferOnly, RunPlan>;

/** Chooses how a run starts, for example with a small local model that knows the
    common requests. */
using OpeningHook =
    std::function<Opening(const AgentDefinition&, const RunInput&, const CancellationToken&)>;

//==============================================================================
using Clock = std::chrono::steady_clock;

struct Hooks {
    ApprovalHook approve;  // without one, every mutation is approved
    OpeningHook open;
    /** Also read from other threads, while a model request is in flight. */
    std::function<Clock::time_point()> now = Clock::now;
};

/** Runs an agent: calls the model, runs the tool calls it asks for, returns the
    results, and stops when the model answers or a limit is reached. */
class AgentRuntime {
  public:
    /** The model and the executor must outlive the runtime. */
    AgentRuntime(Model& model, ToolExecutor& executor);
    AgentRuntime(Model& model, ToolExecutor& executor, Hooks hooks);

    /** Blocks until the run ends. Call from any thread but the message thread. */
    RunResult run(const AgentDefinition& agent, RunInput input,
                  const CancellationToken& cancellation = {});

  private:
    Model& model_;
    ToolExecutor& executor_;
    Hooks hooks_;
};

}  // namespace llm::agents
