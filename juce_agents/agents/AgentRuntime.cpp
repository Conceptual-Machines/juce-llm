namespace llm::agents {
namespace {

/** Ends the run. */
struct Stop {
    TerminalReason reason;
    juce::String detail;
};

template <typename T> using OrStop = std::expected<T, Stop>;

OrStop<void> require(bool condition, TerminalReason otherwise, const juce::String& detail) {
    if (condition)
        return {};
    return std::unexpected(Stop{otherwise, detail});
}

ToolOutcome failure(juce::String code, juce::String message) {
    return {.result = std::unexpected(
                ToolError{.code = std::move(code), .message = std::move(message), .details = {}}),
            .revision = {}};
}

/** Calls into the app, turning anything it throws into an error message. */
template <typename Work>
auto guarded(Work&& work) -> std::expected<std::invoke_result_t<Work>, juce::String> {
    try {
        return std::forward<Work>(work)();
    } catch (const std::exception& error) {
        return std::unexpected(juce::String(error.what()));
    } catch (...) {
        return std::unexpected(juce::String("Unknown exception"));
    }
}

/** Providers refuse a history that holds malformed arguments, so those are left out of it. */
ToolCall replayable(ToolCall call) {
    if (!call.isValid()) {
        call.arguments = juce::var(new juce::DynamicObject());
        call.rawArguments = "{}";
    }
    return call;
}

ToolResult toToolResult(const ToolCall& call, const ToolOutcome& outcome) {
    if (outcome.result)
        return {call.id, call.name, *outcome.result};
    const auto& error = outcome.result.error();
    return {call.id, call.name, describe(error), true, error.message};
}

template <typename... Cases> struct Overloaded : Cases... {
    using Cases::operator()...;
};
template <typename... Cases> Overloaded(Cases...) -> Overloaded<Cases...>;

//==============================================================================
/** One run, from its opening to the reason it stopped. */
class Run {
  public:
    Run(Model& model, ToolExecutor& executor, const Hooks& hooks, AgentDefinition agent,
        RunInput input, const CancellationToken& cancellation)
        : model_(model),
          executor_(executor),
          hooks_(hooks),
          agent_(std::move(agent)),
          input_(std::move(input)),
          cancellation_(cancellation),
          deadline_(hooks_.now() + agent_.budget.maxWallTime) {
        result_.revision = input_.revision;
        result_.conversation = input_.conversation;
        if (input_.userMessage.isNotEmpty())
            result_.conversation.messages.push_back({"user", input_.userMessage});
    }

    RunResult untilStopped() {
        auto progress = followOpening();
        while (progress)
            progress = takeStep();

        result_.reason = progress.error().reason;
        result_.detail = progress.error().detail;
        return std::move(result_);
    }

  private:
    //==========================================================================
    OrStop<void> followOpening() {
        return std::visit(
            Overloaded{[](const AskModel&) { return OrStop<void>{}; },
                       [this](const OfferOnly& offer) { return offerOnly(offer.toolNames); },
                       [this](const RunPlan& plan) { return runPlan(plan); }},
            chooseOpening());
    }

    OrStop<void> takeStep() {
        return withinBudget()
            .and_then([this] { return askModel(); })
            .and_then([this](const ModelReply& reply) { return act(reply); });
    }

    //==========================================================================
    /** A hook that fails leaves the run to the model. */
    Opening chooseOpening() const {
        if (!hooks_.open || cancellation_.isCancellationRequested())
            return AskModel{};
        return guarded([this] { return hooks_.open(agent_, input_, cancellation_); })
            .value_or(AskModel{});
    }

    OrStop<void> offerOnly(const std::vector<juce::String>& names) {
        const auto isOffered = [&names](const Tool& tool) {
            return std::ranges::contains(names, tool.definition.name);
        };
        if (std::ranges::any_of(agent_.tools, isOffered))
            std::erase_if(agent_.tools, std::not_fn(isOffered));
        return {};
    }

    OrStop<void> runPlan(const RunPlan& plan) {
        if (plan.calls.empty())
            return {};
        return withinBudget()
            .and_then([&] {
                beginStep().planned = true;
                // The provider has not seen these calls, so the next request sends the history.
                result_.conversation.lastResponseId = {};
                return act({.toolCalls = plan.calls});
            })
            .and_then([&] {
                const bool succeeded =
                    std::ranges::all_of(result_.trace.back().calls, [](const CallTrace& trace) {
                        return trace.outcome.result.has_value();
                    });
                return succeeded ? complete(plan.reply) : OrStop<void>{};
            });
    }

    //==========================================================================
    OrStop<void> notInterrupted() const {
        return require(!cancellation_.isCancellationRequested(), TerminalReason::Cancelled,
                       "Run cancelled")
            .and_then([this] {
                return require(hooks_.now() < deadline_, TerminalReason::TimeLimit,
                               "Wall-time budget exhausted");
            });
    }

    OrStop<void> withinBudget() const {
        return notInterrupted()
            .and_then([this] {
                return require(result_.steps < agent_.budget.maxSteps, TerminalReason::StepLimit,
                               "Model-step budget exhausted");
            })
            .and_then([this] {
                return require(result_.tokensUsed < agent_.budget.maxTokens,
                               TerminalReason::TokenLimit, "Token budget exhausted");
            });
    }

    OrStop<void> notRepeated(const ToolCall& call) {
        const auto seen = ++identicalCalls_[fingerprint(call)];
        return require(seen <= agent_.budget.maxIdenticalCalls, TerminalReason::RepeatedToolCall,
                       "Repeated tool call with nothing changed in between: " + call.name);
    }

    //==========================================================================
    OrStop<ModelReply> askModel() {
        const CancellationToken interruption([this] { return !notInterrupted(); });
        auto reply = guarded([&] {
                         return model_.generate(modelRequest(), interruption);
                     }).and_then([](ModelResult result) { return result; });

        auto& step = beginStep();
        if (reply) {
            step.text = reply->text;
            step.tokensUsed = reply->tokensUsed;
            result_.tokensUsed += reply->tokensUsed;
        }

        return notInterrupted()
            .and_then([&] {
                return std::move(reply).transform_error([](const juce::String& error) {
                    return Stop{TerminalReason::ModelError,
                                error.isNotEmpty() ? error : juce::String("Model request failed")};
                });
            })
            .and_then([this](ModelReply accepted) { return usable(std::move(accepted)); });
    }

    OrStop<ModelReply> usable(ModelReply reply) const {
        return require(result_.tokensUsed <= agent_.budget.maxTokens, TerminalReason::TokenLimit,
                       "Token budget exhausted")
            .and_then([&] {
                return require(reply.text.isNotEmpty() || !reply.toolCalls.empty(),
                               TerminalReason::InvalidModelResponse,
                               "Model returned neither final text nor tool calls");
            })
            .transform([&] { return std::move(reply); });
    }

    ModelRequest modelRequest() const {
        const auto& budget = agent_.budget;
        return {.agentId = agent_.id,
                .systemPrompt = agent_.systemPrompt,
                .context = agent_.context,
                .tools = agent_.tools,
                .conversation = result_.conversation,
                .revision = result_.revision,
                .remainingSteps = budget.maxSteps - result_.steps,
                .remainingTokens = budget.maxTokens - result_.tokensUsed,
                .remainingMutations = budget.maxMutations - result_.mutations};
    }

    //==========================================================================
    OrStop<void> act(const ModelReply& reply) {
        record(reply);
        if (reply.toolCalls.empty())
            return complete(reply.text);

        const std::span calls(reply.toolCalls);
        if (const auto safe = safeTogether(reply); !safe)
            return abandon(calls, safe.error());

        for (std::size_t i = 0; i < calls.size(); ++i) {
            const auto outcome = perform(calls[i]);
            if (!outcome)
                return abandon(calls.subspan(i), outcome.error());
            record(calls[i], *outcome);
        }
        return {};
    }

    OrStop<void> complete(const juce::String& text) {
        result_.finalText = text;
        return std::unexpected(Stop{TerminalReason::Completed, {}});
    }

    OrStop<void> safeTogether(const ModelReply& reply) const {
        const bool together =
            reply.execution == ModelReply::Execution::Parallel && reply.toolCalls.size() > 1;
        const bool mutates = std::ranges::any_of(reply.toolCalls, [this](const ToolCall& call) {
            const auto* tool = findTool(call.name);
            return tool != nullptr && tool->access == ToolAccess::Mutation;
        });
        return require(
            !(together && mutates), TerminalReason::UnsafeParallelMutation,
            "Parallel tool batches containing mutations are not safe; retry sequentially");
    }

    /** Providers refuse a history with unanswered calls, so each one left gets a result. */
    OrStop<void> abandon(std::span<const ToolCall> calls, const Stop& stop) {
        for (const auto& call : calls)
            record(call, failure(toString(stop.reason), "Not run: " + stop.detail));
        return std::unexpected(stop);
    }

    //==========================================================================
    /** The call's outcome, which may be a refusal for the model to read, or a reason to stop. */
    OrStop<ToolOutcome> perform(const ToolCall& call) {
        if (const auto go = notInterrupted().and_then([&] { return notRepeated(call); }); !go)
            return std::unexpected(go.error());

        const auto tool = admit(call);
        if (!tool)
            return ToolOutcome{.result = std::unexpected(tool.error()), .revision = {}};

        if ((*tool)->access == ToolAccess::Read)
            return execute(**tool, call);

        if (const auto go = require(result_.mutations < agent_.budget.maxMutations,
                                    TerminalReason::MutationLimit, "Mutation budget exhausted");
            !go)
            return std::unexpected(go.error());

        if (const auto approved = approve(**tool, call); !approved)
            return ToolOutcome{.result = std::unexpected(approved.error()), .revision = {}};

        // The approval may have taken a while, or the person may have cancelled from it.
        return notInterrupted().transform([&] { return execute(**tool, call); });
    }

    std::expected<const Tool*, ToolError> admit(const ToolCall& call) {
        const auto refuse = [](juce::String code, juce::String message) {
            return std::unexpected(ToolError{std::move(code), std::move(message), {}});
        };
        if (call.id.isEmpty())
            return refuse("invalid_tool_call", "Tool call ID must not be empty");
        if (!seenCallIds_.insert(call.id).second)
            return refuse("duplicate_tool_call_id", "Tool call ID was already used in this run");
        if (!call.isValid())
            return refuse("invalid_arguments",
                          call.error + "\nA long call may have been cut off at the model's output "
                                       "limit: send less in one call");
        const auto* tool = findTool(call.name);
        if (tool == nullptr)
            return refuse("tool_not_allowed", "Tool is not allowed for this agent: " + call.name);
        return tool;
    }

    std::expected<void, ToolError> approve(const Tool& tool, const ToolCall& call) const {
        if (!hooks_.approve)
            return {};
        const auto decision = guarded([&] {
            return hooks_.approve({.tool = tool,
                                   .call = call,
                                   .revision = result_.revision,
                                   .permissions = input_.permissions});
        });
        if (!decision)
            return std::unexpected(ToolError{"approval_error", decision.error(), {}});
        if (!decision->approved)
            return std::unexpected(ToolError{"approval_denied",
                                             decision->reason.isNotEmpty()
                                                 ? decision->reason
                                                 : juce::String("Mutation was not approved"),
                                             {}});
        return {};
    }

    ToolOutcome execute(const Tool& tool, const ToolCall& call) {
        const bool mutates = tool.access == ToolAccess::Mutation;
        if (mutates)
            ++result_.mutations;

        auto outcome = guarded([&] {
            return executor_.execute({.call = call,
                                      .revision = result_.revision,
                                      .permissions = input_.permissions,
                                      .deadline = deadline_,
                                      .onProgress = {}},
                                     cancellation_);
        });
        if (!outcome)
            return failure("execution_error", outcome.error());
        if (outcome->revision && outcome->revision < result_.revision)
            return failure("revision_regressed", "Tool result returned an older revision");
        if (mutates && outcome->result)
            ++appliedMutations_;
        return *std::move(outcome);
    }

    //==========================================================================
    StepTrace& beginStep() {
        return result_.trace.emplace_back(StepTrace{.index = ++result_.steps,
                                                    .revisionBefore = result_.revision,
                                                    .revisionAfter = result_.revision});
    }

    void record(const ModelReply& reply) {
        auto& conversation = result_.conversation;
        Message turn("assistant", reply.text);
        std::ranges::transform(reply.toolCalls, std::back_inserter(turn.toolCalls), replayable);
        conversation.messages.push_back(std::move(turn));
        if (reply.responseId.isNotEmpty())
            conversation.lastResponseId = reply.responseId;
    }

    void record(const ToolCall& call, const ToolOutcome& outcome) {
        auto& step = result_.trace.back();
        if (outcome.revision)
            result_.revision = outcome.revision;
        step.revisionAfter = result_.revision;
        step.calls.push_back({call, outcome});
        result_.conversation.addToolResult(toToolResult(call, outcome));
    }

    const Tool* findTool(const juce::String& name) const {
        const auto tool = std::ranges::find(agent_.tools, name,
                                            [](const Tool& each) { return each.definition.name; });
        return tool == agent_.tools.end() ? nullptr : &*tool;
    }

    /** The call and the state it was made in; with no revision, applied mutations mark changes. */
    juce::String fingerprint(const ToolCall& call) const {
        const auto state = result_.revision.value_or(appliedMutations_);
        return call.name + "\n" + juce::JSON::toString(call.arguments, true) + "\n@" +
               juce::String(state);
    }

    //==========================================================================
    Model& model_;
    ToolExecutor& executor_;
    const Hooks& hooks_;
    AgentDefinition agent_;
    const RunInput input_;
    const CancellationToken& cancellation_;
    const Clock::time_point deadline_;

    RunResult result_;
    std::uint64_t appliedMutations_ = 0;
    std::map<juce::String, std::size_t> identicalCalls_;
    std::set<juce::String> seenCallIds_;
};

}  // namespace

//==============================================================================
AgentRuntime::AgentRuntime(Model& model, ToolExecutor& executor)
    : AgentRuntime(model, executor, Hooks{}) {}

AgentRuntime::AgentRuntime(Model& model, ToolExecutor& executor, Hooks hooks)
    : model_(model), executor_(executor), hooks_(std::move(hooks)) {}

RunResult AgentRuntime::run(const AgentDefinition& agent, RunInput input,
                            const CancellationToken& cancellation) {
    return Run(model_, executor_, hooks_, agent, std::move(input), cancellation).untilStopped();
}

//==============================================================================
juce::String describe(const ToolError& error) {
    auto text = error.code + ": " + error.message;
    if (const auto* issues = error.details.getArray()) {
        // The first few say what to fix; a long list only repeats the same mistake.
        constexpr int shown = 5;
        for (const auto& issue :
             std::span(issues->begin(), issues->end())
                 .first(static_cast<std::size_t>(std::min(issues->size(), shown))))
            text << "\n" << issue["path"].toString() << ": " << issue["message"].toString();
        if (issues->size() > shown)
            text << "\n(" << (issues->size() - shown) << " more)";
    }
    return text;
}

const char* toString(TerminalReason reason) {
    switch (reason) {
        case TerminalReason::Completed:
            return "completed";
        case TerminalReason::Cancelled:
            return "cancelled";
        case TerminalReason::StepLimit:
            return "step_limit";
        case TerminalReason::TokenLimit:
            return "token_limit";
        case TerminalReason::MutationLimit:
            return "mutation_limit";
        case TerminalReason::TimeLimit:
            return "time_limit";
        case TerminalReason::RepeatedToolCall:
            return "repeated_tool_call";
        case TerminalReason::UnsafeParallelMutation:
            return "unsafe_parallel_mutation";
        case TerminalReason::ModelError:
            return "model_error";
        case TerminalReason::InvalidModelResponse:
            return "invalid_model_response";
    }
    std::unreachable();
}

}  // namespace llm::agents
