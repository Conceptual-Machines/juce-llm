namespace llm::agents {
namespace {

/** Tool names to the `^[a-zA-Z0-9_-]{1,128}$` that providers accept, and back. */
class ToolNames {
  public:
    explicit ToolNames(const std::vector<Tool>& tools) {
        for (const auto& tool : tools) {
            const auto& name = tool.definition.name;
            auto wire = sanitised(name);
            for (int n = 2; fromWire_.contains(wire); ++n)
                wire = sanitised(name).substring(0, 120) + "_" + juce::String(n);
            toWire_[name] = wire;
            fromWire_[wire] = name;
        }
    }

    juce::String toWire(const juce::String& name) const {
        const auto found = toWire_.find(name);
        return found != toWire_.end() ? found->second : sanitised(name);
    }

    juce::String fromWire(const juce::String& wire) const {
        const auto found = fromWire_.find(wire);
        return found != fromWire_.end() ? found->second : wire;
    }

  private:
    static juce::String sanitised(const juce::String& name) {
        juce::String out;
        for (const auto c : name) {
            const bool accepted =
                c == '_' || c == '-' || (c < 128 && juce::CharacterFunctions::isLetterOrDigit(c));
            out << juce::String::charToString(accepted ? c : '_');
        }
        return out.substring(0, 128);
    }

    std::map<juce::String, juce::String> toWire_;
    std::map<juce::String, juce::String> fromWire_;
};

juce::String systemPrompt(const ModelRequest& request) {
    if (request.context.isVoid())
        return request.systemPrompt;
    return request.systemPrompt + "\n\n[Context]\n" + juce::JSON::toString(request.context, true);
}

ToolDefinition toWire(const Tool& tool, const ToolNames& names) {
    auto definition = tool.definition;
    definition.name = names.toWire(definition.name);
    if (definition.annotations.isVoid()) {
        auto* annotations = new juce::DynamicObject();
        annotations->setProperty("readOnlyHint", tool.access == ToolAccess::Read);
        definition.annotations = juce::var(annotations);
    }
    return definition;
}

Message toWire(Message message, const ToolNames& names) {
    for (auto& call : message.toolCalls)
        call.name = names.toWire(call.name);
    for (auto& result : message.toolResults)
        result.name = names.toWire(result.name);
    return message;
}

/** Providers want the current user turn apart from the history. After tool results there is
    none, and the history ends with the results. */
void setConversation(Request& request, Conversation conversation, const ToolNames& names) {
    auto& messages = conversation.messages;
    if (!messages.empty() && messages.back().role == "user") {
        request.userMessage = messages.back().content;
        messages.pop_back();
    }
    for (auto& message : messages)
        request.messages.push_back(toWire(std::move(message), names));
    request.previousResponseId = conversation.lastResponseId;
}

std::size_t tokensUsed(const Response& response) {
    return static_cast<std::size_t>(
        std::max(0, response.totalTokens >= 0 ? response.totalTokens : response.outputTokens));
}

/** Hands a delta to its handler, and returns whether the request should go on. */
bool deliver(const StreamDelta& delta, const StreamHandlers& handlers, const ToolNames& names) {
    const auto tell = [](const auto& handler, const juce::String& piece) {
        if (handler && piece.isNotEmpty())
            handler(piece);
        return true;
    };
    switch (delta.type) {
        case StreamDeltaType::Text:
            return !handlers.onText || delta.text.isEmpty() || handlers.onText(delta.text);
        case StreamDeltaType::Thinking:
            return tell(handlers.onThinking, delta.text);
        case StreamDeltaType::ToolCallStart:
            return tell(handlers.onToolCall, names.fromWire(delta.toolName));
        case StreamDeltaType::ToolCallArguments:
            return tell(handlers.onToolArguments, delta.argumentsDelta);
        case StreamDeltaType::ToolCallEnd:
        case StreamDeltaType::ResponseInfo:
            return true;
    }
    std::unreachable();
}

}  // namespace

//==============================================================================
LlmToolModel::LlmToolModel(const LLMClient& client, StreamHandlers handlers, float temperature)
    : client_(client), handlers_(std::move(handlers)), temperature_(temperature) {}

bool LlmToolModel::streams() const {
    return handlers_.onText || handlers_.onThinking || handlers_.onToolCall ||
           handlers_.onToolArguments;
}

ModelResult LlmToolModel::generate(const ModelRequest& request,
                                   const CancellationToken& cancellation) {
    const ToolNames names(request.tools);

    Request wire;
    wire.systemPrompt = systemPrompt(request);
    wire.temperature = temperature_;
    wire.cancellation = cancellation;
    for (const auto& tool : request.tools)
        wire.tools.push_back(toWire(tool, names));
    setConversation(wire, request.conversation, names);

    auto response = streams() ? client_.sendStreamingRequestDetailed(
                                    wire,
                                    [&](const StreamDelta& delta) {
                                        return !cancellation.isCancellationRequested() &&
                                               deliver(delta, handlers_, names);
                                    })
                              : client_.sendRequest(wire);
    if (!response.success)
        return std::unexpected(response.error);

    for (auto& call : response.toolCalls)
        call.name = names.fromWire(call.name);
    return ModelReply{.text = response.text,
                      .toolCalls = std::move(response.toolCalls),
                      .responseId = response.id,
                      .tokensUsed = tokensUsed(response)};
}

}  // namespace llm::agents
