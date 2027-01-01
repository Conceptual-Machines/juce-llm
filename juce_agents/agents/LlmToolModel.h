#pragma once

namespace llm::agents {

//==============================================================================
/** What a model request reports while it streams. With none of these set, the
    request does not stream. */
struct StreamHandlers {
    /** Return false to stop the request. */
    std::function<bool(const juce::String& text)> onText;
    std::function<void(const juce::String& text)> onThinking;
    std::function<void(const juce::String& toolName)> onToolCall;
    std::function<void(const juce::String& json)> onToolArguments;
};

/** An agent's model over any LLMClient, using the provider's own tool calls. Tool
    names may hold characters that providers refuse, such as dots: they are
    replaced on the way out and restored on the way back. */
class LlmToolModel : public Model {
  public:
    /** The client must outlive the model. */
    explicit LlmToolModel(const LLMClient& client, StreamHandlers handlers = {},
                          float temperature = 0.1f);

    ModelResult generate(const ModelRequest& request,
                         const CancellationToken& cancellation) override;

  private:
    bool streams() const;

    const LLMClient& client_;
    StreamHandlers handlers_;
    float temperature_;
};

}  // namespace llm::agents
