namespace llm {

namespace {
constexpr int kDefaultMaxRedirects = 5;  // what juce::URL::InputStreamOptions follows

/** Cancels a web stream from its own thread, since connecting and reading both block. */
class CancellationWatch {
  public:
    CancellationWatch(juce::WebInputStream& stream, const CancellationToken& token) {
        if (!token.canBeCancelled())
            return;
        thread_ = std::thread([this, &stream, token] {
            constexpr int pollMs = 50;
            while (!finished_.wait(pollMs))
                if (token.isCancellationRequested()) {
                    stream.cancel();
                    return;
                }
        });
    }

    ~CancellationWatch() {
        finished_.signal();
        if (thread_.joinable())
            thread_.join();
    }

    CancellationWatch(const CancellationWatch&) = delete;
    CancellationWatch& operator=(const CancellationWatch&) = delete;

  private:
    juce::WaitableEvent finished_{true};
    std::thread thread_;
};

/** One POST to a provider, which the request's token can cancel at any point. */
class HttpPost {
  public:
    HttpPost(const juce::String& url, const juce::String& body, juce::StringPairArray headers,
             const ProviderConfig& config, const CancellationToken& cancellation)
        : cancellation_(cancellation),
          stream_(juce::URL(url).withPOSTData(body), false),
          watch_(stream_, cancellation) {
        if (config.userAgent.isNotEmpty() && !headers.containsKey("User-Agent"))
            headers.set("User-Agent", config.userAgent);

        juce::String headerString;
        for (const auto& key : headers.getAllKeys())
            headerString += key + ": " + headers[key] + "\r\n";

        stream_.withExtraHeaders(headerString);
        stream_.withNumRedirectsToFollow(kDefaultMaxRedirects);
        if (config.connectionTimeoutMs > 0)
            stream_.withConnectionTimeout(config.connectionTimeoutMs);

        connected_ = !wasCancelled() && stream_.connect(nullptr) && !stream_.isError();
    }

    bool isConnected() const {
        return connected_;
    }

    bool wasCancelled() const {
        return cancellation_.isCancellationRequested();
    }

    bool succeeded() {
        const int status = stream_.getStatusCode();
        return status >= 200 && status < 300;
    }

    /** What went wrong, reading the provider's message when it sent one. */
    juce::String describeFailure(const juce::String& endpoint) {
        if (!connected_)
            return wasCancelled() ? juce::String("Cancelled") : "Failed to connect to " + endpoint;
        const auto message = stream_.readEntireStreamAsString().substring(0, 500);
        return wasCancelled() ? juce::String("Cancelled")
                              : "HTTP " + juce::String(stream_.getStatusCode()) + ": " + message;
    }

    juce::WebInputStream& stream() {
        return stream_;
    }

  private:
    const CancellationToken& cancellation_;
    juce::WebInputStream stream_;
    CancellationWatch watch_;
    bool connected_ = false;
};

double secondsSince(double startMs) {
    return (juce::Time::getMillisecondCounterHiRes() - startMs) / 1000.0;
}
}  // namespace

Response LLMClient::sendRequest(const Request& request) const {
    Response response;
    const auto startTime = juce::Time::getMillisecondCounterHiRes();

    HttpPost post(getEndpointUrl(), buildRequestBody(request), getHeaders(), config_,
                  request.cancellation);
    if (!post.isConnected() || !post.succeeded()) {
        response.error = post.describeFailure(getEndpointUrl());
        response.wallSeconds = secondsSince(startTime);
        return response;
    }

    const auto responseText = post.stream().readEntireStreamAsString();
    if (post.wasCancelled())
        response.error = "Cancelled";
    else
        response = parseResponseBody(responseText);
    response.wallSeconds = secondsSince(startTime);
    return response;
}

// Default streaming endpoint — same as non-streaming
juce::String LLMClient::getStreamingEndpointUrl() const {
    return getEndpointUrl();
}

// Default streaming body: inject "stream":true into the normal request body JSON
juce::String LLMClient::buildStreamingRequestBody(const Request& request) const {
    auto body = buildRequestBody(request);
    // Insert "stream":true before the closing brace
    auto lastBrace = body.lastIndexOfChar('}');
    if (lastBrace >= 0)
        return body.substring(0, lastBrace) + ",\n\"stream\": true\n}";
    return body;
}

// Default SSE chunk parser for OpenAI-compatible format:
//   data: {"choices":[{"delta":{"content":"token"}}]}
juce::String LLMClient::parseStreamChunk(const juce::String& dataLine) const {
    auto json = juce::JSON::parse(dataLine);
    if (auto* choices = json["choices"].getArray()) {
        if (choices->size() > 0)
            return (*choices)[0]["delta"]["content"].toString();
    }
    return {};
}

std::vector<StreamDelta> LLMClient::parseStreamDeltas(const juce::String& dataLine) const {
    auto token = parseStreamChunk(dataLine);
    if (token.isEmpty())
        return {};
    StreamDelta delta;
    delta.type = StreamDeltaType::Text;
    delta.text = token;
    return {delta};
}

Response LLMClient::sendStreamingRequest(const Request& request, StreamCallback onToken) const {
    return sendStreamingRequestDetailed(request,
                                        [callback = std::move(onToken)](const StreamDelta& delta) {
                                            if (delta.type != StreamDeltaType::Text || !callback)
                                                return true;
                                            return callback(delta.text);
                                        });
}

Response LLMClient::sendStreamingRequestDetailed(const Request& request,
                                                 StreamDeltaCallback onDelta) const {
    Response response;
    const auto startTime = juce::Time::getMillisecondCounterHiRes();

    HttpPost post(getStreamingEndpointUrl(), buildStreamingRequestBody(request), getHeaders(),
                  config_, request.cancellation);
    if (!post.isConnected() || !post.succeeded()) {
        response.error = post.describeFailure(getEndpointUrl());
        response.wallSeconds = secondsSince(startTime);
        return response;
    }
    auto& stream = post.stream();

    // Read SSE stream line by line
    StreamAccumulator accumulator;
    bool cancelled = false;

    // Read into a byte buffer, convert complete lines as UTF-8
    std::vector<char> rawLineBuffer;

    while (!stream.isExhausted() && !cancelled) {
        char c;
        if (stream.read(&c, 1) != 1)
            break;

        if (c == '\n') {
            auto line =
                juce::String::fromUTF8(rawLineBuffer.data(), static_cast<int>(rawLineBuffer.size()))
                    .trim();
            rawLineBuffer.clear();

            if (post.wasCancelled())
                break;

            if (line.startsWith("data: ")) {
                auto data = line.substring(6).trim();
                if (data == "[DONE]")
                    break;

                for (const auto& delta : parseStreamDeltas(data)) {
                    accumulator.add(delta);
                    if (onDelta && !onDelta(delta)) {
                        cancelled = true;
                        break;
                    }
                }
            }
        } else {
            rawLineBuffer.push_back(c);
        }
    }

    response = accumulator.finish();
    response.wallSeconds = secondsSince(startTime);

    if (cancelled || post.wasCancelled()) {
        response.error = "Cancelled";
        response.success = false;
    }

    return response;
}

//==============================================================================
namespace {
// Feed the conversation state into the outgoing request. Both fields are set;
// each provider's buildRequestBody uses only the one its API supports
// (messages[] for stateless providers, previousResponseId for Responses).
void applyConversation(const Conversation& conv, Request& request) {
    request.messages = conv.messages;
    request.previousResponseId = conv.lastResponseId;
}

// Record a completed turn back into the conversation: the user prompt and the
// assistant reply (kept for stateless replay + display), plus the response id
// (used by the Responses API to chain the next turn).
void recordTurn(Conversation& conv, const Request& request, const Response& response) {
    if (request.userMessage.isNotEmpty())
        conv.messages.push_back({"user", request.userMessage});
    Message assistant;
    assistant.role = "assistant";
    assistant.content = response.text;
    assistant.toolCalls = response.toolCalls;
    conv.messages.push_back(std::move(assistant));
    if (response.id.isNotEmpty())
        conv.lastResponseId = response.id;
}
}  // namespace

Response LLMClient::continueConversation(Conversation& conv, Request request) const {
    applyConversation(conv, request);
    auto response = sendRequest(request);
    if (response.success)
        recordTurn(conv, request, response);
    return response;
}

Response LLMClient::continueConversationStreaming(Conversation& conv, Request request,
                                                  StreamCallback onToken) const {
    applyConversation(conv, request);
    auto response = sendStreamingRequest(request, std::move(onToken));
    if (response.success)
        recordTurn(conv, request, response);
    return response;
}

Response LLMClient::continueConversationStreamingDetailed(Conversation& conv, Request request,
                                                          StreamDeltaCallback onDelta) const {
    applyConversation(conv, request);
    auto response = sendStreamingRequestDetailed(request, std::move(onDelta));
    if (response.success)
        recordTurn(conv, request, response);
    return response;
}

}  // namespace llm
