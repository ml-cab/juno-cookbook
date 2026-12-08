package cab.ml.juno.cookbook.proxy;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpHeaders;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.StreamingResponseBody;

import cab.ml.juno.player.JunoHttpClient;
import cab.ml.juno.tokenizer.ChatMessage;
import jakarta.servlet.http.HttpServletRequest;

/**
 * Forwards every juno-player REST endpoint (OpenAI-compatible plus
 * native, see Part 5 of the Juno documentation) to the configured upstream juno sidecar.
 *
 * The proxy preserves wire fidelity: request and response bodies are streamed
 * byte-for-byte and the upstream {@code Content-Type} drives whether the call
 * is treated as blocking JSON or as an SSE stream. This keeps OpenAI SDKs and
 * raw {@code curl} clients working unchanged against this controller.
 */
@RestController
@RequestMapping("/v1")
public class JunoProxyController {

    private static final Logger log = LoggerFactory.getLogger(JunoProxyController.class);

    /**
     * Hop-by-hop headers that must never be forwarded between connections, plus
     * a couple of headers the JDK {@link HttpClient} rejects for security
     * reasons. We let the underlying transports recompute these.
     */
    private static final Set<String> SKIP_REQUEST_HEADERS = Set.of(
            "host", "connection", "content-length", "transfer-encoding",
            "keep-alive", "upgrade", "proxy-authenticate", "proxy-authorization",
            "te", "trailer", "expect");

    private static final Set<String> SKIP_RESPONSE_HEADERS = Set.of(
            "connection", "transfer-encoding", "keep-alive", "upgrade",
            "proxy-authenticate", "proxy-authorization", "te", "trailer", "content-length");

    private final HttpClient http;
    private final JunoHttpClient junoHttpClient;
    private final JunoUpstreamProperties props;

    public JunoProxyController(HttpClient http,
                               JunoHttpClient junoHttpClient,
                               JunoUpstreamProperties props) {
        this.http = http;
        this.junoHttpClient = junoHttpClient;
        this.props = props;
    }

    @PostMapping(path = "/chat/completions")
    public ResponseEntity<StreamingResponseBody> chatCompletions(HttpServletRequest req,
                                                                 @RequestBody(required = false) byte[] body) {
        return forward(req, "/v1/chat/completions", body);
    }

    @GetMapping(path = "/models")
    public ResponseEntity<StreamingResponseBody> listModels(HttpServletRequest req) {
        return forward(req, "/v1/models", null);
    }

    @GetMapping(path = "/models/{model:.+}")
    public ResponseEntity<StreamingResponseBody> getModel(HttpServletRequest req,
                                                          @PathVariable String model) {
        return forward(req, "/v1/models/" + model, null);
    }

    @PostMapping(path = "/inference")
    public ResponseEntity<StreamingResponseBody> inference(HttpServletRequest req,
                                                           @RequestBody(required = false) byte[] body) {
        return forward(req, "/v1/inference", body);
    }

    @PostMapping(path = "/inference/stream")
    public ResponseEntity<StreamingResponseBody> inferenceStream(HttpServletRequest req,
                                                                 @RequestBody(required = false) byte[] body) {
        return forward(req, "/v1/inference/stream", body);
    }

    /**
     * Convenience endpoint that exercises {@link JunoHttpClient#blockingOpenAiChat}
     * directly. Demonstrates real linkage against juno-player rather than just
     * shipping its jar on the classpath.
     */
    @PostMapping(path = "/chat", consumes = MediaType.APPLICATION_JSON_VALUE,
                 produces = MediaType.APPLICATION_JSON_VALUE)
    public Map<String, Object> blockingChat(@RequestBody ChatRequest body) throws Exception {
        if (body == null || body.prompt() == null || body.prompt().isBlank()) {
            return Map.of("error", "prompt is required");
        }
        var msgs = List.of(ChatMessage.user(body.prompt()));
        Integer maxTokens = body.maxTokens() == null ? Integer.valueOf(128) : body.maxTokens();
        Float temperature = body.temperature() == null ? Float.valueOf(0.7f) : body.temperature();
        String text = junoHttpClient.blockingOpenAiChat(body.model(), msgs, maxTokens, temperature);
        return Map.of(
                "model", body.model() == null ? "" : body.model(),
                "text", text);
    }

    /** JSON body for {@link #blockingChat}. */
    public record ChatRequest(String model, String prompt, Integer maxTokens, Float temperature) {}

    private ResponseEntity<StreamingResponseBody> forward(HttpServletRequest req,
                                                          String upstreamPath,
                                                          byte[] body) {
        URI target = buildUpstreamUri(upstreamPath, req.getQueryString());
        HttpRequest fwd = buildUpstreamRequest(req, target, body);

        HttpResponse<InputStream> upstream;
        try {
            upstream = http.send(fwd, HttpResponse.BodyHandlers.ofInputStream());
        } catch (IOException ioe) {
            log.warn("juno upstream {} unreachable: {}", target, ioe.toString());
            return errorResponse(HttpStatus.BAD_GATEWAY,
                    "juno upstream unreachable: " + ioe.getMessage());
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
            return errorResponse(HttpStatus.SERVICE_UNAVAILABLE, "interrupted while contacting juno");
        }

        ResponseEntity.BodyBuilder builder = ResponseEntity.status(upstream.statusCode());
        copyResponseHeaders(upstream.headers(), builder);

        StreamingResponseBody pipe = out -> {
            try (InputStream in = upstream.body()) {
                in.transferTo(out);
                out.flush();
            } catch (IOException e) {
                log.debug("client disconnected during stream from {}: {}", target, e.toString());
            }
        };
        return builder.body(pipe);
    }

    private URI buildUpstreamUri(String path, String query) {
        URI base = props.getUrl();
        String basePath = base.getPath() == null ? "" : base.getPath();
        if (basePath.endsWith("/")) {
            basePath = basePath.substring(0, basePath.length() - 1);
        }
        String full = basePath + path + (query == null || query.isEmpty() ? "" : "?" + query);
        try {
            return new URI(base.getScheme(), null, base.getHost(), base.getPort(), null, null, null)
                    .resolve(full);
        } catch (Exception e) {
            throw new IllegalStateException("invalid upstream URL: " + base, e);
        }
    }

    private HttpRequest buildUpstreamRequest(HttpServletRequest req, URI target, byte[] body) {
        HttpRequest.BodyPublisher publisher = (body == null || body.length == 0)
                ? HttpRequest.BodyPublishers.noBody()
                : HttpRequest.BodyPublishers.ofByteArray(body);

        HttpRequest.Builder b = HttpRequest.newBuilder(target)
                .timeout(props.requestTimeout())
                .method(req.getMethod().toUpperCase(Locale.ROOT), publisher);

        var names = req.getHeaderNames();
        while (names != null && names.hasMoreElements()) {
            String name = names.nextElement();
            if (SKIP_REQUEST_HEADERS.contains(name.toLowerCase(Locale.ROOT))) {
                continue;
            }
            var values = req.getHeaders(name);
            while (values.hasMoreElements()) {
                try {
                    b.header(name, values.nextElement());
                } catch (IllegalArgumentException ignored) {
                    // JDK HttpClient rejects a small set of restricted headers; safe to drop.
                }
            }
        }
        return b.build();
    }

    private static void copyResponseHeaders(HttpHeaders headers, ResponseEntity.BodyBuilder builder) {
        for (Map.Entry<String, List<String>> e : headers.map().entrySet()) {
            String name = e.getKey();
            if (name == null || name.startsWith(":")) {
                continue;
            }
            if (SKIP_RESPONSE_HEADERS.contains(name.toLowerCase(Locale.ROOT))) {
                continue;
            }
            for (String v : e.getValue()) {
                builder.header(name, v);
            }
        }
    }

    private static ResponseEntity<StreamingResponseBody> errorResponse(HttpStatus status, String message) {
        String json = "{\"error\":{\"message\":\"" + message.replace("\"", "\\\"")
                + "\",\"type\":\"upstream_error\"}}";
        byte[] payload = json.getBytes();
        StreamingResponseBody body = out -> {
            out.write(payload);
            out.flush();
        };
        return ResponseEntity.status(status)
                .header("Content-Type", "application/json")
                .body(body);
    }
}
