package cab.ml.juno.cookbook.proxy;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicReference;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.boot.web.client.RestTemplateBuilder;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.web.client.RestTemplate;

import static org.assertj.core.api.Assertions.assertThat;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class JunoProxyControllerTest {

    private static HttpServer upstream;
    private static int upstreamPort;
    private static final ConcurrentLinkedQueue<RecordedRequest> CALLS = new ConcurrentLinkedQueue<>();
    private static final AtomicReference<Handler> CURRENT = new AtomicReference<>(
            (ex, body) -> sendJson(ex, 200, "{}"));

    @LocalServerPort
    int port;

    @Autowired
    RestTemplateBuilder restTemplateBuilder;

    @BeforeAll
    static void startUpstream() throws IOException {
        upstream = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        upstream.createContext("/", JunoProxyControllerTest::dispatch);
        upstream.start();
        upstreamPort = upstream.getAddress().getPort();
    }

    @AfterAll
    static void stopUpstream() {
        if (upstream != null) {
            upstream.stop(0);
        }
    }

    @DynamicPropertySource
    static void wireUpstream(DynamicPropertyRegistry registry) {
        registry.add("juno.upstream.url", () -> "http://127.0.0.1:" + upstreamPort);
    }

    @Test
    void pingStillReturnsOk() {
        RestTemplate rt = restTemplateBuilder.build();
        ResponseEntity<String> resp = rt.getForEntity(local("/ping"), String.class);
        assertThat(resp.getStatusCode().value()).isEqualTo(200);
        assertThat(resp.getBody()).isEqualTo("OK");
    }

    @Test
    void listModelsIsForwarded() {
        CALLS.clear();
        CURRENT.set((ex, body) -> sendJson(ex, 200,
                "{\"object\":\"list\",\"data\":[{\"id\":\"tinyllama.gguf\",\"object\":\"model\"}]}"));

        RestTemplate rt = restTemplateBuilder.build();
        ResponseEntity<String> resp = rt.getForEntity(local("/v1/models"), String.class);

        assertThat(resp.getStatusCode().value()).isEqualTo(200);
        assertThat(resp.getBody()).contains("tinyllama.gguf");
        assertThat(CALLS).hasSize(1);
        assertThat(CALLS.peek().method).isEqualTo("GET");
        assertThat(CALLS.peek().path).isEqualTo("/v1/models");
    }

    @Test
    void getModelByIdPassesThePathVariableThroughDots() {
        CALLS.clear();
        CURRENT.set((ex, body) -> sendJson(ex, 200,
                "{\"id\":\"tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf\",\"object\":\"model\"}"));

        RestTemplate rt = restTemplateBuilder.build();
        ResponseEntity<String> resp = rt.getForEntity(
                local("/v1/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"), String.class);

        assertThat(resp.getStatusCode().value()).isEqualTo(200);
        assertThat(resp.getBody()).contains("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf");
        assertThat(CALLS.peek().path).isEqualTo("/v1/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf");
    }

    @Test
    void chatCompletionsBlockingForwardsBodyAndPreservesContentType() {
        CALLS.clear();
        CURRENT.set((ex, body) -> {
            // echo upstream response with custom marker header so we can verify header propagation
            ex.getResponseHeaders().add("X-Juno-Test", "marker");
            sendJson(ex, 200,
                    "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\","
                            + "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"hi\"}}]}");
        });

        String requestBody = "{\"model\":\"tinyllama.gguf\","
                + "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";

        RestTemplate rt = restTemplateBuilder.build();
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        ResponseEntity<String> resp = rt.exchange(local("/v1/chat/completions"), HttpMethod.POST,
                new HttpEntity<>(requestBody, headers), String.class);

        assertThat(resp.getStatusCode().value()).isEqualTo(200);
        assertThat(resp.getBody()).contains("chat.completion");
        assertThat(resp.getHeaders().getFirst("X-Juno-Test")).isEqualTo("marker");

        RecordedRequest call = CALLS.peek();
        assertThat(call).isNotNull();
        assertThat(call.method).isEqualTo("POST");
        assertThat(call.path).isEqualTo("/v1/chat/completions");
        assertThat(call.body).contains("\"model\":\"tinyllama.gguf\"");
    }

    @Test
    void chatCompletionsSseStreamsThroughUntouched() {
        CALLS.clear();
        CURRENT.set((ex, body) -> {
            ex.getResponseHeaders().set("Content-Type", "text/event-stream");
            ex.sendResponseHeaders(200, 0);
            try (OutputStream out = ex.getResponseBody()) {
                out.write(("data: {\"delta\":\"hel\"}\n\n").getBytes(StandardCharsets.UTF_8));
                out.flush();
                out.write(("data: {\"delta\":\"lo\"}\n\n").getBytes(StandardCharsets.UTF_8));
                out.flush();
                out.write("data: [DONE]\n\n".getBytes(StandardCharsets.UTF_8));
                out.flush();
            } catch (IOException ignored) {
                // client may have already disconnected
            }
        });

        RestTemplate rt = restTemplateBuilder.build();
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        ResponseEntity<String> resp = rt.exchange(local("/v1/chat/completions"), HttpMethod.POST,
                new HttpEntity<>("{\"stream\":true,\"messages\":[]}", headers), String.class);

        assertThat(resp.getStatusCode().value()).isEqualTo(200);
        assertThat(resp.getHeaders().getFirst("Content-Type")).startsWith("text/event-stream");
        assertThat(resp.getBody())
                .contains("data: {\"delta\":\"hel\"}")
                .contains("data: {\"delta\":\"lo\"}")
                .contains("data: [DONE]");
    }

    @Test
    void inferenceBlockingAndStreamBothForward() {
        CALLS.clear();
        CURRENT.set((ex, body) -> {
            if (ex.getRequestURI().getPath().endsWith("/stream")) {
                ex.getResponseHeaders().set("Content-Type", "text/event-stream");
                ex.sendResponseHeaders(200, 0);
                try (OutputStream out = ex.getResponseBody()) {
                    out.write(("data: {\"token\":\"a\",\"isComplete\":false}\n\n")
                            .getBytes(StandardCharsets.UTF_8));
                    out.write(("data: {\"token\":\"\",\"isComplete\":true}\n\n")
                            .getBytes(StandardCharsets.UTF_8));
                } catch (IOException ignored) {
                }
            } else {
                sendJson(ex, 200, "{\"text\":\"native blocking ok\"}");
            }
        });

        RestTemplate rt = restTemplateBuilder.build();
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);

        ResponseEntity<String> blocking = rt.exchange(local("/v1/inference"), HttpMethod.POST,
                new HttpEntity<>("{\"prompt\":\"hi\"}", headers), String.class);
        ResponseEntity<String> streaming = rt.exchange(local("/v1/inference/stream"), HttpMethod.POST,
                new HttpEntity<>("{\"prompt\":\"hi\"}", headers), String.class);

        assertThat(blocking.getStatusCode().value()).isEqualTo(200);
        assertThat(blocking.getBody()).contains("native blocking ok");
        assertThat(streaming.getStatusCode().value()).isEqualTo(200);
        assertThat(streaming.getHeaders().getFirst("Content-Type")).startsWith("text/event-stream");
        assertThat(streaming.getBody()).contains("\"isComplete\":true");
    }

    private String local(String path) {
        return "http://localhost:" + port + path;
    }

    @FunctionalInterface
    private interface Handler {
        void handle(HttpExchange ex, String body) throws IOException;
    }

    private static void dispatch(HttpExchange ex) throws IOException {
        byte[] body = ex.getRequestBody().readAllBytes();
        CALLS.add(new RecordedRequest(
                ex.getRequestMethod(),
                ex.getRequestURI().getPath(),
                new String(body, StandardCharsets.UTF_8),
                List.copyOf(ex.getRequestHeaders().keySet())));
        try {
            CURRENT.get().handle(ex, new String(body, StandardCharsets.UTF_8));
        } finally {
            ex.close();
        }
    }

    private static void sendJson(HttpExchange ex, int status, String body) throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", "application/json");
        ex.sendResponseHeaders(status, bytes.length);
        try (OutputStream out = ex.getResponseBody()) {
            out.write(bytes);
        }
    }

    private record RecordedRequest(String method, String path, String body, List<String> headerNames) {}
}
