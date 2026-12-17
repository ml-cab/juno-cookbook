package cab.ml.juno.cookbook.router;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.sun.net.httpserver.HttpServer;

/**
 * router.routing=per-request: every request goes to the one Juno server started with --lora-serve, and the routed
 * adapter travels in x_juno_loras (nothing for the base model). A stand-in Juno server records the bodies.
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT, properties = "router.routing=per-request")
@DisplayName("The router, per-request mode, against one stand-in --lora-serve server")
class RouterPerRequestTest {

	static HttpServer serve;
	static final List<String> BODIES = new CopyOnWriteArrayList<>();
	static final ObjectMapper JSON = new ObjectMapper();

	@LocalServerPort
	int port;

	@DynamicPropertySource
	static void wire(DynamicPropertyRegistry r) throws Exception {
		serve = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
		serve.createContext("/v1/chat/completions", ex -> {
			BODIES.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
			byte[] out = "{\"served_by\":\"one\"}".getBytes();
			ex.getResponseHeaders().set("Content-Type", "application/json");
			ex.sendResponseHeaders(200, out.length);
			try (OutputStream o = ex.getResponseBody()) {
				o.write(out);
			}
		});
		serve.start();
		Map<String, Path> profiles = RouterFixtures.writeProfiles(Files.createTempDirectory("per-request"));
		int k = 0;
		for (String a : RouterFixtures.ADAPTERS) {
			int i = k++;
			r.add("router.adapters[" + i + "].name", () -> a);
			r.add("router.adapters[" + i + "].profile", () -> profiles.get(a).toString());
		}
		r.add("router.serve-url", () -> "http://127.0.0.1:" + serve.getAddress().getPort());
	}

	@AfterAll
	static void stop() {
		serve.stop(0);
	}

	HttpResponse<String> post(String body) throws Exception {
		return HttpClient.newHttpClient().send(
				HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + "/v1/chat/completions"))
						.header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString(body))
						.build(),
				HttpResponse.BodyHandlers.ofString());
	}

	JsonNode lastForwarded() throws Exception {
		return JSON.readTree(BODIES.get(BODIES.size() - 1));
	}

	@Test
	@DisplayName("an adapter route names the adapter in x_juno_loras; the base route sends none; a client field is refused")
	void namesTheAdapter() throws Exception {
		HttpResponse<String> r = post(RouterControllerTest.chat("What herbs go well with lamb?", false));
		assertThat(r.statusCode()).isEqualTo(200);
		assertThat(r.headers().firstValue("X-Juno-Adapter")).hasValue("cooking");
		JsonNode f = lastForwarded();
		assertThat(f.path("x_juno_loras").get(0).path("name").asText()).isEqualTo("cooking");
		assertThat(f.path("messages").get(1).path("content").asText()).isEqualTo("What herbs go well with lamb?");

		post(RouterControllerTest.chat("What is the capital of Australia?", false));
		assertThat(lastForwarded().has("x_juno_loras")).isFalse();

		int before = BODIES.size();
		HttpResponse<String> own = post("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
				+ "\"x_juno_loras\":[{\"name\":\"billing\"}]}");
		assertThat(own.statusCode()).isEqualTo(400);
		assertThat(BODIES).hasSize(before);
	}
}
