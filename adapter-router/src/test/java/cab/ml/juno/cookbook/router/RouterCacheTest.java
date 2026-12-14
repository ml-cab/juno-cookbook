package cab.ml.juno.cookbook.router;

import static org.assertj.core.api.Assertions.assertThat;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT,
		properties = "router.cache-threshold=0.9")
@DisplayName("The router with the semantic answer cache on (cosine >= 0.9)")
class RouterCacheTest {

	static StubUpstreams upstreams;

	@LocalServerPort
	int port;

	@DynamicPropertySource
	static void wire(DynamicPropertyRegistry r) throws Exception {
		upstreams = new StubUpstreams();
		upstreams.register(r);
	}

	@AfterAll
	static void stop() {
		upstreams.stop();
	}

	static String chat(String text, boolean stream) {
		return RouterControllerTest.chat(text, stream);
	}

	HttpResponse<String> post(String path, String body) throws Exception {
		return HttpClient.newHttpClient().send(
				HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + path))
						.header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString(body))
						.build(),
				HttpResponse.BodyHandlers.ofString());
	}

	@Test
	@DisplayName("a rephrased prompt is answered from the cache; another topic and a stream are not")
	void cacheHitAndMiss() throws Exception {
		int billing = upstreams.calls.get("billing").get();
		HttpResponse<String> first = post("/v1/chat/completions",
				chat("How do I update the credit card on my account?", false));
		assertThat(first.headers().firstValue("X-Juno-Cache")).hasValue("miss");
		HttpResponse<String> again = post("/v1/chat/completions",
				chat("How can I update the credit card on my account?", false));
		assertThat(again.headers().firstValue("X-Juno-Cache")).hasValue("hit");
		assertThat(again.body()).isEqualTo(first.body());
		assertThat(upstreams.calls.get("billing").get()).isEqualTo(billing + 1);

		HttpResponse<String> other = post("/v1/chat/completions", chat("Why is my invoice in euros?", false));
		assertThat(other.headers().firstValue("X-Juno-Cache")).hasValue("miss");
		HttpResponse<String> stream = post("/v1/chat/completions",
				chat("How can I update the credit card on my account?", true));
		assertThat(stream.headers().firstValue("X-Juno-Cache")).hasValue("off");
	}
}
