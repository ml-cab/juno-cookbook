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

import com.fasterxml.jackson.databind.ObjectMapper;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
@DisplayName("The router over HTTP, cache off, against stand-in Juno servers")
class RouterControllerTest {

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
		return "{\"model\":\"m\",\"stream\":" + stream + ",\"messages\":[{\"role\":\"system\",\"content\":\"be brief\"},"
				+ "{\"role\":\"user\",\"content\":" + quote(text) + "}]}";
	}

	static String quote(String s) {
		try {
			return new ObjectMapper().writeValueAsString(s);
		} catch (Exception e) {
			throw new IllegalStateException(e);
		}
	}

	HttpResponse<String> post(String path, String body) throws Exception {
		return HttpClient.newHttpClient().send(
				HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + path))
						.header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString(body))
						.build(),
				HttpResponse.BodyHandlers.ofString());
	}

	@Test
	@DisplayName("a held-out prompt of each topic is forwarded to that adapter's server, with the route in headers")
	void forwardsToTheAdapter() throws Exception {
		String[][] cases = { { "billing", "Can you send me a copy of the March invoice?" },
				{ "cooking", "What herbs go well with lamb?" }, { "hardware", "Can I add more RAM to my laptop?" } };
		for (String[] c : cases) {
			HttpResponse<String> r = post("/v1/chat/completions", chat(c[1], false));
			assertThat(r.statusCode()).isEqualTo(200);
			assertThat(r.body()).isEqualTo("{\"served_by\":\"" + c[0] + "\"}");
			assertThat(r.headers().firstValue("X-Juno-Adapter")).hasValue(c[0]);
			assertThat(Double.parseDouble(r.headers().firstValue("X-Juno-Adapter-Cosine").orElseThrow()))
					.isGreaterThanOrEqualTo(RouterProperties.DEFAULT_FLOOR);
			assertThat(r.headers().firstValue("X-Juno-Cache")).hasValue("off");
		}
	}

	@Test
	@DisplayName("an off-topic prompt goes to the base model's server")
	void offTopicToBase() throws Exception {
		int before = upstreams.calls.get(ProfileRouter.BASE).get();
		HttpResponse<String> r = post("/v1/chat/completions", chat("What is the capital of Australia?", false));
		assertThat(r.body()).isEqualTo("{\"served_by\":\"base\"}");
		assertThat(r.headers().firstValue("X-Juno-Adapter")).hasValue("base");
		assertThat(upstreams.calls.get(ProfileRouter.BASE).get()).isEqualTo(before + 1);
	}

	@Test
	@DisplayName("a streaming request is piped from the adapter's server")
	void streams() throws Exception {
		HttpResponse<String> r = post("/v1/chat/completions", chat("Why is my risotto gluey?", true));
		assertThat(r.statusCode()).isEqualTo(200);
		assertThat(r.headers().firstValue("Content-Type").orElse("")).startsWith("text/event-stream");
		assertThat(r.body()).contains("\"served_by\":\"cooking\"").contains("[DONE]");
	}

	@Test
	@DisplayName("/router/route shows the decision; bad bodies answer 400")
	void routeAndRefusals() throws Exception {
		HttpResponse<String> r = post("/router/route", "{\"text\":\"Should I buy an SSD or a hard drive for my PC?\"}");
		assertThat(r.statusCode()).isEqualTo(200);
		assertThat(new ObjectMapper().readTree(r.body()).path("adapter").asText()).as(r.body()).isEqualTo("hardware");
		assertThat(post("/v1/chat/completions", "not json").statusCode()).isEqualTo(400);
		assertThat(post("/v1/chat/completions", "{\"messages\":[{\"role\":\"system\",\"content\":\"x\"}]}")
				.statusCode()).isEqualTo(400);
	}
}
