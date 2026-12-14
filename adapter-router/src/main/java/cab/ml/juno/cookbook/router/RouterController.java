package cab.ml.juno.cookbook.router;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;

import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.StreamingResponseBody;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

/**
 * {@code POST /v1/chat/completions}: routes on the last user message and forwards the request to the Juno server
 * of the chosen adapter (or the base model's) unchanged; with {@code router.routing=per-request} to the one
 * {@code --lora-serve} server, naming the adapter in {@code x_juno_loras} (nothing for the base model). Every answer says where it went: {@code X-Juno-Adapter}
 * (the adapter, or {@code base}), {@code X-Juno-Adapter-Cosine}, {@code X-Juno-Cache} ({@code hit}, {@code miss}
 * or {@code off}). Streaming requests are piped and never cached.
 *
 * <p>{@code POST /router/route} with {@code {"text": "..."}} shows the decision without calling a model.
 */
@RestController
public class RouterController {

	private final ProfileRouter router;
	private final Map<String, URI> upstreams;
	private final SemanticCache cache;
	private final HttpClient http;
	private final RouterProperties props;
	private final ObjectMapper json = new ObjectMapper();

	public RouterController(ProfileRouter router, Map<String, URI> routeUpstreams, SemanticCache cache,
			HttpClient routerHttpClient, RouterProperties props) {
		this.router = router;
		this.upstreams = routeUpstreams;
		this.cache = cache;
		this.http = routerHttpClient;
		this.props = props;
	}

	@PostMapping(path = "/router/route", consumes = MediaType.APPLICATION_JSON_VALUE)
	public ResponseEntity<Map<String, Object>> route(@RequestBody Map<String, String> body) {
		String text = body == null ? null : body.get("text");
		if (text == null || text.isBlank())
			return ResponseEntity.badRequest().body(Map.of("error", "text is required"));
		ProfileRouter.Route r = router.route(text);
		Map<String, Object> out = new LinkedHashMap<>();
		out.put("adapter", r.adapter());
		out.put("cosine", r.cosine());
		out.put("floor", router.floor());
		out.put("scores", r.scores());
		return ResponseEntity.ok(out);
	}

	@PostMapping(path = "/v1/chat/completions")
	public ResponseEntity<StreamingResponseBody> chat(@RequestBody(required = false) byte[] body) {
		JsonNode request;
		try {
			request = body == null ? null : json.readTree(body);
		} catch (IOException e) {
			request = null;
		}
		if (request == null || !request.isObject())
			return error(HttpStatus.BAD_REQUEST, "the body must be a chat completions JSON object");
		String text = lastUserText(request.path("messages"));
		if (text == null)
			return error(HttpStatus.BAD_REQUEST, "messages needs a user message with text content to route on");
		if (request.has("x_juno_loras"))
			return error(HttpStatus.BAD_REQUEST, "x_juno_loras is chosen by the router; leave it out");

		ProfileRouter.Route route = router.route(text);
		boolean stream = request.path("stream").asBoolean(false);
		boolean caching = cache.enabled() && !stream;
		if (caching) {
			Optional<SemanticCache.Answer> hit = cache.find(route.adapter(), route.vector());
			if (hit.isPresent())
				return answer(route, "hit", hit.get().status(), hit.get().contentType(), hit.get().body());
		}

		URI target = upstreams.get(route.adapter()).resolve("/v1/chat/completions");
		byte[] forwarded = body;
		if (props.perRequest() && !route.isBase()) {
			// one Juno server serves every adapter (--lora-serve): name the chosen one
			((com.fasterxml.jackson.databind.node.ObjectNode) request).putArray("x_juno_loras").addObject()
					.put("name", route.adapter());
			try {
				forwarded = json.writeValueAsBytes(request);
			} catch (IOException e) {
				return error(HttpStatus.INTERNAL_SERVER_ERROR, "could not write the request: " + e.getMessage());
			}
		}
		HttpRequest fwd = HttpRequest.newBuilder(target).timeout(props.requestTimeout())
				.header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofByteArray(forwarded))
				.build();
		String cacheState = caching ? "miss" : "off";
		try {
			if (stream) {
				HttpResponse<InputStream> up = http.send(fwd, HttpResponse.BodyHandlers.ofInputStream());
				StreamingResponseBody pipe = out -> {
					try (InputStream in = up.body()) {
						byte[] buf = new byte[8192];
						for (int n; (n = in.read(buf)) > 0;) {
							out.write(buf, 0, n);
							out.flush();
						}
					}
				};
				return ResponseEntity.status(up.statusCode()).headers(routeHeaders(route, cacheState,
						up.headers().firstValue("content-type").orElse("text/event-stream"))).body(pipe);
			}
			HttpResponse<byte[]> up = http.send(fwd, HttpResponse.BodyHandlers.ofByteArray());
			String type = up.headers().firstValue("content-type").orElse(MediaType.APPLICATION_JSON_VALUE);
			if (caching && up.statusCode() == 200)
				cache.put(route.adapter(), route.vector(), new SemanticCache.Answer(200, type, up.body()));
			return answer(route, cacheState, up.statusCode(), type, up.body());
		} catch (IOException e) {
			return error(HttpStatus.BAD_GATEWAY, "the Juno server for " + route.adapter() + " at " + target
					+ " is unreachable: " + e.getMessage());
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
			return error(HttpStatus.SERVICE_UNAVAILABLE, "interrupted while forwarding");
		}
	}

	/** The text of the last {@code user} message: a string, or the {@code text} parts of a content array. */
	static String lastUserText(JsonNode messages) {
		if (!messages.isArray())
			return null;
		for (int i = messages.size() - 1; i >= 0; i--) {
			JsonNode m = messages.get(i);
			if (!"user".equals(m.path("role").asText()))
				continue;
			JsonNode c = m.path("content");
			if (c.isTextual())
				return c.asText().isBlank() ? null : c.asText();
			if (c.isArray()) {
				StringBuilder sb = new StringBuilder();
				for (JsonNode part : c)
					if ("text".equals(part.path("type").asText()))
						sb.append(sb.length() > 0 ? " " : "").append(part.path("text").asText());
				return sb.toString().isBlank() ? null : sb.toString();
			}
			return null;
		}
		return null;
	}

	private ResponseEntity<StreamingResponseBody> answer(ProfileRouter.Route route, String cacheState, int status,
			String contentType, byte[] bytes) {
		return ResponseEntity.status(status).headers(routeHeaders(route, cacheState, contentType))
				.body(out -> out.write(bytes));
	}

	private static HttpHeaders routeHeaders(ProfileRouter.Route route, String cacheState, String contentType) {
		HttpHeaders h = new HttpHeaders();
		h.set(HttpHeaders.CONTENT_TYPE, contentType);
		h.set("X-Juno-Adapter", route.adapter());
		h.set("X-Juno-Adapter-Cosine", String.format(Locale.ROOT, "%.4f", route.cosine()));
		h.set("X-Juno-Cache", cacheState);
		return h;
	}

	private ResponseEntity<StreamingResponseBody> error(HttpStatus status, String message) {
		byte[] bytes;
		try {
			bytes = json.writeValueAsBytes(Map.of("error", Map.of("message", message, "type", "router_error")));
		} catch (IOException e) {
			bytes = new byte[0];
		}
		byte[] b = bytes;
		return ResponseEntity.status(status).contentType(MediaType.APPLICATION_JSON).body(out -> out.write(b));
	}
}
