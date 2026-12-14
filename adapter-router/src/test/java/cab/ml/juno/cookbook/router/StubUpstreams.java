package cab.ml.juno.cookbook.router;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

import org.springframework.test.context.DynamicPropertyRegistry;

import com.sun.net.httpserver.HttpServer;

/**
 * In-process stand-ins for the Juno servers: one per fixture adapter and one for the base model. Each answers
 * {@code /v1/chat/completions} with {@code {"served_by": "<name>"}} (an SSE stream when the request asks for one)
 * and counts its calls.
 */
final class StubUpstreams {

	final Map<String, HttpServer> servers = new LinkedHashMap<>();
	final Map<String, AtomicInteger> calls = new ConcurrentHashMap<>();
	final Map<String, Path> profiles;

	StubUpstreams() throws Exception {
		Path dir = Files.createTempDirectory("adapter-router");
		profiles = RouterFixtures.writeProfiles(dir);
		for (String name : new String[] { "billing", "cooking", "hardware", ProfileRouter.BASE })
			start(name);
	}

	private void start(String name) throws IOException {
		HttpServer s = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
		calls.put(name, new AtomicInteger());
		s.createContext("/v1/chat/completions", ex -> {
			calls.get(name).incrementAndGet();
			String req = new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
			boolean stream = req.replace(" ", "").contains("\"stream\":true");
			byte[] out = stream ? ("data: {\"served_by\":\"" + name + "\"}\n\ndata: [DONE]\n\n").getBytes()
					: ("{\"served_by\":\"" + name + "\"}").getBytes();
			ex.getResponseHeaders().set("Content-Type", stream ? "text/event-stream" : "application/json");
			ex.sendResponseHeaders(200, out.length);
			try (OutputStream o = ex.getResponseBody()) {
				o.write(out);
			}
		});
		s.start();
		servers.put(name, s);
	}

	void register(DynamicPropertyRegistry r) {
		int i = 0;
		for (String a : RouterFixtures.ADAPTERS) {
			int k = i++;
			r.add("router.adapters[" + k + "].name", () -> a);
			r.add("router.adapters[" + k + "].profile", () -> profiles.get(a).toString());
			r.add("router.adapters[" + k + "].url", () -> url(a));
		}
		r.add("router.base-url", () -> url(ProfileRouter.BASE));
	}

	String url(String name) {
		return "http://127.0.0.1:" + servers.get(name).getAddress().getPort();
	}

	void stop() {
		servers.values().forEach(s -> s.stop(0));
	}
}
