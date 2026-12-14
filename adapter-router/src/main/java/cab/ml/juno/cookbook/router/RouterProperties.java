package cab.ml.juno.cookbook.router;

import java.net.URI;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;

import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * {@code router.*} in {@code application.properties}:
 *
 * <pre>
 * router.routing=processes          (or per-request, with router.serve-url)
 * router.encoder=all-minilm-l6-v2
 * router.floor=0.27
 * router.cache-threshold=0
 * router.base-url=http://localhost:8081
 * router.adapters[0].name=billing
 * router.adapters[0].profile=/adapters/billing.profile.json
 * router.adapters[0].url=http://localhost:8082
 * </pre>
 */
@ConfigurationProperties(prefix = "router")
public class RouterProperties {

	/**
	 * The routing modes: {@code processes} forwards to each adapter's own Juno server; {@code per-request} forwards
	 * every request to one Juno server started with {@code --lora-serve} and names the adapter in
	 * {@code x_juno_loras}.
	 */
	public static final List<String> ROUTING_MODES = List.of("processes", "per-request");

	/**
	 * Below this cosine to every adapter's centroid, the base model answers. Measured with all-MiniLM-L6-v2 on the
	 * module's fixture (the README): held-out prompts of the adapters' topics 0.21 to 0.60, off-topic prompts
	 * 0.11 to 0.26. Another embedding model or other adapters need their own measurement.
	 */
	public static final double DEFAULT_FLOOR = 0.27;

	/** One adapter: its name, its profile file and the Juno server that serves it. */
	public static class Adapter {
		private String name;
		private Path profile;
		private URI url;

		public String getName() {
			return name;
		}

		public void setName(String name) {
			this.name = name;
		}

		public Path getProfile() {
			return profile;
		}

		public void setProfile(Path profile) {
			this.profile = profile;
		}

		public URI getUrl() {
			return url;
		}

		public void setUrl(URI url) {
			this.url = url;
		}
	}

	private String routing = "processes";
	private String encoder = "all-minilm-l6-v2";
	private double floor = DEFAULT_FLOOR;
	private double cacheThreshold = 0;
	private int cacheEntries = 1000;
	private URI baseUrl = URI.create("http://localhost:8081");
	private URI serveUrl;
	private List<Adapter> adapters = new ArrayList<>();
	private long connectTimeoutMs = 5_000;
	private long requestTimeoutMs = 300_000;

	/**
	 * @throws IllegalArgumentException naming {@code router.routing} when the mode is not offered, or
	 *                                  {@code router.serve-url} when per-request routing has none
	 */
	public void requireRouting() {
		if (!ROUTING_MODES.contains(routing))
			throw new IllegalArgumentException("router.routing=" + routing + " is not offered; use one of "
					+ ROUTING_MODES);
		if (perRequest() && serveUrl == null)
			throw new IllegalArgumentException("router.routing=per-request needs router.serve-url: the Juno server "
					+ "started with --lora-serve name=path,... for every adapter");
	}

	public boolean perRequest() {
		return "per-request".equals(routing);
	}

	/** Per-request routing: the one Juno server that serves every adapter by name (--lora-serve). */
	public URI getServeUrl() {
		return serveUrl;
	}

	public void setServeUrl(URI serveUrl) {
		this.serveUrl = serveUrl;
	}

	public String getRouting() {
		return routing;
	}

	public void setRouting(String routing) {
		this.routing = routing;
	}

	public String getEncoder() {
		return encoder;
	}

	public void setEncoder(String encoder) {
		this.encoder = encoder;
	}

	public double getFloor() {
		return floor;
	}

	public void setFloor(double floor) {
		this.floor = floor;
	}

	/** Cosine at or above which a cached answer is returned for the same route; 0 turns the cache off. */
	public double getCacheThreshold() {
		return cacheThreshold;
	}

	public void setCacheThreshold(double cacheThreshold) {
		this.cacheThreshold = cacheThreshold;
	}

	public int getCacheEntries() {
		return cacheEntries;
	}

	public void setCacheEntries(int cacheEntries) {
		this.cacheEntries = cacheEntries;
	}

	public URI getBaseUrl() {
		return baseUrl;
	}

	public void setBaseUrl(URI baseUrl) {
		this.baseUrl = baseUrl;
	}

	public List<Adapter> getAdapters() {
		return adapters;
	}

	public void setAdapters(List<Adapter> adapters) {
		this.adapters = adapters;
	}

	public long getConnectTimeoutMs() {
		return connectTimeoutMs;
	}

	public void setConnectTimeoutMs(long connectTimeoutMs) {
		this.connectTimeoutMs = connectTimeoutMs;
	}

	public long getRequestTimeoutMs() {
		return requestTimeoutMs;
	}

	public void setRequestTimeoutMs(long requestTimeoutMs) {
		this.requestTimeoutMs = requestTimeoutMs;
	}

	public Duration connectTimeout() {
		return Duration.ofMillis(connectTimeoutMs);
	}

	public Duration requestTimeout() {
		return Duration.ofMillis(requestTimeoutMs);
	}
}
