package cab.ml.juno.cookbook.router;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import com.fasterxml.jackson.databind.ObjectMapper;

@DisplayName("Answer cache, routing mode and request parsing")
class SemanticCacheAndRequestTest {

	static float[] v(float... x) {
		return x;
	}

	@Test
	@DisplayName("cache: same route and cosine at the threshold hit; another route misses; oldest entry evicted")
	void cache() {
		SemanticCache c = new SemanticCache(0.9, 2);
		SemanticCache.Answer a = new SemanticCache.Answer(200, "application/json", "{}".getBytes());
		c.put("billing", v(1, 0), a);
		assertThat(c.find("billing", v(0.95f, 0.31224990f))).contains(a); // cosine 0.95
		assertThat(c.find("billing", v(0.8f, 0.6f))).isEmpty();
		assertThat(c.find("cooking", v(1, 0))).isEmpty();
		c.put("billing", v(0, 1), a);
		c.put("billing", v(-1, 0), a);
		assertThat(c.size()).isEqualTo(2);
		assertThat(c.find("billing", v(1, 0))).isEmpty();
		assertThat(new SemanticCache(0, 10).enabled()).isFalse();
		assertThatThrownBy(() -> new SemanticCache(1.5, 10)).hasMessageContaining("router.cache-threshold");
	}

	@Test
	@DisplayName("routing mode: processes and per-request (which needs router.serve-url); anything else refused")
	void routingMode() {
		RouterProperties p = new RouterProperties();
		p.requireRouting();
		p.setRouting("per-request");
		assertThatThrownBy(p::requireRouting).hasMessageContaining("router.serve-url");
		p.setServeUrl(java.net.URI.create("http://localhost:9"));
		p.requireRouting();
		p.setRouting("sharded");
		assertThatThrownBy(p::requireRouting).hasMessageContaining("router.routing=sharded")
				.hasMessageContaining("per-request");
	}

	@Test
	@DisplayName("the last user message is routed on: string content or text parts")
	void lastUserText() throws Exception {
		ObjectMapper m = new ObjectMapper();
		assertThat(RouterController.lastUserText(m.readTree(
				"[{\"role\":\"user\",\"content\":\"first\"},{\"role\":\"assistant\",\"content\":\"x\"},"
						+ "{\"role\":\"user\",\"content\":\"second\"}]"))).isEqualTo("second");
		assertThat(RouterController.lastUserText(m.readTree(
				"[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"image_url\"},"
						+ "{\"type\":\"text\",\"text\":\"b\"}]}]"))).isEqualTo("a b");
		assertThat(RouterController.lastUserText(m.readTree("[{\"role\":\"system\",\"content\":\"s\"}]"))).isNull();
		assertThat(RouterController.lastUserText(m.readTree("{}"))).isNull();
	}
}
