package cab.ml.juno.cookbook.router;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.player.LoraProfile;

@DisplayName("Routing by adapter profile (all-MiniLM-L6-v2, three fixture adapters)")
class ProfileRouterTest {

	@TempDir
	static Path dir;

	static ProfileRouter router(double floor) throws Exception {
		return new ProfileRouter(RouterFixtures.readProfiles(RouterFixtures.writeProfiles(dir)),
				RouterFixtures.embedder(), floor);
	}

	@Test
	@DisplayName("held-out prompts: at least 27 of 30 reach their adapter at the default floor")
	void heldOutAccuracy() throws Exception {
		ProfileRouter r = router(RouterProperties.DEFAULT_FLOOR);
		int right = 0;
		for (String[] row : RouterFixtures.heldOut()) {
			ProfileRouter.Route route = r.route(row[1]);
			System.out.printf("ROUTE %-8s -> %-8s %.3f %s  %s%n", row[0], route.adapter(), route.cosine(),
					route.scores(), row[1]);
			if (route.adapter().equals(row[0]))
				right++;
		}
		System.out.println("ROUTED RIGHT " + right + " of 30");
		assertThat(right).isGreaterThanOrEqualTo(27);
	}

	@Test
	@DisplayName("held-out prompts: without a floor, the nearest profile is the right adapter for every one")
	void nearestProfileIsRight() throws Exception {
		ProfileRouter r = router(-1);
		for (String[] row : RouterFixtures.heldOut())
			assertThat(r.route(row[1]).adapter()).as(row[1]).isEqualTo(row[0]);
	}

	@Test
	@DisplayName("off-topic prompts fall back to the base model below the floor")
	void offTopicFallsBack() throws Exception {
		ProfileRouter r = router(RouterProperties.DEFAULT_FLOOR);
		int base = 0;
		for (String p : RouterFixtures.offTopic()) {
			ProfileRouter.Route route = r.route(p);
			System.out.printf("OFFTOPIC -> %-8s %.3f %s  %s%n", route.adapter(), route.cosine(), route.scores(), p);
			if (route.isBase())
				base++;
		}
		assertThat(base).isEqualTo(RouterFixtures.offTopic().size());
	}

	@Test
	@DisplayName("a profile from another embedding model is refused, among the profiles or against the encoder")
	void refusesOtherEncoders() throws Exception {
		Map<String, LoraProfile> profiles = RouterFixtures.readProfiles(RouterFixtures.writeProfiles(dir));
		LoraProfile billing = profiles.get("billing");
		LoraProfile foreign = new LoraProfile("bge-small-en-v1.5", "bge-small-en-v1.5-q8_0.gguf", "",
				billing.exampleCount(), billing.centroid(), billing.spreadMean(), billing.spreadP10());
		Map<String, LoraProfile> mixed = new LinkedHashMap<>(profiles);
		mixed.put("foreign", foreign);
		assertThatThrownBy(() -> new ProfileRouter(mixed, RouterFixtures.embedder(), 0.3))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("foreign")
				.hasMessageContaining("bge-small-en-v1.5");
		assertThatThrownBy(() -> new ProfileRouter(Map.of("foreign", foreign), RouterFixtures.embedder(), 0.3))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("all-minilm-l6-v2");
		assertThatThrownBy(() -> new ProfileRouter(Map.of("base", billing), RouterFixtures.embedder(), 0.3))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("base");
		assertThatThrownBy(() -> new ProfileRouter(Map.of(), RouterFixtures.embedder(), 0.3))
				.isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	@DisplayName("a prompt is routed on its first 200 words")
	void longPrompt() {
		String text = "word ".repeat(500);
		assertThat(ProfileRouter.firstWords(text).split(" ")).hasSize(200);
		assertThat(ProfileRouter.firstWords(" a  b ")).isEqualTo("a  b");
		assertThat(List.of(ProfileRouter.firstWords("x"))).containsExactly("x");
	}
}
