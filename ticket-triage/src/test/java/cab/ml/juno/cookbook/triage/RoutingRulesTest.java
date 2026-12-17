package cab.ml.juno.cookbook.triage;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

/** The centroid router, the vote tally and the decision rule, on synthetic vectors and answers. */
class RoutingRulesTest {

	private static final List<String> LABELS = List.of("payment", "delivery", "account", "bug");

	private static float[] unit(float... v) {
		double n = 0;
		for (float x : v)
			n += x * x;
		float[] out = new float[v.length];
		for (int i = 0; i < v.length; i++)
			out[i] = (float) (v[i] / Math.sqrt(n));
		return out;
	}

	private static CentroidRouter router() {
		Map<String, List<float[]>> byQueue = new LinkedHashMap<>();
		byQueue.put("payment", List.of(unit(1, 0.1f, 0), unit(1, -0.1f, 0)));
		byQueue.put("delivery", List.of(unit(0, 1, 0.1f), unit(0, 1, -0.1f)));
		byQueue.put("bug", List.of(unit(0, 0, 1)));
		return CentroidRouter.train("enc-a", byQueue);
	}

	@Test
	void routesToTheNearestCentroidWithItsMargin() {
		CentroidRouter.Route r = router().route("enc-a", unit(0.9f, 0.3f, 0));
		assertThat(r.queue()).isEqualTo("payment");
		assertThat(r.cosine()).isGreaterThan(0.9);
		assertThat(r.margin()).isCloseTo(r.cosine() - 0.3 / Math.sqrt(0.9), org.assertj.core.data.Offset.offset(1e-3));
		assertThat(router().route("enc-a", unit(0.1f, 0.2f, 1)).queue()).isEqualTo("bug");
	}

	@Test
	void refusesVectorsOfAnotherModelOrSize() {
		assertThatThrownBy(() -> router().route("enc-b", unit(1, 0, 0))).isInstanceOf(IllegalArgumentException.class)
				.hasMessageContaining("enc-a").hasMessageContaining("enc-b");
		assertThatThrownBy(() -> router().route("enc-a", unit(1, 0))).isInstanceOf(IllegalArgumentException.class);
		assertThatThrownBy(() -> CentroidRouter.train("enc-a", Map.of("payment", List.of(unit(1, 0)), "bug", List.of())))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("bug");
	}

	@Test
	void voteNamesTheMajorityAndBreaksTiesByListedOrder() {
		Vote v = Vote.tally(List.of("bug", "payment", "bug", "account", "bug"), LABELS);
		assertThat(v.queue()).isEqualTo("bug");
		assertThat(v.agreeing()).isEqualTo(3);
		assertThat(v.agreement()).isEqualTo(0.6);
		assertThat(Vote.tally(List.of("bug", "delivery", "delivery", "bug"), LABELS).queue()).isEqualTo("delivery");
		assertThatThrownBy(() -> Vote.tally(List.of("refund"), LABELS)).isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	void ticketGoesToAPersonWhenTheVoteIsWeakOrDisagrees() {
		CentroidRouter.Route bug = new CentroidRouter.Route("bug", 0.7, 0.2);
		assertThat(TicketTriage.decide(bug, Vote.tally(List.of("bug", "bug", "bug", "payment", "account"), LABELS))
				.queue()).isEqualTo("bug");
		// two of five agree: below three
		assertThat(TicketTriage.decide(bug, Vote.tally(List.of("bug", "bug", "payment", "account", "delivery"), LABELS))
				.queue()).isEqualTo(TicketTriage.HUMAN);
		// a strong vote for another queue than the nearest examples
		TicketTriage.Decision d = TicketTriage.decide(bug,
				Vote.tally(List.of("payment", "payment", "payment", "payment", "bug"), LABELS));
		assertThat(d.queue()).isEqualTo(TicketTriage.HUMAN);
		assertThat(d.reason()).contains("payment").contains("bug");
	}
}
