package cab.ml.juno.cookbook.triage;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import cab.ml.juno.player.LoraDatasetReport;

/**
 * Triage on real models: all-minilm-l6-v2 for the router, duplicates and topics, the default chat model
 * (TinyLlama 1.1B Chat) for the vote. Fixture: 4 queues, 10 labelled and 10 held-out tickets each, and a batch
 * with planted duplicates.
 */
@Timeout(value = 6, unit = TimeUnit.MINUTES)
class TicketTriageTest {

	/** At least 95% of the held-out tickets (38 of 40) routed right by the nearest examples. */
	static final int ROUTING_BAR = 38;
	static final long SEED = 7;

	private static TicketTriage triage;
	private static List<TicketFiles.Labelled> held;

	@BeforeAll
	static void open() throws Exception {
		List<TicketFiles.Labelled> all = TicketFiles.labelled(resource("labelled.tsv"));
		triage = TicketTriage.open(TicketTriage.DEFAULT_EMBEDDING, TestModel.path(), TicketTriage.SUPPORT_QUEUES);
		Map<String, List<String>> train = new LinkedHashMap<>();
		for (TicketFiles.Labelled t : all)
			if (!t.held())
				train.computeIfAbsent(t.queue(), q -> new ArrayList<>()).add(t.text());
		triage.learn(train);
		held = all.stream().filter(TicketFiles.Labelled::held).toList();
	}

	@AfterAll
	static void close() {
		if (triage != null)
			triage.close();
	}

	static Path resource(String name) throws Exception {
		return Path.of(TicketTriageTest.class.getResource("/tickets/" + name).toURI());
	}

	@Test
	void nearestExamplesRouteTheHeldOutTickets() {
		int right = 0;
		for (TicketFiles.Labelled t : held) {
			CentroidRouter.Route r = triage.route(t.text());
			if (r.queue().equals(t.queue()))
				right++;
			else
				System.out.printf("routing miss: %s -> %s (cosine %.3f, margin %.3f): %s%n", t.queue(), r.queue(),
						r.cosine(), r.margin(), t.text());
		}
		System.out.printf("routing: %d of %d held-out tickets%n", right, held.size());
		assertThat(held).hasSize(40);
		assertThat(right).isGreaterThanOrEqualTo(ROUTING_BAR);
	}

	@Test
	void batchReportFindsThePlantedDuplicatesAndListsTopics() throws Exception {
		List<String> batch = TicketFiles.batch(resource("batch.txt"));
		LoraDatasetReport report = triage.batch(batch);
		Set<String> pairs = new TreeSet<>();
		for (LoraDatasetReport.Pair p : report.duplicates())
			pairs.add(p.first() + "-" + p.second());
		// 0-based: tickets 1, 3, 9 / 4, 12 / 6, 14 of the file
		assertThat(pairs).isEqualTo(new TreeSet<>(Set.of("0-2", "0-8", "2-8", "3-11", "5-13")));
		int covered = 0;
		for (LoraDatasetReport.Cluster c : report.clusters()) {
			covered += c.size();
			System.out.printf("topic of %d: %s%n", c.size(), batch.get(c.representative()));
		}
		assertThat(covered).isEqualTo(batch.size());
		assertThat(report.clusters()).hasSize(TicketTriage.SUPPORT_QUEUES.size());
	}

	@Test
	void everyAnswerIsAQueueAndWeakOrDisagreeingVotesGoToAPerson() {
		int voteRight = 0, human = 0, routedRight = 0;
		for (TicketFiles.Labelled t : held) {
			TicketTriage.Decision d = triage.triage(t.text(), SEED);
			// the bias held: every answer is a queue name (GenerativeClassifier refuses anything else)
			assertThat(d.vote().answers()).hasSize(TicketTriage.VOTES)
					.allMatch(a -> TicketTriage.SUPPORT_QUEUES.containsKey(a));
			if (d.vote().queue().equals(t.queue()))
				voteRight++;
			if (d.queue().equals(TicketTriage.HUMAN)) {
				human++;
				assertThat(d.vote().agreeing() < TicketTriage.MIN_AGREEING || !d.vote().queue().equals(d.route().queue()))
						.isTrue();
			} else {
				assertThat(d.queue()).isEqualTo(d.vote().queue()).isEqualTo(d.route().queue());
				assertThat(d.vote().agreeing()).isGreaterThanOrEqualTo(TicketTriage.MIN_AGREEING);
				if (d.queue().equals(t.queue()))
					routedRight++;
			}
		}
		System.out.printf("vote right on %d of %d; to a person %d; sent to a queue %d, right %d%n", voteRight,
				held.size(), human, held.size() - human, routedRight);
	}

	@Test
	void voteIsReproducibleChoiceByChoice() {
		String ticket = held.get(0).text();
		Vote v = triage.classifier().vote(ticket, TicketTriage.VOTES, 42);
		for (int i = 0; i < TicketTriage.VOTES; i++)
			assertThat(v.answers().get(i)).as("choice %d", i).isEqualTo(triage.classifier().classify(ticket, 42 + i));
		assertThat(triage.classifier().vote(ticket, TicketTriage.VOTES, 42)).isEqualTo(v);
	}

	@Test
	void refusesAQueueNameOfSeveralTokens() {
		Map<String, String> queues = new LinkedHashMap<>(TicketTriage.SUPPORT_QUEUES);
		queues.put("billing", "invoices");
		assertThatThrownBy(() -> new GenerativeClassifier(triage.chat(), queues))
				.isInstanceOf(IllegalArgumentException.class).hasMessageContaining("billing");
	}
}
