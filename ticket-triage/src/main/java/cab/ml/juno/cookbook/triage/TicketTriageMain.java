package cab.ml.juno.cookbook.triage;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import cab.ml.juno.player.LoraDatasetReport;
import cab.ml.juno.player.models.ModelStore;

/**
 * Triage a batch from the command line:
 *
 * <pre>
 * TicketTriageMain --labelled labelled.tsv --batch batch.txt [--chat model.gguf] [--embedding id] [--seed s]
 * </pre>
 *
 * Learns the queues from the {@code train} lines of the labelled file, prints each batch ticket's queue (or
 * {@code human}) with the router's cosine and the vote, then the near-duplicates and the topics of the batch,
 * and the time each part took. Without {@code --chat}, the default chat model of Juno's list.
 */
public final class TicketTriageMain {

	private TicketTriageMain() {
	}

	public static void main(String[] args) throws Exception {
		Map<String, String> a = new LinkedHashMap<>();
		for (int i = 0; i + 1 < args.length; i += 2)
			a.put(args[i], args[i + 1]);
		if (!a.containsKey("--labelled") || !a.containsKey("--batch")) {
			System.err.println("usage: TicketTriageMain --labelled <file.tsv> --batch <file.txt> [--chat <model.gguf>]"
					+ " [--embedding <id>] [--seed <n>]");
			System.exit(2);
		}
		Path chat = a.containsKey("--chat") ? Path.of(a.get("--chat")) : ModelStore.open().ensureDefault(System.out);
		long seed = Long.parseLong(a.getOrDefault("--seed", "7"));
		Map<String, List<String>> train = new LinkedHashMap<>();
		for (TicketFiles.Labelled t : TicketFiles.labelled(Path.of(a.get("--labelled"))))
			if (!t.held())
				train.computeIfAbsent(t.queue(), q -> new ArrayList<>()).add(t.text());
		List<String> batch = TicketFiles.batch(Path.of(a.get("--batch")));

		try (TicketTriage triage = TicketTriage.open(a.getOrDefault("--embedding", TicketTriage.DEFAULT_EMBEDDING),
				chat, TicketTriage.SUPPORT_QUEUES)) {
			long t0 = System.nanoTime();
			triage.learn(train);
			long t1 = System.nanoTime();
			long routeNs = 0, voteNs = 0;
			for (String ticket : batch) {
				long s = System.nanoTime();
				CentroidRouter.Route route = triage.route(ticket);
				long m = System.nanoTime();
				Vote vote = triage.classifier().vote(ticket, TicketTriage.VOTES, seed);
				long e = System.nanoTime();
				routeNs += m - s;
				voteNs += e - m;
				TicketTriage.Decision d = TicketTriage.decide(route, vote);
				System.out.printf("%-8s  nearest %-8s %.2f  vote %s %d/%d  %s%n", d.queue(), route.queue(),
						route.cosine(), vote.queue(), vote.agreeing(), vote.answers().size(), ticket);
			}
			long t2 = System.nanoTime();
			LoraDatasetReport report = triage.batch(batch);
			long t3 = System.nanoTime();
			System.out.println();
			for (LoraDatasetReport.Pair p : report.duplicates())
				System.out.printf("duplicate %.3f: \"%s\" / \"%s\"%n", p.cosine(), batch.get(p.first()),
						batch.get(p.second()));
			for (LoraDatasetReport.Cluster c : report.clusters())
				System.out.printf("topic of %d: %s%n", c.size(), batch.get(c.representative()));
			System.out.println();
			System.out.printf("learned %d examples in %d ms; routed %d tickets in %d ms (%.1f per second); "
					+ "voted in %d ms (%.2f tickets per second); batch report in %d ms%n",
					train.values().stream().mapToInt(List::size).sum(), (t1 - t0) / 1_000_000, batch.size(),
					routeNs / 1_000_000, batch.size() / (routeNs / 1e9), voteNs / 1_000_000,
					batch.size() / (voteNs / 1e9), (t3 - t2) / 1_000_000);
		}
	}
}
