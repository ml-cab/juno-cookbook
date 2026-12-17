package cab.ml.juno.cookbook.triage;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.LoraDatasetReport;
import cab.ml.juno.player.LoraProfileOptions;
import cab.ml.juno.player.models.ModelStore;
import cab.ml.juno.player.models.SupportedModel;

/**
 * Sorts support tickets into queues in one JVM, with two models and two opinions:
 * <ul>
 * <li>an embedding model routes a ticket to the queue whose labelled examples it is nearest to
 * ({@link CentroidRouter}), and reads a batch for near-duplicates and topics (Juno's
 * {@link LoraDatasetReport}: cosine {@code >= 0.95} pairs, one k-means topic per queue);</li>
 * <li>a chat model, its answer held to the queue names, votes over {@link #VOTES} seeded choices
 * ({@link GenerativeClassifier}).</li>
 * </ul>
 * A ticket goes to the queue both name when at least {@link #MIN_AGREEING} of the votes agree; otherwise to
 * {@link #HUMAN}, a person.
 */
public final class TicketTriage implements AutoCloseable {

	public static final String DEFAULT_EMBEDDING = "all-minilm-l6-v2";
	public static final int VOTES = 5;
	public static final int MIN_AGREEING = 3;
	public static final String HUMAN = "human";

	/** The example queues: each name is one token of the default chat model's vocabulary. */
	public static final Map<String, String> SUPPORT_QUEUES = supportQueues();

	/** Where a ticket went, and why. */
	public record Decision(String queue, CentroidRouter.Route route, Vote vote, String reason) {
	}

	private final JunoPlayer embedder;
	private final JunoPlayer chat;
	private final String documentPrefix;
	private final Map<String, String> queues;
	private final GenerativeClassifier classifier;
	private CentroidRouter router;

	private TicketTriage(JunoPlayer embedder, JunoPlayer chat, String documentPrefix, Map<String, String> queues) {
		this.embedder = embedder;
		this.chat = chat;
		this.documentPrefix = documentPrefix == null ? "" : documentPrefix;
		this.queues = new LinkedHashMap<>(queues);
		this.classifier = new GenerativeClassifier(chat, queues);
	}

	/**
	 * @param embeddingId an embedding model of Juno's model list
	 * @param chatModel   the chat model's GGUF
	 * @param queues      each queue's name (one token of the chat model) and what belongs in it, in listed order
	 */
	public static TicketTriage open(String embeddingId, Path chatModel, Map<String, String> queues)
			throws IOException, InterruptedException {
		ModelStore store = ModelStore.open();
		SupportedModel emb = store.catalog().byId(embeddingId);
		if (!"embedding".equals(emb.capability()))
			throw new IllegalArgumentException(embeddingId + " is not an embedding model of Juno's model list");
		JunoPlayer e = JunoPlayer.builder(store.ensure(emb, System.out)).build();
		JunoPlayer c = null;
		try {
			// the vote's choices run as one batch
			c = JunoPlayer.builder(chatModel).parallel(VOTES).build();
			return new TicketTriage(e, c, emb.documentPrefix(), queues);
		} catch (RuntimeException | IOException ex) {
			e.close();
			if (c != null)
				c.close();
			throw ex;
		}
	}

	/** Learns the queues from labelled tickets; every queue needs at least one. */
	public void learn(Map<String, List<String>> labelled) {
		for (String q : labelled.keySet())
			if (!queues.containsKey(q))
				throw new IllegalArgumentException("labelled tickets for unknown queue " + q);
		Map<String, List<float[]>> vectors = new LinkedHashMap<>();
		for (String q : queues.keySet())
			vectors.put(q, labelled.getOrDefault(q, List.of()).stream().map(this::embed).toList());
		router = CentroidRouter.train(embedder.modelId(), vectors);
	}

	public float[] embed(String ticket) {
		return embedder.embed(documentPrefix + ticket);
	}

	/** The queue nearest to the ticket by the embedding model alone. */
	public CentroidRouter.Route route(String ticket) {
		if (router == null)
			throw new IllegalStateException("learn() the queues first");
		return router.route(embedder.modelId(), embed(ticket));
	}

	JunoPlayer chat() {
		return chat;
	}

	public GenerativeClassifier classifier() {
		return classifier;
	}

	/** Routes the ticket, has the chat model vote with seeds {@code seed} .. {@code seed + VOTES - 1}, and decides. */
	public Decision triage(String ticket, long seed) {
		CentroidRouter.Route route = route(ticket);
		Vote vote = classifier.vote(ticket, VOTES, seed);
		return decide(route, vote);
	}

	static Decision decide(CentroidRouter.Route route, Vote vote) {
		if (vote.agreeing() < MIN_AGREEING)
			return new Decision(HUMAN, route, vote, "only " + vote.agreeing() + " of " + vote.answers().size()
					+ " votes agree");
		if (!vote.queue().equals(route.queue()))
			return new Decision(HUMAN, route, vote, "the vote says " + vote.queue() + ", the nearest examples "
					+ route.queue());
		return new Decision(route.queue(), route, vote, vote.agreeing() + " of " + vote.answers().size()
				+ " votes and the nearest examples agree");
	}

	/**
	 * A batch as the embedding model sees it: near-duplicate pairs (cosine {@code >= 0.95}) and as many topics as
	 * there are queues (k-means, seeded), each with the ticket nearest its centre. A threshold grouping chains
	 * short, varied tickets into one topic; the number of queues is a better guess at the number of topics.
	 */
	public LoraDatasetReport batch(List<String> tickets) {
		List<float[]> vectors = new ArrayList<>(tickets.size());
		for (String t : tickets)
			vectors.add(embed(t));
		int k = Math.min(queues.size(), tickets.size());
		return LoraDatasetReport.of(embedder.modelId(), tickets, vectors,
				LoraProfileOptions.defaults().withClusters("kmeans:" + k));
	}

	private static Map<String, String> supportQueues() {
		Map<String, String> q = new LinkedHashMap<>();
		q.put("payment", "charges, refunds, invoices, prices and payment methods");
		q.put("delivery", "parcels, shipping, couriers, tracking and damaged or missing items");
		q.put("account", "signing in, passwords, profiles, users and personal data");
		q.put("bug", "errors, crashes and features of the app that do not work");
		return java.util.Collections.unmodifiableMap(q);
	}

	@Override
	public void close() {
		try {
			chat.close();
		} finally {
			embedder.close();
		}
	}
}
