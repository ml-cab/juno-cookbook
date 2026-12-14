package cab.ml.juno.cookbook.router;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

import cab.ml.juno.player.LoraProfile;

/**
 * Picks the adapter for a prompt: embeds it with the embedding model the adapters were profiled with (the
 * profile's prefix first, as the profiles' examples had it) and takes the adapter whose centroid has the highest
 * cosine; below {@code floor} the prompt goes to the base model.
 *
 * <p>All profiles must come from one embedding model, the one {@link Embedder} runs: vectors of different
 * models do not compare, so a mix is refused when the router is built, not discovered per request.
 */
public final class ProfileRouter {

	/** The route name of the base model (no adapter). */
	public static final String BASE = "base";

	/** Prompts are routed on their first words; a routing decision does not need the whole of a long prompt. */
	static final int MAX_WORDS = 200;

	/** An embedding model: its id (as the profiles record it) and the unit vector of a text. */
	public interface Embedder {
		String modelId();

		float[] embed(String text);
	}

	/**
	 * @param adapter the chosen adapter's name, or {@link #BASE}
	 * @param cosine  the best adapter's cosine (also when the base model was chosen)
	 * @param scores  every adapter's cosine, in configuration order
	 * @param vector  the prompt's vector (for the answer cache)
	 */
	public record Route(String adapter, double cosine, Map<String, Double> scores, float[] vector) {
		public boolean isBase() {
			return BASE.equals(adapter);
		}
	}

	private final Map<String, LoraProfile> profiles;
	private final Embedder embedder;
	private final double floor;
	private final String prefix;

	/**
	 * @param profiles adapter name to its profile, in the order routes are reported
	 * @param floor    the lowest cosine routed to an adapter; below it the base model answers
	 * @throws IllegalArgumentException when there is no profile, an adapter is named {@code base}, the profiles
	 *                                  come from different embedding models or prefixes, or not from
	 *                                  {@code embedder}'s
	 */
	public ProfileRouter(Map<String, LoraProfile> profiles, Embedder embedder, double floor) {
		if (profiles.isEmpty())
			throw new IllegalArgumentException("no adapter profiles: configure router.adapters");
		if (profiles.containsKey(BASE))
			throw new IllegalArgumentException("'" + BASE + "' names the base model; rename that adapter");
		LoraProfile first = profiles.values().iterator().next();
		for (Map.Entry<String, LoraProfile> e : profiles.entrySet()) {
			LoraProfile p = e.getValue();
			if (!p.encoderId().equals(first.encoderId()) || !p.prefix().equals(first.prefix()))
				throw new IllegalArgumentException("adapter " + e.getKey() + " was profiled with " + p.encoderId()
						+ ", another adapter with " + first.encoderId()
						+ ": profiles of different embedding models do not compare; profile every adapter with one");
		}
		first.requireEncoder(embedder.modelId());
		this.profiles = new LinkedHashMap<>(profiles);
		this.embedder = embedder;
		this.floor = floor;
		this.prefix = first.prefix();
	}

	public String encoderId() {
		return embedder.modelId();
	}

	public double floor() {
		return floor;
	}

	public Route route(String prompt) {
		float[] v = embedder.embed(prefix + firstWords(prompt));
		Map<String, Double> scores = new LinkedHashMap<>();
		String best = null;
		double bestCos = Double.NEGATIVE_INFINITY;
		for (Map.Entry<String, LoraProfile> e : profiles.entrySet()) {
			double c = e.getValue().cosine(embedder.modelId(), v);
			scores.put(e.getKey(), c);
			if (c > bestCos) {
				best = e.getKey();
				bestCos = c;
			}
		}
		return new Route(bestCos >= floor ? best : BASE, bestCos, scores, v);
	}

	static String firstWords(String text) {
		String[] words = text.strip().split("\\s+");
		return words.length <= MAX_WORDS ? text.strip() : String.join(" ", Arrays.copyOf(words, MAX_WORDS));
	}
}
