package cab.ml.juno.cookbook.router;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Optional;

/**
 * Answers to earlier prompts, found by meaning: a prompt whose vector has cosine &gt;= {@code threshold} to a
 * cached prompt of the same route gets the cached answer without a model call. Off when the threshold is 0.
 * Bounded: the oldest entry goes first. The cache ignores sampling fields: two prompts that mean the same get the
 * same answer, which is the point of it and the reason it is off by default.
 */
public final class SemanticCache {

	/** A cached answer: the upstream status, content type and body. */
	public record Answer(int status, String contentType, byte[] body) {
	}

	private record Entry(String route, float[] vector, Answer answer) {
	}

	private final double threshold;
	private final int capacity;
	private final Deque<Entry> entries = new ArrayDeque<>();

	public SemanticCache(double threshold, int capacity) {
		if (threshold < 0 || threshold > 1)
			throw new IllegalArgumentException("router.cache-threshold must be in [0, 1] (0 = off), got " + threshold);
		this.threshold = threshold;
		this.capacity = Math.max(1, capacity);
	}

	public boolean enabled() {
		return threshold > 0;
	}

	/** The cached answer of the closest prompt of {@code route} at or above the threshold. */
	public synchronized Optional<Answer> find(String route, float[] vector) {
		if (!enabled())
			return Optional.empty();
		Entry best = null;
		double bestCos = threshold;
		for (Entry e : entries) {
			if (!e.route.equals(route))
				continue;
			double c = dot(e.vector, vector);
			if (c >= bestCos) {
				best = e;
				bestCos = c;
			}
		}
		return best == null ? Optional.empty() : Optional.of(best.answer);
	}

	public synchronized void put(String route, float[] vector, Answer answer) {
		if (!enabled())
			return;
		if (entries.size() == capacity)
			entries.removeFirst();
		entries.addLast(new Entry(route, vector, answer));
	}

	public synchronized int size() {
		return entries.size();
	}

	private static double dot(float[] a, float[] b) {
		double s = 0;
		for (int i = 0; i < a.length; i++)
			s += a[i] * b[i];
		return s;
	}
}
