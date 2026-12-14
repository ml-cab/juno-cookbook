package cab.ml.juno.cookbook.rag;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Passages and their unit vectors, in memory, with the id of the embedding model that made them: a query vector
 * of another model is refused (vectors of different models do not compare).
 */
public final class VectorIndex {

	private final String modelId;
	private final List<Chunk> chunks = new ArrayList<>();
	private final List<float[]> vectors = new ArrayList<>();

	public VectorIndex(String modelId) {
		this.modelId = modelId;
	}

	public void add(Chunk chunk, float[] vector) {
		if (!vectors.isEmpty() && vector.length != vectors.get(0).length)
			throw new IllegalArgumentException("vector of " + vector.length + " values; the index holds "
					+ vectors.get(0).length);
		chunks.add(chunk);
		vectors.add(vector);
	}

	public int size() {
		return chunks.size();
	}

	/** The {@code k} passages nearest to {@code query} (cosine), nearest first. */
	public List<PrivateRag.Hit> search(String queryModelId, float[] query, int k) {
		if (!modelId.equals(queryModelId))
			throw new IllegalArgumentException("the index was made with " + modelId + ", the query with "
					+ queryModelId);
		List<PrivateRag.Hit> hits = new ArrayList<>();
		for (int i = 0; i < chunks.size(); i++) {
			double s = 0;
			float[] v = vectors.get(i);
			for (int d = 0; d < v.length; d++)
				s += v[d] * query[d];
			hits.add(new PrivateRag.Hit(chunks.get(i), s));
		}
		hits.sort(Comparator.comparingDouble(PrivateRag.Hit::score).reversed());
		return List.copyOf(hits.subList(0, Math.min(k, hits.size())));
	}
}
