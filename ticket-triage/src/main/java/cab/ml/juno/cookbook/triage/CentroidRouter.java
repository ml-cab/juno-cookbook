package cab.ml.juno.cookbook.triage;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Routes a ticket to the queue whose labelled examples it is nearest to: each queue is the normalized mean
 * (centroid) of its examples' unit vectors, and a ticket goes to the centroid with the highest cosine. No
 * generation, one embedding per ticket.
 *
 * <p>The router keeps the id of the embedding model its centroids came from and refuses vectors of any other
 * model: two models' vectors live in different spaces, and their cosine means nothing.
 */
public final class CentroidRouter {

	/**
	 * @param cosine the ticket's cosine to its queue's centroid
	 * @param margin how far ahead of the second-nearest queue it is (cosine difference)
	 */
	public record Route(String queue, double cosine, double margin) {
	}

	private final String modelId;
	private final Map<String, float[]> centroids;

	private CentroidRouter(String modelId, Map<String, float[]> centroids) {
		this.modelId = modelId;
		this.centroids = centroids;
	}

	/**
	 * @param modelId the embedding model the vectors came from
	 * @param byQueue unit vectors of each queue's labelled examples, at least one per queue
	 */
	public static CentroidRouter train(String modelId, Map<String, List<float[]>> byQueue) {
		if (byQueue.size() < 2)
			throw new IllegalArgumentException("routing needs at least two queues, got " + byQueue.size());
		Map<String, float[]> centroids = new LinkedHashMap<>();
		int dims = -1;
		for (Map.Entry<String, List<float[]>> e : byQueue.entrySet()) {
			if (e.getValue().isEmpty())
				throw new IllegalArgumentException("queue " + e.getKey() + " has no labelled examples");
			float[] sum = null;
			for (float[] v : e.getValue()) {
				if (dims < 0)
					dims = v.length;
				if (v.length != dims)
					throw new IllegalArgumentException("vectors of " + v.length + " and " + dims + " dimensions");
				if (sum == null)
					sum = new float[dims];
				for (int i = 0; i < dims; i++)
					sum[i] += v[i];
			}
			centroids.put(e.getKey(), unit(sum));
		}
		return new CentroidRouter(modelId, centroids);
	}

	/**
	 * @param vectorModelId the embedding model {@code vector} came from
	 * @throws IllegalArgumentException when it is not the model the router was trained with, or the dimensions differ
	 */
	public Route route(String vectorModelId, float[] vector) {
		if (!modelId.equals(vectorModelId))
			throw new IllegalArgumentException("this router compares vectors of " + modelId + "; a vector of "
					+ vectorModelId + " is in another space");
		String best = null;
		double bestCos = Double.NEGATIVE_INFINITY;
		double second = Double.NEGATIVE_INFINITY;
		for (Map.Entry<String, float[]> e : centroids.entrySet()) {
			float[] c = e.getValue();
			if (c.length != vector.length)
				throw new IllegalArgumentException("vector of " + vector.length + " dimensions, centroids of " + c.length);
			double cos = dot(c, vector);
			if (cos > bestCos) {
				second = bestCos;
				bestCos = cos;
				best = e.getKey();
			} else if (cos > second)
				second = cos;
		}
		return new Route(best, bestCos, bestCos - second);
	}

	public String modelId() {
		return modelId;
	}

	public List<String> queues() {
		return new ArrayList<>(centroids.keySet());
	}

	static double dot(float[] a, float[] b) {
		double s = 0;
		for (int i = 0; i < a.length; i++)
			s += (double) a[i] * b[i];
		return s;
	}

	private static float[] unit(float[] v) {
		double n = Math.sqrt(dot(v, v));
		float[] out = new float[v.length];
		if (n == 0)
			return out;
		for (int i = 0; i < v.length; i++)
			out[i] = (float) (v[i] / n);
		return out;
	}
}
