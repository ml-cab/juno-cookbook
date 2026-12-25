package cab.ml.juno.cookbook.router;

import java.io.IOException;
import java.nio.file.Path;

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.LoraProfiler;
import cab.ml.juno.retrieval.Embedder;

/**
 * The embedding model of the router, in this JVM: a {@link JunoPlayer} on an embedding model's GGUF. The id is
 * the one Juno serves it under (the model store's id), the same id the adapter profiles record. Routing compares a
 * prompt with profiles symmetrically, so every method embeds the text as given; the router adds the profiles'
 * prefix itself.
 */
public final class JunoEmbedder implements Embedder, AutoCloseable {

	private final JunoPlayer player;

	private JunoEmbedder(JunoPlayer player) {
		this.player = player;
	}

	/**
	 * @param spec an embedding model id of Juno's model list (downloaded and verified into the model directory
	 *             when missing) or a GGUF path
	 */
	public static JunoEmbedder open(String spec) throws IOException, InterruptedException {
		Path file = LoraProfiler.resolve(spec, System.out);
		JunoPlayer player = JunoPlayer.builder(file).build();
		if (!player.isEmbeddingModel()) {
			player.close();
			throw new IllegalArgumentException(spec + " is not an embedding model");
		}
		return new JunoEmbedder(player);
	}

	@Override
	public String modelId() {
		return player.modelId();
	}

	@Override
	public float[] embedQuery(String text) {
		return player.embed(text);
	}

	@Override
	public float[] embedDocument(String text) {
		return player.embed(text);
	}

	@Override
	public float[] embedRaw(String text) {
		return player.embed(text);
	}

	@Override
	public void close() {
		player.close();
	}
}
