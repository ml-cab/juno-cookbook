package cab.ml.juno.cookbook.triage;

import java.nio.file.Files;
import java.nio.file.Path;

import cab.ml.juno.player.models.ModelStore;

/**
 * The GGUF model the model-backed tests run on: by default the default model of Juno's list (TinyLlama 1.1B Chat
 * Q4_K_M) from Juno's model directory, verified by SHA-256 and downloaded from its repository on first
 * use. {@code -Djuno.test.model.id=<id>} picks another supported model; {@code -Djuno.test.model=<file>} a
 * file of your own. A missing or unverifiable model fails the test: it is never skipped.
 */
final class TestModel {

	static final String PATH_PROPERTY = "juno.test.model";
	static final String ID_PROPERTY = "juno.test.model.id";

	private static Path resolved;

	private TestModel() {
	}

	static synchronized Path path() throws Exception {
		if (resolved == null)
			resolved = resolve();
		return resolved;
	}

	private static Path resolve() throws Exception {
		String file = System.getProperty(PATH_PROPERTY);
		if (file != null && !file.isBlank()) {
			Path p = Path.of(file);
			if (!Files.isRegularFile(p))
				throw new IllegalStateException("-D" + PATH_PROPERTY + " names no file: " + p);
			return p;
		}
		ModelStore store = ModelStore.open();
		String id = System.getProperty(ID_PROPERTY);
		return id != null && !id.isBlank() ? store.ensure(store.catalog().byId(id), System.out)
				: store.ensureDefault(System.out);
	}
}
