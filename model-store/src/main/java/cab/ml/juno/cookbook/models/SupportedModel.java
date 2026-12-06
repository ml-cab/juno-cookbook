package cab.ml.juno.cookbook.models;

/**
 * A model the showcases are tested on: one file in a {@link ModelRepository}, pinned to a commit, a size and
 * a SHA-256, so every machine runs on byte-identical weights.
 *
 * @param id         catalog id, e.g. {@code tinyllama-1.1b}
 * @param title      human-readable name
 * @param repository id of the {@link ModelRepository} the file is checked out of
 * @param repo       the repository's model path, e.g. {@code TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF}
 * @param revision   the pinned commit
 * @param file       file name, also its name in the model directory
 * @param bytes      file size
 * @param sha256     SHA-256 of the file, lower-case hex
 */
public record SupportedModel(String id, String title, String repository, String repo, String revision, String file,
		long bytes, String sha256) {
}
