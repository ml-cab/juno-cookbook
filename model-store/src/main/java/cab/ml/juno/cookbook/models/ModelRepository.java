package cab.ml.juno.cookbook.models;

/**
 * A place supported models are downloaded from: a Hugging Face Hub. The default repository, {@code HF}, is
 * {@code https://huggingface.co}. A model is checked out of it at
 * {@code <url>/<repo>/resolve/<revision>/<file>}.
 *
 * @param id    short name a {@link SupportedModel} refers to, e.g. {@code HF}
 * @param title human-readable name
 * @param url   base URL, without a trailing slash
 */
public record ModelRepository(String id, String title, String url) {

	public ModelRepository {
		if (id == null || id.isBlank())
			throw new IllegalArgumentException("a model repository needs an id");
		if (url == null || !(url.startsWith("https://") || url.startsWith("http://")))
			throw new IllegalArgumentException("model repository " + id + ": url must be http(s), got " + url);
		url = url.endsWith("/") ? url.substring(0, url.length() - 1) : url;
	}

	/** The download URL of {@code m}'s pinned file in this repository. */
	public String checkout(SupportedModel m) {
		return url + "/" + m.repo() + "/resolve/" + m.revision() + "/" + m.file();
	}
}
