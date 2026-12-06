package cab.ml.juno.cookbook.models;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * The supported models, the model repositories they come from, the default repository and the default model,
 * read from {@code models.json} beside this class. The hardware validation kit (juno-test-kit) ships the same
 * catalog and shares the model directory and its {@code verified.json} with the cookbook: the two lists are
 * changed together.
 */
public record ModelCatalog(String defaultRepository, String defaultModel, List<ModelRepository> repositories,
		List<SupportedModel> models) {

	static final String RESOURCE = "models.json";

	private static final Pattern SHA256 = Pattern.compile("[0-9a-f]{64}");

	public ModelCatalog {
		repositories = List.copyOf(repositories);
		models = List.copyOf(models);
		Set<String> repoIds = new HashSet<>();
		for (ModelRepository r : repositories)
			if (!repoIds.add(r.id()))
				throw new IllegalArgumentException("model repository " + r.id() + " is listed twice");
		if (!repoIds.contains(defaultRepository))
			throw new IllegalArgumentException("default repository " + defaultRepository + " is not listed");
		Set<String> ids = new HashSet<>();
		for (SupportedModel m : models) {
			if (!ids.add(m.id()))
				throw new IllegalArgumentException("model " + m.id() + " is listed twice");
			if (!repoIds.contains(m.repository()))
				throw new IllegalArgumentException("model " + m.id() + ": unknown repository " + m.repository());
			if (m.sha256() == null || !SHA256.matcher(m.sha256()).matches())
				throw new IllegalArgumentException("model " + m.id() + ": sha256 must be 64 lower-case hex digits");
			if (m.bytes() <= 0 || m.revision() == null || m.revision().isBlank())
				throw new IllegalArgumentException("model " + m.id() + ": needs a size and a pinned revision");
		}
		if (!ids.contains(defaultModel))
			throw new IllegalArgumentException("default model " + defaultModel + " is not listed");
	}

	/** The catalog shipped in this jar. */
	public static ModelCatalog bundled() {
		return Holder.BUNDLED;
	}

	public SupportedModel byId(String id) {
		for (SupportedModel m : models)
			if (m.id().equals(id))
				return m;
		throw new IllegalArgumentException("no supported model " + id + "; supported: "
				+ models.stream().map(SupportedModel::id).toList());
	}

	public ModelRepository repository(String id) {
		for (ModelRepository r : repositories)
			if (r.id().equals(id))
				return r;
		throw new IllegalArgumentException("no model repository " + id);
	}

	/** The model used when none is named: TinyLlama 1.1B Chat Q4_K_M. */
	public SupportedModel defaultModelEntry() {
		return byId(defaultModel);
	}

	/** Where {@code m} is downloaded from: its repository's checkout URL. */
	public String checkout(SupportedModel m) {
		return repository(m.repository()).checkout(m);
	}

	private static final class Holder {
		static final ModelCatalog BUNDLED = load();

		private static ModelCatalog load() {
			try (InputStream in = ModelCatalog.class.getResourceAsStream(RESOURCE)) {
				if (in == null)
					throw new IllegalStateException(RESOURCE + " is missing from the classpath");
				return Json.MAPPER.readValue(in, ModelCatalog.class);
			} catch (IOException e) {
				throw new UncheckedIOException("cannot read " + RESOURCE, e);
			}
		}
	}
}
