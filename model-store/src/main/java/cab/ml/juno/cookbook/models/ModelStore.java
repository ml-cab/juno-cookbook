package cab.ml.juno.cookbook.models;

import java.io.IOException;
import java.io.InputStream;
import java.io.PrintStream;
import java.net.http.HttpClient;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.function.Function;

import cab.ml.juno.player.HfGgufFetcher;

/**
 * The model directory the showcases run from: finds a supported model there, verifies it by SHA-256 and
 * downloads it from its repository when it is missing or does not match. The directory is the one the
 * hardware validation kit uses, {@code ~/.cache/juno/models/kit} (or {@code -Djuno.models.dir}), so a model
 * either tool downloaded serves both. Its {@code verified.json} ({@link VerifiedModels}) lists every supported
 * model with its SHA-256 and checkout URL and remembers each hashed file by path, size and modification time,
 * so a file is hashed once.
 *
 * <pre>{@code
 * Path model = ModelStore.open().ensureDefault(System.out);   // TinyLlama 1.1B Chat Q4_K_M
 * }</pre>
 */
public final class ModelStore {

	/** System property naming the model directory. */
	public static final String DIR_PROPERTY = "juno.models.dir";

	private final Path dir;
	private final ModelCatalog catalog;
	private final Function<ModelRepository, HfGgufFetcher> fetchers;
	private VerifiedModels verified;

	public ModelStore(Path dir, ModelCatalog catalog, Function<ModelRepository, HfGgufFetcher> fetchers)
			throws IOException {
		this.dir = dir;
		this.catalog = catalog;
		this.fetchers = fetchers;
		this.verified = VerifiedModels.read(dir);
	}

	/** The store at {@link #defaultDir()} with the bundled catalog, downloading over HTTPS. */
	public static ModelStore open() throws IOException {
		Path dir = defaultDir();
		return new ModelStore(dir, ModelCatalog.bundled(), hubFetchers(dir));
	}

	/** {@code -Djuno.models.dir}, else {@code ~/.cache/juno/models/kit}. */
	public static Path defaultDir() {
		String p = System.getProperty(DIR_PROPERTY);
		return p != null && !p.isBlank() ? Path.of(p).toAbsolutePath().normalize()
				: HfGgufFetcher.defaultCacheDir().resolve("kit");
	}

	/** A Hugging Face Hub client per repository, rooted at the repository's URL, following the CDN redirect. */
	public static Function<ModelRepository, HfGgufFetcher> hubFetchers(Path dir) {
		HttpClient http = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build();
		return r -> new HfGgufFetcher(http, r.url(), dir);
	}

	public Path dir() {
		return dir;
	}

	public ModelCatalog catalog() {
		return catalog;
	}

	/** The file of the right name and size, or {@code null}; nothing is hashed or written. */
	public Path present(SupportedModel m) {
		Path p = dir.resolve(m.file());
		try {
			return Files.isRegularFile(p) && Files.size(p) == m.bytes() ? p : null;
		} catch (IOException e) {
			return null;
		}
	}

	/** A verified copy of the catalog's default model. */
	public Path ensureDefault(PrintStream out) throws IOException, InterruptedException {
		return ensure(catalog.defaultModelEntry(), out);
	}

	/**
	 * A verified copy of {@code m}: the file in the directory when its SHA-256 matches, otherwise a fresh
	 * download from the model's repository, which must match too.
	 *
	 * @throws IOException when the download fails or its SHA-256 differs from the catalog's
	 */
	public Path ensure(SupportedModel m, PrintStream out) throws IOException, InterruptedException {
		VerifiedModels listed = verified.withCatalog(catalog);
		if (!listed.equals(verified)) {
			verified = listed;
			verified.write(dir);
		}
		Path p = present(m);
		if (p != null) {
			if (hashMatches(p, m, out))
				return p;
			out.println(m.file() + " at " + p + " does not match the catalog's SHA-256; downloading it again.");
		}
		String url = catalog.checkout(m);
		out.println("Downloading " + m.title() + " (" + (m.bytes() >> 20) + " MiB) from " + url);
		Path got = fetchers.apply(catalog.repository(m.repository())).downloadPinned(m.repo(), m.revision(),
				m.file(), dir);
		if (!hashMatches(got, m, out)) {
			Files.deleteIfExists(got);
			throw new IOException("downloaded " + m.file() + " does not match the catalog's SHA-256");
		}
		return got;
	}

	private boolean hashMatches(Path p, SupportedModel m, PrintStream out) throws IOException {
		String key = p.toAbsolutePath().normalize().toString();
		long size = Files.size(p);
		long mtime = Files.getLastModifiedTime(p).toMillis();
		VerifiedModels.Verified v = verified.files().get(key);
		if (v == null || v.size() != size || v.modifiedMillis() != mtime) {
			out.println("Verifying " + m.file() + " (" + (size >> 20) + " MiB)");
			v = new VerifiedModels.Verified(size, mtime, sha256(p));
			verified.files().put(key, v);
			verified.write(dir);
		}
		return v.sha256().equals(m.sha256());
	}

	static String sha256(Path p) throws IOException {
		try (InputStream in = Files.newInputStream(p)) {
			MessageDigest md = MessageDigest.getInstance("SHA-256");
			byte[] buf = new byte[1 << 20];
			int n;
			while ((n = in.read(buf)) > 0)
				md.update(buf, 0, n);
			return HexFormat.of().formatHex(md.digest());
		} catch (NoSuchAlgorithmException e) {
			throw new IllegalStateException(e);
		}
	}
}
