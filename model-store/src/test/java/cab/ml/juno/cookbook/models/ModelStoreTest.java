package cab.ml.juno.cookbook.models;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.net.InetSocketAddress;
import java.net.http.HttpClient;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.List;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.sun.net.httpserver.HttpServer;

import cab.ml.juno.player.HfGgufFetcher;

/** Lookup, SHA-256 verification, pinned download and verified.json, against a local repository: no network. */
class ModelStoreTest {

	private static final byte[] GOOD = "the real model bytes".getBytes(StandardCharsets.UTF_8);
	private HttpServer server;
	private int requests;

	@AfterEach
	void stop() {
		if (server != null)
			server.stop(0);
	}

	/** A catalog whose one repository is a local server answering the model's checkout path with {@code body}. */
	private ModelCatalog serving(byte[] body) throws IOException {
		server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
		server.createContext("/acme/m/resolve/abc123/m.gguf", ex -> {
			requests++;
			ex.sendResponseHeaders(200, body.length);
			try (OutputStream os = ex.getResponseBody()) {
				os.write(body);
			}
		});
		server.start();
		String url = "http://127.0.0.1:" + server.getAddress().getPort();
		return new ModelCatalog("LOCAL", "m", List.of(new ModelRepository("LOCAL", "test repository", url)),
				List.of(model()));
	}

	private static ModelStore store(Path cache, ModelCatalog catalog) throws IOException {
		return new ModelStore(cache, catalog,
				r -> new HfGgufFetcher(HttpClient.newHttpClient(), r.url(), Path.of("unused")));
	}

	private static SupportedModel model() {
		try {
			String sha = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(GOOD));
			return new SupportedModel("m", "test model", "LOCAL", "acme/m", "abc123", "m.gguf", GOOD.length, sha);
		} catch (Exception e) {
			throw new IllegalStateException(e);
		}
	}

	private static PrintStream quiet() {
		return new PrintStream(new ByteArrayOutputStream());
	}

	@Test
	void aLocalCopyWithTheWrongHashIsReplacedByAVerifiedDownload(@TempDir Path tmp) throws Exception {
		Path dir = Files.createDirectories(tmp.resolve("models"));
		Files.write(dir.resolve("m.gguf"), new byte[GOOD.length]);
		ModelStore store = store(dir, serving(GOOD));

		assertThat(store.present(model())).isEqualTo(dir.resolve("m.gguf"));
		Path got = store.ensure(model(), quiet());

		assertThat(got).isEqualTo(dir.resolve("m.gguf"));
		assertThat(Files.readAllBytes(got)).isEqualTo(GOOD);
		assertThat(Files.readString(dir.resolve(VerifiedModels.FILE))).contains(model().sha256());
	}

	@Test
	void aDownloadWhoseHashIsWrongIsRefusedAndDeleted(@TempDir Path tmp) throws Exception {
		Path cache = tmp.resolve("cache");
		ModelStore store = store(cache, serving("tampered model bytes".getBytes(StandardCharsets.UTF_8)));

		assertThatThrownBy(() -> store.ensure(model(), quiet())).isInstanceOf(IOException.class)
				.hasMessageContaining("SHA-256");
		assertThat(cache.resolve("m.gguf")).doesNotExist();
	}

	@Test
	void aVerifiedPresentFileIsUsedWithoutDownloading(@TempDir Path tmp) throws Exception {
		Path dir = Files.createDirectories(tmp.resolve("models"));
		Files.write(dir.resolve("m.gguf"), GOOD);

		assertThat(store(dir, serving(new byte[0])).ensure(model(), quiet())).isEqualTo(dir.resolve("m.gguf"));
		assertThat(requests).isZero();
	}

	@Test
	void ensureDefaultResolvesTheCatalogsDefaultModel(@TempDir Path tmp) throws Exception {
		Path dir = tmp.resolve("models");
		assertThat(store(dir, serving(GOOD)).ensureDefault(quiet())).isEqualTo(dir.resolve("m.gguf"));
	}

	@Test
	void theModelDirectoryDefaultsToTheKitsAndFollowsTheProperty() {
		String before = System.getProperty(ModelStore.DIR_PROPERTY);
		try {
			System.clearProperty(ModelStore.DIR_PROPERTY);
			assertThat(ModelStore.defaultDir())
					.isEqualTo(Path.of(System.getProperty("user.home"), ".cache", "juno", "models", "kit"));
			System.setProperty(ModelStore.DIR_PROPERTY, "/srv/models");
			assertThat(ModelStore.defaultDir()).isEqualTo(Path.of("/srv/models"));
		} finally {
			if (before == null)
				System.clearProperty(ModelStore.DIR_PROPERTY);
			else
				System.setProperty(ModelStore.DIR_PROPERTY, before);
		}
	}

	@Test
	void verifiedJsonListsEverySupportedModelWithItsRepositoryAndTheDefaults(@TempDir Path tmp) throws Exception {
		Path cache = tmp.resolve("cache");
		ModelCatalog catalog = serving(GOOD);
		store(cache, catalog).ensure(model(), quiet());

		VerifiedModels v = VerifiedModels.read(cache);
		assertThat(v.defaultModel()).isEqualTo("m");
		assertThat(v.defaultRepository()).isEqualTo("LOCAL");
		assertThat(v.repositories()).containsOnlyKeys("LOCAL");
		VerifiedModels.Model m = v.models().get("m");
		assertThat(m.sha256()).isEqualTo(model().sha256());
		assertThat(m.repository()).isEqualTo("LOCAL");
		assertThat(m.checkout()).isEqualTo(catalog.checkout(model()));
		assertThat(v.files()).containsKey(cache.resolve("m.gguf").toAbsolutePath().normalize().toString());
	}

	@Test
	void theEarlierPathKeyedFormatIsReadSoAKnownFileIsNotHashedAgain(@TempDir Path tmp) throws Exception {
		Path cache = Files.createDirectories(tmp.resolve("cache"));
		Path file = cache.resolve("m.gguf");
		Files.write(file, GOOD);
		long mtime = Files.getLastModifiedTime(file).toMillis();
		Files.writeString(cache.resolve(VerifiedModels.FILE), "{\"" + file.toAbsolutePath().normalize() + "\":{\"size\":"
				+ GOOD.length + ",\"modifiedMillis\":" + mtime + ",\"sha256\":\"" + model().sha256() + "\"}}");
		ByteArrayOutputStream log = new ByteArrayOutputStream();

		assertThat(store(cache, serving(new byte[0])).ensure(model(), new PrintStream(log))).isEqualTo(file);
		assertThat(log.toString()).doesNotContain("Verifying");
		assertThat(VerifiedModels.read(cache).models()).containsKey("m");
	}

	@Test
	void modelsAnotherCatalogListedStay(@TempDir Path tmp) throws Exception {
		Path cache = tmp.resolve("cache");
		new VerifiedModels(null, null, null,
				java.util.Map.of("other", new VerifiedModels.Model("HF", "o.gguf", 1, "0".repeat(64), "u")), null)
				.write(cache);
		store(cache, serving(GOOD)).ensure(model(), quiet());
		assertThat(VerifiedModels.read(cache).models()).containsKeys("other", "m");
	}

	@Test
	void presentWritesNothing(@TempDir Path tmp) throws Exception {
		Path cache = tmp.resolve("cache");
		assertThat(store(cache, serving(GOOD)).present(model())).isNull();
		assertThat(cache).doesNotExist();
	}
}
