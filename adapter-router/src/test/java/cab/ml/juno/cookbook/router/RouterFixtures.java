package cab.ml.juno.cookbook.router;

import java.io.IOException;
import java.io.InputStream;
import java.net.URISyntaxException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import cab.ml.juno.player.LoraProfile;
import cab.ml.juno.player.LoraProfileOptions;
import cab.ml.juno.player.LoraProfiler;
import cab.ml.juno.player.LoraQaFile;

/**
 * The fixture adapters (billing, cooking, hardware: 15 training questions each), their held-out prompts (10
 * each) and off-topic prompts. Profiles are made from the training questions with Juno's {@link LoraProfiler},
 * as {@code ./juno lora --profile-model} makes them; the profile depends only on the questions, so the tests do
 * not train a model.
 */
final class RouterFixtures {

	static final String ENCODER = "all-minilm-l6-v2";
	static final List<String> ADAPTERS = List.of("billing", "cooking", "hardware");

	/** One encoder for every test class in the JVM. */
	private static JunoEmbedder embedder;

	private RouterFixtures() {
	}

	static synchronized JunoEmbedder embedder() throws IOException, InterruptedException {
		if (embedder == null)
			embedder = JunoEmbedder.open(ENCODER);
		return embedder;
	}

	static Path resource(String name) {
		try {
			return Path.of(RouterFixtures.class.getResource("/adapters/" + name).toURI());
		} catch (URISyntaxException e) {
			throw new IllegalStateException(e);
		}
	}

	/** Writes {@code <dir>/<adapter>.profile.json} for each fixture adapter and returns the paths. */
	static Map<String, Path> writeProfiles(Path dir) throws Exception {
		Path encoderFile = LoraProfiler.resolve(ENCODER, System.out);
		Map<String, Path> out = new LinkedHashMap<>();
		for (String a : ADAPTERS) {
			List<String> questions = LoraQaFile.load(resource(a + ".json")).stream().map(LoraQaFile.Pair::q)
					.toList();
			LoraProfiler profiler = LoraProfiler.open(encoderFile, dir.resolve(a + ".lora"),
					LoraProfileOptions.defaults());
			profiler.trained(profiler.before(questions));
			out.put(a, profiler.writeProfile());
		}
		return out;
	}

	static Map<String, LoraProfile> readProfiles(Map<String, Path> files) throws IOException {
		Map<String, LoraProfile> out = new LinkedHashMap<>();
		for (Map.Entry<String, Path> e : files.entrySet())
			out.put(e.getKey(), LoraProfile.read(e.getValue()));
		return out;
	}

	/** {adapter, prompt} rows of the held-out set. */
	static List<String[]> heldOut() throws IOException {
		List<String[]> rows = new ArrayList<>();
		for (String line : lines("held-out.tsv"))
			rows.add(line.split("\t", 2));
		return rows;
	}

	static List<String> offTopic() throws IOException {
		return lines("off-topic.txt");
	}

	private static List<String> lines(String name) throws IOException {
		try (InputStream in = Files.newInputStream(resource(name))) {
			return new String(in.readAllBytes(), StandardCharsets.UTF_8).lines().filter(l -> !l.isBlank()).toList();
		}
	}
}
