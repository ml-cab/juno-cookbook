package cab.ml.juno.cookbook.models;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.util.List;

import org.junit.jupiter.api.Test;

/** The bundled supported-model list, its repositories and defaults, and the rules a catalog must meet. */
class ModelCatalogTest {

	private static final ModelCatalog C = ModelCatalog.bundled();

	@Test
	void theDefaultsAreHuggingFaceAndTinyLlama() {
		assertThat(C.defaultRepository()).isEqualTo("HF");
		assertThat(C.repository("HF").url()).isEqualTo("https://huggingface.co");
		assertThat(C.defaultModelEntry().file()).isEqualTo("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf");
		assertThat(C.defaultModelEntry().repository()).isEqualTo("HF");
	}

	@Test
	void everySupportedModelHasAPinnedHuggingFaceCheckout() {
		assertThat(C.models()).hasSize(6);
		for (SupportedModel m : C.models())
			assertThat(C.checkout(m)).as(m.id())
					.matches("https://huggingface\\.co/[\\w.-]+/[\\w.-]+/resolve/[0-9a-f]{40}/[\\w.-]+\\.(gguf|llamafile)")
					.endsWith("/" + m.file());
	}

	@Test
	void theDefaultModelsCheckoutIsTheKnownHubUrl() {
		assertThat(C.checkout(C.defaultModelEntry())).isEqualTo("https://huggingface.co/TheBloke/"
				+ "TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/52e7645ba7c309695bec7ac98f4f005b139cf465/"
				+ "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf");
	}

	@Test
	void aModelOfAnUnlistedRepositoryIsRejected() {
		SupportedModel m = new SupportedModel("x", "x", "NOPE", "a/b", "abc", "x.gguf", 1, "0".repeat(64));
		assertThatThrownBy(() -> new ModelCatalog("HF", "x",
				List.of(new ModelRepository("HF", "Hugging Face", "https://huggingface.co")), List.of(m)))
				.hasMessageContaining("unknown repository NOPE");
	}

	@Test
	void aDefaultModelThatIsNotListedIsRejected() {
		SupportedModel m = new SupportedModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, "0".repeat(64));
		assertThatThrownBy(() -> new ModelCatalog("HF", "y",
				List.of(new ModelRepository("HF", "Hugging Face", "https://huggingface.co")), List.of(m)))
				.hasMessageContaining("default model y");
	}

	@Test
	void aShaThatIsNotSixtyFourHexDigitsIsRejected() {
		SupportedModel m = new SupportedModel("x", "x", "HF", "a/b", "abc", "x.gguf", 1, "abc");
		assertThatThrownBy(() -> new ModelCatalog("HF", "x",
				List.of(new ModelRepository("HF", "Hugging Face", "https://huggingface.co")), List.of(m)))
				.hasMessageContaining("sha256");
	}
}
