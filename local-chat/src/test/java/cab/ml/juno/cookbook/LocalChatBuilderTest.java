package cab.ml.juno.cookbook;

import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.nio.file.Path;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/** {@link LocalChat.Builder} guards; no model file needed. */
class LocalChatBuilderTest {

	@Test
	@DisplayName("builder rejects null modelPath")
	void builderRejectsNullModelPath() {
		assertThatThrownBy(() -> LocalChat.builder(null)).isInstanceOf(IllegalArgumentException.class);
	}

	@Test
	@DisplayName("builder rejects null samplingParams")
	void builderRejectsNullSamplingParams() {
		assertThatThrownBy(() -> LocalChat.builder(Path.of("/tmp/model.gguf")).samplingParams(null))
				.isInstanceOf(IllegalArgumentException.class);
	}
}
