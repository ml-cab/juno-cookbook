package cab.ml.juno.cookbook.router;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.util.LinkedHashMap;
import java.util.Map;

import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import cab.ml.juno.player.LoraProfile;

/**
 * Builds the router at startup, so a wrong configuration stops the application before it serves anything: an
 * unknown routing mode, an adapter without a name, profile or URL, a duplicate name, a profile file that is not a
 * profile, or profiles of another embedding model than {@code router.encoder}.
 */
@Configuration
@EnableConfigurationProperties(RouterProperties.class)
public class RouterConfig {

	@Bean(destroyMethod = "close")
	public JunoEmbedder routerEmbedder(RouterProperties props) throws IOException, InterruptedException {
		props.requireRouting();
		return JunoEmbedder.open(props.getEncoder());
	}

	@Bean
	public ProfileRouter profileRouter(RouterProperties props, JunoEmbedder embedder) throws IOException {
		Map<String, LoraProfile> profiles = new LinkedHashMap<>();
		for (RouterProperties.Adapter a : props.getAdapters()) {
			if (a.getName() == null || a.getProfile() == null || a.getUrl() == null && !props.perRequest())
				throw new IllegalArgumentException("every router.adapters entry needs name, profile and url "
						+ "(url not with router.routing=per-request)");
			if (profiles.put(a.getName(), LoraProfile.read(a.getProfile())) != null)
				throw new IllegalArgumentException("adapter " + a.getName() + " is configured twice");
		}
		return new ProfileRouter(profiles, embedder, props.getFloor());
	}

	/** Route name to the Juno server that answers it: each adapter's, and {@code base}. */
	@Bean
	public Map<String, URI> routeUpstreams(RouterProperties props) {
		Map<String, URI> out = new LinkedHashMap<>();
		for (RouterProperties.Adapter a : props.getAdapters())
			out.put(a.getName(), props.perRequest() ? props.getServeUrl() : a.getUrl());
		out.put(ProfileRouter.BASE, props.perRequest() ? props.getServeUrl() : props.getBaseUrl());
		return out;
	}

	@Bean
	public SemanticCache semanticCache(RouterProperties props) {
		return new SemanticCache(props.getCacheThreshold(), props.getCacheEntries());
	}

	@Bean
	public HttpClient routerHttpClient(RouterProperties props) {
		return HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).connectTimeout(props.connectTimeout())
				.followRedirects(HttpClient.Redirect.NEVER).build();
	}
}
