package cab.ml.juno.cookbook.proxy;

import java.net.http.HttpClient;

import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import cab.ml.juno.player.JunoHttpClient;

@Configuration
@EnableConfigurationProperties(JunoUpstreamProperties.class)
public class JunoConfig {

    @Bean
    public HttpClient junoProxyHttpClient(JunoUpstreamProperties props) {
        return HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(props.connectTimeout())
                .followRedirects(HttpClient.Redirect.NEVER)
                .build();
    }

    @Bean
    public JunoHttpClient junoHttpClient(JunoUpstreamProperties props) {
        return new JunoHttpClient(props.getUrl());
    }
}
