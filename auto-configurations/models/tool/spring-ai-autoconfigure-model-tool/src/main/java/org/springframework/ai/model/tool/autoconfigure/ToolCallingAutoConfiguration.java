/*
 * Copyright 2023-present the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.springframework.ai.model.tool.autoconfigure;

import java.util.ArrayList;
import java.util.List;

import io.micrometer.observation.ObservationRegistry;
import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;
import org.jspecify.annotations.Nullable;

import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.model.tool.ToolCallingManager;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.ToolCallbackProvider;
import org.springframework.ai.tool.execution.DefaultToolExecutionExceptionProcessor;
import org.springframework.ai.tool.execution.ToolExecutionExceptionProcessor;
import org.springframework.ai.tool.observation.ToolCallingContentObservationFilter;
import org.springframework.ai.tool.observation.ToolCallingObservationConvention;
import org.springframework.ai.tool.resolution.DelegatingToolCallbackResolver;
import org.springframework.ai.tool.resolution.StaticToolCallbackResolver;
import org.springframework.ai.tool.resolution.ToolCallbackResolver;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.boot.autoconfigure.AutoConfiguration;
import org.springframework.boot.autoconfigure.condition.ConditionalOnClass;
import org.springframework.boot.autoconfigure.condition.ConditionalOnMissingBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.support.GenericApplicationContext;
import org.springframework.core.ResolvableType;
import org.springframework.util.ClassUtils;

/**
 * Auto-configuration for common tool calling features of {@link ChatModel}.
 * <p>
 * 中文导读：装配工具名称解析器、执行异常处理器与 ToolCallingManager，并绑定
 * {@code spring.ai.tools} 下的属性。它只准备执行基础设施，启动时不会调用业务工具。
 * <p>
 * 供应商模型使用管理器把回调转成工具定义，ChatClient 的 {@code ToolCallingAdvisor}
 * 使用管理器执行模型提出的调用；“工具可被解析”和“本轮允许执行”属于不同职责。
 * 每个基础设施 Bean 都有缺失条件，应用可以替换其中一层，保留其余默认装配。
 *
 * @author Thomas Vitale
 * @author Christian Tzolov
 * @author Daniel Garnier-Moiroux
 * @since 1.0.0
 */
@AutoConfiguration
@ConditionalOnClass(ChatModel.class)
@EnableConfigurationProperties(ToolCallingProperties.class)
public class ToolCallingAutoConfiguration {

	private static final Log logger = LogFactory.getLog(ToolCallingAutoConfiguration.class);

	/**
	 * Value a {@code spring.ai.tools.limits.*} property can be set to in order to disable
	 * that limit entirely, translated into the corresponding
	 * {@code unlimited*}/{@code excludeToolFromLimit} builder call below.
	 */
	private static final int UNLIMITED = -1;

	/**
	 * The default {@link ToolCallbackResolver} resolves tools by name for methods,
	 * functions, and {@link ToolCallbackProvider} beans.
	 * <p>
	 * MCP providers are excluded, to avoid initializing them early with #listTools().
	 * <p>
	 * 当前装配收集ToolCallback Bean，以及非MCP的ToolCallbackProvider提供的回调，
	 * 放入StaticToolCallbackResolver。普通Java工具方法需要先包装成回调，
	 * 此方法不会只凭任意业务Bean的名称就反射执行它。
	 */
	@Bean
	@ConditionalOnMissingBean
	ToolCallbackResolver toolCallbackResolver(
			GenericApplicationContext applicationContext, // @formatter:off
			List<ToolCallback> toolCallbacks,
			// Deprecated in favor of the tcbProviders. Kept for backward compatibility.
			ObjectProvider<List<ToolCallbackProvider>> tcbProviderList,
			ObjectProvider<ToolCallbackProvider> tcbProviders) { // @formatter:on

		// 1. 直接注册的回调作为基础集合；Provider 还有旧式 List Bean 和独立 Bean 两条兼容入口。
		List<ToolCallback> allFunctionAndToolCallbacks = new ArrayList<>(toolCallbacks);

		// Merge ToolCallbackProviders from both ObjectProviders.
		List<ToolCallbackProvider> totalToolCallbackProviders = new ArrayList<>(
				tcbProviderList.stream().flatMap(List::stream).toList());
		totalToolCallbackProviders.addAll(tcbProviders.stream().toList());

		// De-duplicate ToolCallbackProviders
		totalToolCallbackProviders = totalToolCallbackProviders.stream().distinct().toList();

		// 2. Provider 去重后取回调。MCP Provider 的取值可能触发远程发现，故在此明确排除。
		totalToolCallbackProviders.stream()
				.filter(pr -> !isMcpToolCallbackProvider(ResolvableType.forInstance(pr)))
				.map(pr -> List.of(pr.getToolCallbacks()))
				.forEach(allFunctionAndToolCallbacks::addAll);

		// 3. 当前默认委托链只有静态解析器，解析目标是工具定义中的名称。
		var staticToolCallbackResolver = new StaticToolCallbackResolver(allFunctionAndToolCallbacks);

		return new DelegatingToolCallbackResolver(List.of(staticToolCallbackResolver));
	}

	private static boolean isMcpToolCallbackProvider(ResolvableType type) {
		// 按完整类型名识别并沿父类递归，避免当前自动配置模块对 MCP 实现建立编译依赖。
		if (type.getType().getTypeName().equals("org.springframework.ai.mcp.SyncMcpToolCallbackProvider")
				|| type.getType().getTypeName().equals("org.springframework.ai.mcp.AsyncMcpToolCallbackProvider")) {
			return true;
		}
		var superType = type.getSuperType();
		return superType != ResolvableType.NONE && isMcpToolCallbackProvider(superType);
	}

	@Bean
	@ConditionalOnMissingBean
	ToolExecutionExceptionProcessor toolExecutionExceptionProcessor(ToolCallingProperties properties) {
		// 异常策略由管理器执行工具时使用，和远程模型SDK的HTTP重试/异常处理是两条链路。
		ArrayList<Class<? extends RuntimeException>> rethrownExceptions = new ArrayList<>();

		// ClientAuthorizationException is used by Spring Security in oauth2 flows,
		// for example with ServletOAuth2AuthorizedClientExchangeFilterFunction and
		// OAuth2ClientHttpRequestInterceptor.
		Class<? extends RuntimeException> oauth2Exception = getClassOrNull(
				"org.springframework.security.oauth2.client.ClientAuthorizationException");
		if (oauth2Exception != null) {
			rethrownExceptions.add(oauth2Exception);
		}

		// OAuth2 授权异常保留原异常向外抛出；其余按处理器的异常类型规则和 alwaysThrow 设置处理。
		// alwaysThrow=false 允许普通工具运行时失败转成结果文本，并非吞掉所有异常。
		return DefaultToolExecutionExceptionProcessor.builder()
				.alwaysThrow(properties.isThrowExceptionOnError())
				.rethrowExceptions(rethrownExceptions)
				.build();
	}

	@Bean
	@ConditionalOnMissingBean
	ToolCallingManager toolCallingManager(
			ToolCallbackResolver toolCallbackResolver,
			ToolExecutionExceptionProcessor toolExecutionExceptionProcessor,
			ToolCallingProperties properties,
			ObjectProvider<ObservationRegistry> observationRegistry,
			ObjectProvider<ToolCallingObservationConvention> observationConvention) {

		// 容器中的管理器可供ChatClient的工具Advisor和OpenAiChatModel共用。
		// Advisor调用它执行工具，模型适配器用它提取随请求发送的工具定义。
		var builder = ToolCallingManager.builder()
				.observationRegistry(observationRegistry.getIfUnique(() -> ObservationRegistry.NOOP))
				.toolCallbackResolver(toolCallbackResolver)
				.toolExecutionExceptionProcessor(toolExecutionExceptionProcessor)
				.resolutionFallbackEnabled(properties.getResolution().getFallback().isEnabled());

		// 2. 把配置值翻译为Builder契约：-1表示显式不限次数，null则保留Builder自己的默认值。
		// 先设置每工具默认值，再设置指定工具覆盖和排除项，最后设置整轮总次数上限。
		ToolCallingProperties.Limits limits = properties.getLimits();

		Integer maxCallsPerToolDefault = limits.getMaxCallsPerToolDefault();
		if (maxCallsPerToolDefault != null) {
			if (maxCallsPerToolDefault == UNLIMITED) {
				builder.unlimitedCallsPerTool();
			} else {
				builder.maxCallsPerTool(maxCallsPerToolDefault);
			}
		}

		limits.getMaxCallsPerTool().forEach((toolName, maxCalls) -> {
			if (maxCalls == UNLIMITED) {
				builder.excludeToolFromLimit(toolName);
			} else {
				builder.maxCallsPerTool(toolName, maxCalls);
			}
		});

		// 排除只免除该工具的单工具上限，调用仍计入 maxTotalToolCalls。
		limits.getExcludedTools().forEach(builder::excludeToolFromLimit);

		Integer maxTotalToolCalls = limits.getMaxTotalToolCalls();
		if (maxTotalToolCalls != null) {
			if (maxTotalToolCalls == UNLIMITED) {
				builder.unlimitedTotalToolCalls();
			} else {
				builder.maxTotalToolCalls(maxTotalToolCalls);
			}
		}

		// 达到限制后的行为由配置决定，实际计数和执行阶段的判断在管理器内部完成。
		builder.onLimitExceeded(limits.getOnLimitExceeded());

		var toolCallingManager = builder.build();

		observationConvention.ifAvailable(toolCallingManager::setObservationConvention);

		return toolCallingManager;
	}

	@Bean
	@ConditionalOnMissingBean
	@ConditionalOnProperty(prefix = ToolCallingProperties.CONFIG_PREFIX + ".observations", name = "include-content",
			havingValue = "true")
	ToolCallingContentObservationFilter toolCallingContentObservationFilter() {
		// 只有显式 include-content=true 才把工具参数与结果纳入 Observation，基础指标不依赖此过滤器。
		logger.warn(
				"You have enabled the inclusion of the tool call arguments and result in the observations, with the risk of exposing sensitive or private information. Please, be careful!");
		return new ToolCallingContentObservationFilter();
	}

	private static @Nullable Class<? extends RuntimeException> getClassOrNull(String className) {
		try {
			Class<?> clazz = ClassUtils.forName(className, null);
			if (RuntimeException.class.isAssignableFrom(clazz)) {
				return (Class<? extends RuntimeException>) clazz;
			} else {
				if (logger.isDebugEnabled()) {
					logger.debug("Class " + className + " is not a subclass of RuntimeException");
				}
			}
		} catch (ClassNotFoundException e) {
			if (logger.isDebugEnabled()) {
				logger.debug("Cannot load class: " + className);
			}
		} catch (Exception e) {
			if (logger.isDebugEnabled()) {
				logger.debug("Error loading class: " + className, e);
			}
		}
		return null;
	}

}
