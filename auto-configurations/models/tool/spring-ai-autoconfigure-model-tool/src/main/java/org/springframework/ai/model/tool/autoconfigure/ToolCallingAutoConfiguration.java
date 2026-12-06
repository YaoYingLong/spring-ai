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
// 只要 classpath 有 spring-ai-model 中的 ChatModel 就生效
@ConditionalOnClass(ChatModel.class)
// 自动注册并绑定 spring.ai.tools.* 属性 Bean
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
	 * 当前装配收集ToolCallback Bean，以及非MCP的ToolCallbackProvider提供的回调，放入StaticToolCallbackResolver。
	 * 普通Java工具方法需要先包装成回调，此方法不会只凭任意业务Bean的名称就反射执行它。
	 *
	 * 注意普通 Spring @Service，上面有 @Tool，但【没有】包装成 ToolCallback / ToolCallbackProvider Bean
	 * 它【不会】进入 ToolCallingAutoConfiguration 的 ToolCallbackResolver！
	 *
	 * 只注入ToolCallback和ToolCallbackProvider类型的Bean，不会扫描所有普通Bean上的@Tool。要么把它传给chatClient.prompt().tools(myService)
	 * （在DefaultChatClientRequestSpec.tools()里现转成MethodToolCallback），要么显式注册一个@Bean ToolCallbackProvider包装它。
	 *
	 * 注册了@Bean ToolCallback不是所有ChatClient请求都会自动带上这个工具, 注册为@Bean ToolCallback只会让它进入StaticToolCallbackResolver。
	 * 发给大模型的工具定义（Schema）完全由本次请求的ToolCallingChatOptions.getToolCallbacks()决定（通过 .tools(...)或.defaultTools(...) 挂载）
	 *
	 * 扩展：可以通过自定义ToolCallbackResolver比如@Bean ToolCallbackResolver（可包装 StaticToolCallbackResolver）来支持从数据库/远程注册中心动态按名解析工具
	 */
	@Bean
	@ConditionalOnMissingBean
	ToolCallbackResolver toolCallbackResolver(
			GenericApplicationContext applicationContext, // @formatter:off
			// 这个其实是获取业务自己定义的List<ToolCallback>的Bean，如通过@Bean注册的所有的单个工具Bean如FunctionToolCallback或MethodToolCallback
			// 容器中如果不存在Spring自动注入空列表[]，不报错
			List<ToolCallback> toolCallbacks,
			// Deprecated in favor of the tcbProviders. Kept for backward compatibility.
			// 旧式写法：业务代码注册了@Bean List<ToolCallbackProvider> xxx()集合Bean
			ObjectProvider<List<ToolCallbackProvider>> tcbProviderList,
			// 所有独立@Bean ToolCallbackProvider：包括业务注册的MethodToolCallbackProvider、StaticToolCallbackProvider，以及MCP自动装配的Sync/AsyncMcpToolCallbackProvider
			ObjectProvider<ToolCallbackProvider> tcbProviders) { // @formatter:on

		// 1. 直接注册的回调作为基础集合；Provider还有旧式List Bean和独立Bean两条兼容入口。
		List<ToolCallback> allFunctionAndToolCallbacks = new ArrayList<>(toolCallbacks);

		// 合并tcbProviderList和tcbProviders两个ToolCallbackProvider集合，List<ToolCallbackProvider>是旧的
		List<ToolCallbackProvider> totalToolCallbackProviders = new ArrayList<>(
				// 如果容器中不存在时.stream()返回空流，安全跳过
				tcbProviderList.stream().flatMap(List::stream).toList());
		totalToolCallbackProviders.addAll(tcbProviders.stream().toList());

		// 去除重复的ToolCallbackProvider
		totalToolCallbackProviders = totalToolCallbackProviders.stream().distinct().toList();

		/**
		 * Provider去重后取回调。MCP Provider的取值可能触发远程发现，故在此明确排除。排除的原因是避免启动期阻塞/失败：
		 * Sync/AsyncMcpToolCallbackProvider.getToolCallbacks()会向远端MCP Server发起listTools()网络/进程握手；
		 * 如果启动装配ToolCallbackResolver时就调用，不仅拖慢启动，还会破坏按需初始化。
		 *
		 * isMcpToolCallbackProvider使用字符串比较org.springframework.ai.mcp.SyncMcpToolCallbackProvider并沿getSuperType()递归检查父类（兼容代理/子类），
		 * 这样spring-ai-autoconfigure-model-tool无需在pom.xml依赖MCP模块
		 */
		totalToolCallbackProviders.stream()
				// 过滤掉SyncMcpToolCallbackProvider或AsyncMcpToolCallbackProvider以及其子类
				.filter(pr -> !isMcpToolCallbackProvider(ResolvableType.forInstance(pr)))
				// 其实就是获取到所有的ToolCallbackProvider的ToolCallback[]
				.map(pr -> List.of(pr.getToolCallbacks()))
				// 将获取到的所有的ToolCallbackProvider的ToolCallback[]添加到allFunctionAndToolCallbacks中
				.forEach(allFunctionAndToolCallbacks::addAll);

		// 3. 当前默认委托链只有静态解析器，解析目标是工具定义中的名称。
		var staticToolCallbackResolver = new StaticToolCallbackResolver(allFunctionAndToolCallbacks);

		/**
		 * 放进 Resolver ≠ 自动给大模型用！
		 *
		 * 发给模型的工具只来自本次请求的ChatClient.prompt().tools(...)或defaultTools(...)，resolveToolDefinitions()绝不会扫描ToolCallbackResolver。
		 * 执行兜底默认关闭：自2.0.1起resolutionFallbackEnabled默认为false。只有显式配了spring.ai.tools.resolution.fallback.enabled=true
		 * 模型点名了未挂载到本次请求的工具时，才会回退查这个ToolCallbackResolver
		 */
		return new DelegatingToolCallbackResolver(List.of(staticToolCallbackResolver));
	}

	/**
	 * 按完整类型名识别并沿父类递归，避免当前自动配置模块对MCP实现建立编译依赖。因为会触发
	 * MCP 工具是在你显式调用 .tools(mcpProvider) 并在 DefaultChatClientUtils.toChatClientRequest() 组装请求时才懒展开的
	 */
	private static boolean isMcpToolCallbackProvider(ResolvableType type) {
		// 按完整类型名识别并沿父类递归，避免当前自动配置模块对MCP实现建立编译依赖。
		if (type.getType().getTypeName().equals("org.springframework.ai.mcp.SyncMcpToolCallbackProvider")
				|| type.getType().getTypeName().equals("org.springframework.ai.mcp.AsyncMcpToolCallbackProvider")) {
			return true;
		}
		var superType = type.getSuperType();
		// 递归父类类型判断是不是SyncMcpToolCallbackProvider或AsyncMcpToolCallbackProvider
		return superType != ResolvableType.NONE && isMcpToolCallbackProvider(superType);
	}

	/**
	 * 决定工具抛异常时“重抛”还是“转文本喂给模型”
	 * <p>
	 * 工具内部抛出的 cause
	 * 1.普通 RuntimeException（如 IllegalArgumentException、业务异常），根据alwaysThrow的值决定是转为错误字符串封装进ToolResponseMessage发回大模型让模型重试或向用户解释，
	 * 还是重抛ToolExecutionException中断本次对话，交给调用方catch
	 * 2.白名单RuntimeException（如 OAuth2 ClientAuthorizationException）直接抛ClientAuthorizationException，确保Spring Security触发OAuth2重新授权
	 * 3.受检异常/严重错误（IOException、SQLException、OutOfMemoryError）直接重抛ToolExecutionException即使alwaysThrow=false也绝不吞掉！直接重抛ToolExecutionException
	 * <p>
	 * 注意：这个处理器只负责本地工具方法执行期间抛出的ToolExecutionException；大模型HTTP接口超时/429重试走的是各自模型SDK（如 OpenAI SDK）的链路，与这里无关
	 *
	 * 可以通过自定义ToolExecutionExceptionProcessor的Bean来把特定业务异常（如 RateLimitException）加入重抛白名单
	 */
	@Bean
	@ConditionalOnMissingBean
	ToolExecutionExceptionProcessor toolExecutionExceptionProcessor(ToolCallingProperties properties) {
		// 异常策略由管理器执行工具时使用，和远程模型SDK的HTTP重试/异常处理是两条链路。
		ArrayList<Class<? extends RuntimeException>> rethrownExceptions = new ArrayList<>();

		// ClientAuthorizationException is used by Spring Security in oauth2 flows,
		// for example with ServletOAuth2AuthorizedClientExchangeFilterFunction and
		// OAuth2ClientHttpRequestInterceptor.
		// 反射软探测Spring Security OAuth2
		Class<? extends RuntimeException> oauth2Exception = getClassOrNull(
				"org.springframework.security.oauth2.client.ClientAuthorizationException");
		if (oauth2Exception != null) {
			rethrownExceptions.add(oauth2Exception);
		}

		// OAuth2授权异常保留原异常向外抛出；其余按处理器的异常类型规则和alwaysThrow设置处理。
		// alwaysThrow=false允许普通工具运行时失败转成结果文本，并非吞掉所有异常。
		return DefaultToolExecutionExceptionProcessor.builder()
				// 默认值为false，允许普通工具运行时失败转成结果文本，并非吞掉所有异常
				// 只有cause instanceof RuntimeException（且不在rethrownExceptions白名单中）才会在alwaysThrow=false时转为文本返回给模型
				.alwaysThrow(properties.isThrowExceptionOnError())
				// 异常白名单，不受alwaysThrow控制，如果alwaysThrow为false，且异常在白名单内依然抛异常
				.rethrowExceptions(rethrownExceptions)
				.build();
	}

	/**
	 * 核心管理器 ToolCallingManager 组装上述两层 + 限额 + fallback + 观测
	 *
	 * @param toolCallbackResolver：在DefaultToolCallingManager里的用途仅当resolutionFallbackEnabled=true且请求选项中找不到该工具名时，按名称补查回调
	 * @param toolExecutionExceptionProcessor：在executeToolCall()的catch(ToolExecutionException)中决定返回错误文本还是向外抛异常
	 * @param properties：提供resolution.fallback.enabled以及limits.*五项防死循环限额配置
	 * @param observationRegistry：为每次工具调用创建Micrometer Observation（记录工具名、耗时、异常等指标与Span）
	 * @param observationConvention：自定义工具调用观测的指标名称、低基数/高基数标签（KeyValues）
	 * @return
	 *
	 * 可以通过自定义@Bean ToolCallingManager把工具调用改成并行执行/加入人工审批拦截
	 */
	@Bean
	@ConditionalOnMissingBean
	ToolCallingManager toolCallingManager(
			// 名称解析器ToolCallbackResolver默认创建，收集静态工具Bean（排除 MCP），调用ToolCallbackResolver的resolve方法传入工具名称直接返回对应的ToolCallback
			ToolCallbackResolver toolCallbackResolver,
			// 异常处理器ToolExecutionExceptionProcessor决定工具抛异常时“重抛”还是“转文本喂给模型”
			ToolExecutionExceptionProcessor toolExecutionExceptionProcessor,
			ToolCallingProperties properties,
			// 可观测相关的：为每次工具调用创建Micrometer Observation（记录工具名、耗时、异常等指标与Span）
			ObjectProvider<ObservationRegistry> observationRegistry,
			// 可观测相关的：自定义工具调用观测的指标名称、低基数/高基数标签（KeyValues）
			ObjectProvider<ToolCallingObservationConvention> observationConvention) {

		// 容器中的管理器可供ChatClient的工具Advisor和OpenAiChatModel共用。
		// Advisor调用它执行工具，模型适配器用它提取随请求发送的工具定义。
		var builder = ToolCallingManager.builder()
				.observationRegistry(observationRegistry.getIfUnique(() -> ObservationRegistry.NOOP))
				.toolCallbackResolver(toolCallbackResolver)
				.toolExecutionExceptionProcessor(toolExecutionExceptionProcessor)
				.resolutionFallbackEnabled(properties.getResolution().getFallback().isEnabled());

		// 把配置值翻译为Builder契约：-1表示显式不限次数，null则保留Builder自己的默认值。 先设置每工具默认值，再设置指定工具覆盖和排除项，最后设置整轮总次数上限。
		// 默认每个工具最大调用40次，默认总的工具调用次数为150次
		ToolCallingProperties.Limits limits = properties.getLimits();

		// 默认每个工具最大调用40次
		Integer maxCallsPerToolDefault = limits.getMaxCallsPerToolDefault();
		if (maxCallsPerToolDefault != null) {
			if (maxCallsPerToolDefault == UNLIMITED) {
				// -1表示显式不限次数
				builder.unlimitedCallsPerTool();
			} else {
				builder.maxCallsPerTool(maxCallsPerToolDefault);
			}
		}

		// 遍历为每个工具名称，单独设置的最大调用次数
		limits.getMaxCallsPerTool().forEach((toolName, maxCalls) -> {
			if (maxCalls == UNLIMITED) {
				// -1表示显式不限次数
				builder.excludeToolFromLimit(toolName);
			} else {
				builder.maxCallsPerTool(toolName, maxCalls);
			}
		});

		// 排除只免除该工具的单工具上限，调用仍计入maxTotalToolCalls。
		// excludedTools（或把某工具单工具上限设为 -1）只免除单工具上限，该工具的每次调用仍然计入整轮总上限max-total-tool-calls（默认 150）要彻底放开总上限，需同时配置 max-total-tool-calls: -1
		limits.getExcludedTools().forEach(builder::excludeToolFromLimit);

		// 默认总的工具调用次数为150次
		Integer maxTotalToolCalls = limits.getMaxTotalToolCalls();
		if (maxTotalToolCalls != null) {
			if (maxTotalToolCalls == UNLIMITED) {
				// -1表示显式不限次数
				builder.unlimitedTotalToolCalls();
			} else {
				builder.maxTotalToolCalls(maxTotalToolCalls);
			}
		}

		// 达到限制后的行为由配置决定，实际计数和执行阶段的判断在管理器内部完成。
		builder.onLimitExceeded(limits.getOnLimitExceeded());

		// 构建返回DefaultToolCallingManager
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
