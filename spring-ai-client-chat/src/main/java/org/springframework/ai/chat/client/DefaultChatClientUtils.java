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

package org.springframework.ai.chat.client;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;

import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.chat.prompt.Prompt.Builder;
import org.springframework.ai.chat.prompt.PromptTemplate;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.util.Assert;
import org.springframework.util.CollectionUtils;
import org.springframework.util.StringUtils;

/**
 * Utilities for supporting the {@link DefaultChatClient} implementation.
 * <p>
 * 中文导读：这是 fluent API 与模型领域对象之间的转换边界。
 * 输入是尚未渲染的请求 Spec，输出包含两部分：发给模型的 Prompt，以及供 Advisor
 * 在本地传递状态的 context。只有显式被 Advisor 写进 Prompt 的上下文才会进入模型请求。
 * 本方法由 call()/stream() 创建响应 Spec 时调用，尚不执行模型网络请求。
 *
 * @author Thomas Vitale
 * @author Sun Yuhan
 * @author Sebastien Deleuze
 * @since 1.0.0
 */
final class DefaultChatClientUtils {

	private DefaultChatClientUtils() {
		// prevents instantiation
	}

	/**
	 * 个方法只有短短 100 行，却是 Spring AI ChatClient 流畅 DSL 与底层模型领域对象（Prompt / ChatOptions / Advisor context）之间的总装配车间。
	 *
	 * 在使用ChatClient时，先调用的.system(...)、.user(...)、.messages(...)、.tools(...)、.options(...)、.advisors(...)全都只是把原料堆进
	 * DefaultChatClientRequestSpec这个临时草稿本，既不渲染模板，也不合并选项，更不展开动态工具。
	 *
	 * 直到调用.call()或.stream()时，DefaultChatClientRequestSpec会把this交给DefaultChatClientUtils.toChatClientRequest(this)，
	 * 把“散装原料”一次性加工成标准化的ChatClientRequest信封（包含Prompt和context），交给后续的Advisor链使用。
	 *
	 * @param inputRequest
	 * @return
	 */
	static ChatClientRequest toChatClientRequest(DefaultChatClient.DefaultChatClientRequestSpec inputRequest) {
		Assert.notNull(inputRequest, "inputRequest cannot be null");

		/*
		 * ==========* MESSAGES * ==========
		 */

		List<Message> processedMessages = new ArrayList<>();

		// 消息顺序有语义：显式system文本在前，messages(...)中的历史消息居中，当前user在后。
		// messages(...) 已是 Message 对象，原样加入，不会再次经过这里的模板渲染。
		/**
		 * 消息位置固定在最前：生成的SystemMessage始终排在Prompt消息列表的第一位（顺序固定为：SystemMessage → messages(...) → UserMessage）。
		 * 没有文本则不会生成消息：如果既没配defaultSystem，也没调用text(...)，即使在system(s -> s.param(...).metadata(...))里传了参数或元数据，因为StringUtils.hasText(processedSystemText)为 false，这些参数和元数据会被直接忽略。
		 * 四套Map严格隔离：systemParams、userParams、advisorParams、toolContext互相独立、不会自动互通；给system传的param不会渲染到user模板里，也不会进入ChatClientRequest.context()。
		 */
		// System Text => First in the list
		String processedSystemText = inputRequest.getSystemText();
		if (StringUtils.hasText(processedSystemText)) {
			/**
			 * systemParams与userParams分开，避免相互覆盖。
			 *
			 * 如果既没配 defaultSystem 也没给 systemText，只写 .system(s -> s.param("a", 1).metadata("k", "v"))，不会生成任何 SystemMessage
			 *
			 * 只有提供变量时才调用渲染器；,添加CollectionUtils.isEmpty判断的目的是为了
			 * 1.性能避免无意义解析
			 * 2.为了安全：若用户的提问里自带JSON字符串（如请解析{"code": 200}），而又没传任何userParams，直接跳过StTemplateRenderer就不会误把{"code": 200}当作非法模板占位符而抛异常！
			 */
			if (!CollectionUtils.isEmpty(inputRequest.getSystemParams())) {
				// systemParams非空才执行模板渲染,
				processedSystemText = PromptTemplate.builder()
					.template(processedSystemText)
					.variables(inputRequest.getSystemParams())
					.renderer(inputRequest.getTemplateRenderer())
					.build()
					.render();
			}
			// 同时带上 systemMetadat
			processedMessages.add(SystemMessage.builder()
				.text(processedSystemText)
				.metadata(inputRequest.getSystemMetadata())
				.build());
		}

		// Messages => In the middle of the list
		// 常用于传入历史对话或预构造的 Message,直接 addAll，原样透传、不做模板渲染
		if (!CollectionUtils.isEmpty(inputRequest.getMessages())) {
			processedMessages.addAll(inputRequest.getMessages());
		}

		// User Text => Last in the list
		String processedUserText = inputRequest.getUserText();
		if (StringUtils.hasText(processedUserText)) {
			// 注意：如果只传入media没有text，图片是不会发给大模型的
			if (!CollectionUtils.isEmpty(inputRequest.getUserParams())) {
				// userParams 非空才渲染
				processedUserText = PromptTemplate.builder()
					.template(processedUserText)
					.variables(inputRequest.getUserParams())
					.renderer(inputRequest.getTemplateRenderer())
					.build()
					.render();
			}
			// 同时挂载 media（多模态）和 userMetadata
			processedMessages.add(UserMessage.builder()
				.text(processedUserText)
				.media(inputRequest.getMedia())
				.metadata(inputRequest.getUserMetadata())
				.build());
		}

		/*
		 * ==========* OPTIONS * ==========
		 */

		/**
		 * 之所以先mutate再combineWith：
		 * 若底层用的是OpenAiChatModel，它默认的getOptions()是一个OpenAiChatOptions（比如配了model="gpt-4o"、temperature=0.7、seed=42等OpenAI专有参数）
		 * mutate返回的是最具体的子类Builder——OpenAiChatOptions.Builder（它同时实现了ToolCallingChatOptions.Builder和StructuredOutputChatOptions.Builder），
		 * 并且已经预填了ChatModel的所有默认值。
		 * combineWith把用户在.options(...)中设置的非null字段合并到builder上，null字段保持底层默认值不变。
		 * 即使用户在请求里只传了厂商无关的通用ChatOptions.builder().temperature(0.2)，由于调用的是builder.combineWith(other)（以builder为主体），
		 * 返回的依然是OpenAiChatOptions.Builder！既保留了OpenAI专有配置，又让instanceof ToolCallingChatOptions.Builder依然成立！
		 */
		ChatOptions.Builder<?> builder = inputRequest.getChatModel().getOptions().mutate();
		if (inputRequest.getOptionsCustomizer() != null) {
			builder = builder.combineWith(inputRequest.getOptionsCustomizer());
		}

		// 以OpenAiChatModel为例，其options就是OpenAiChatOptions.Builder，其实现了ToolCallingChatOptions.Builder和StructuredOutputChatOptions.Builder
		if (builder instanceof ToolCallingChatOptions.Builder<?> tbuilder) {

			// 汇总直接注册的回调和Provider在构建请求时返回的回调，再按工具名校验重复。
			List<ToolCallback> toolCallbacks = new ArrayList<>(inputRequest.getToolCallbacks());
			for (var provider : inputRequest.getToolCallbackProviders()) {
				toolCallbacks.addAll(java.util.List.of(provider.getToolCallbacks()));
			}

			if (!toolCallbacks.isEmpty()) {
				// 如果存在重复的工具名称直接抛出异常
				ToolCallingChatOptions.validateToolCallbacks(toolCallbacks);
				tbuilder.toolCallbacks(toolCallbacks);
			}

			if (!inputRequest.getToolContext().isEmpty()) {
				// ToolContext 是交给本地工具执行的上下文，不是模型生成的工具 JSON 参数。
				tbuilder.toolContext(inputRequest.getToolContext());
			}

		}

		ChatOptions processedChatOptions = builder.build();

		/*
		 * ==========* REQUEST * ==========
		 */

		// 将advisorParams复制到请求context，供后续Advisor读取会话ID、检索过滤条件等参数。
		Builder promptBuilder = Prompt.builder().messages(processedMessages).chatOptions(processedChatOptions);
		return ChatClientRequest.builder()
			.prompt(promptBuilder.build())
			// 为本次请求做了一份独立拷贝（防止后续修改反过来污染inputRequest.advisorParams），同时借助ConcurrentHashMap拒绝null key/value的特性起到了防御校验作用。
			.context(new ConcurrentHashMap<>(inputRequest.getAdvisorParams()))
			.build();
	}

}
