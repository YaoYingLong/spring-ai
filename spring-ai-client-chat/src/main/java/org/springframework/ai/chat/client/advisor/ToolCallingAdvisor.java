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

package org.springframework.ai.chat.client.advisor;

import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

import reactor.core.publisher.Flux;
import reactor.core.scheduler.Schedulers;

import org.springframework.ai.chat.client.ChatClientMessageAggregator;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.api.BaseAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.client.advisor.api.StreamAdvisor;
import org.springframework.ai.chat.client.advisor.api.StreamAdvisorChain;
import org.springframework.ai.chat.client.advisor.api.ToolAdvisor;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.model.tool.ToolCallLimitExceededException;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.model.tool.ToolCallingManager;
import org.springframework.ai.model.tool.ToolExecutionEligibilityChecker;
import org.springframework.ai.model.tool.ToolExecutionResult;
import org.springframework.ai.model.tool.internal.ToolCallReactiveContextHolder;
import org.springframework.core.Ordered;
import org.springframework.util.Assert;

/**
 * Recursive Advisor that disables the internal tool execution flow and instead implements
 * the tool calling loop as part of the advisor chain.
 * <p>
 * It uses the CallAdvisorChainUtil to implement looping advisor chain calls.
 * <p>
 * This enables intercepting the tool calling loop by the rest of the advisors next in the
 * chain.
 * <p>
 * When the prompt options do not implement
 * {@link org.springframework.ai.model.tool.ToolCallingChatOptions} (e.g. for models that
 * don't support tool calling), this advisor passes the request through to the next
 * advisor without modification.
 *
 * <p>
 * 中文导读：这是ChatClient的工具循环入口。当前主链由Advisor发起一轮模型请求，
 * 从ChatResponse识别工具调用，交给ToolCallingManager执行，再携带工具结果发起下一轮。
 * 模型负责生成工具名称和参数，实际Java方法或MCP请求由应用中的ToolCallback执行。
 *
 * <p>
 * 每轮使用 {@code chain.copy(this)} 重建本Advisor之后的链，
 * 因而下游Advisor可以观察每一轮模型请求，位于本Advisor之前的外层Advisor只包围整个循环。
 * 默认记忆Advisor的order更小，位于外层；本类用局部消息历史保留工具的中间请求与结果。
 *
 * <p>
 * 终止条件包括模型不再请求工具、工具批次要求returnDirect，以及Manager以异常报告工具调用超限。
 * 同步路径用do/while，流式路径则等当前响应正常结束并聚合完毕后再衔接下一段Flux。
 * 每轮模型的token用量由UsageAccumulator累计，避免最终结果只报告最后一次模型调用的用量。
 *
 * @author Christian Tzolov
 * @author Jewoo Shin
 * @since 2.0.0
 */
public class ToolCallingAdvisor implements CallAdvisor, StreamAdvisor, ToolAdvisor {

	private static final ChatClientMessageAggregator CHAT_CLIENT_MESSAGE_AGGREGATOR = new ChatClientMessageAggregator();

	/**
	 * Default advisor order. Higher than
	 * {@link org.springframework.ai.chat.client.advisor.api.Advisor#DEFAULT_CHAT_MEMORY_PRECEDENCE_ORDER}
	 * (+200) so that memory advisors at their default order are placed outside this
	 * advisor and do not participate in each tool-call iteration.
	 * <p>
	 * order数值较小的Advisor先处理请求、最后处理响应；默认记忆 +200 在工具 +300 的外层。
	 */
	public static final int DEFAULT_ORDER = Ordered.HIGHEST_PRECEDENCE + 300;

	// 默认按ChatResponse.hasToolCalls()判断是否进入工具执行阶段。
	protected static final ToolExecutionEligibilityChecker DEFAULT_TOOL_EXECUTION_ELIGIBILITY_CHECKER =
			chatResponse -> chatResponse != null && chatResponse.hasToolCalls();

	// 通过ToolCallingAutoConfiguration中自动装配的
	protected final ToolCallingManager toolCallingManager;

	private final ToolExecutionEligibilityChecker toolExecutionEligibilityChecker;

	/**
	 * order越小，越早收到请求，越晚收到响应。排在本节点之后的Advisor会参与每次工具继续轮。
	 */
	private final int advisorOrder;

	private final boolean conversationHistoryEnabled;

	protected ToolCallingAdvisor(ToolCallingManager toolCallingManager,
								 ToolExecutionEligibilityChecker toolExecutionEligibilityChecker, int advisorOrder,
								 boolean conversationHistoryEnabled) {
		Assert.notNull(toolCallingManager, "toolCallingManager must not be null");
		Assert.notNull(toolExecutionEligibilityChecker, "toolExecutionEligibilityChecker must not be null");
		Assert.isTrue(advisorOrder > BaseAdvisor.HIGHEST_PRECEDENCE && advisorOrder < BaseAdvisor.LOWEST_PRECEDENCE,
				"advisorOrder must be between HIGHEST_PRECEDENCE and LOWEST_PRECEDENCE");

		this.toolCallingManager = toolCallingManager;
		this.toolExecutionEligibilityChecker = toolExecutionEligibilityChecker;
		this.advisorOrder = advisorOrder;
		this.conversationHistoryEnabled = conversationHistoryEnabled;
	}

	@Override
	public String getName() {
		return "Tool Calling Advisor";
	}

	@Override
	public int getOrder() {
		return this.advisorOrder;
	}

	// -------------------------------------------------------------------------
	// Call (non-streaming) implementation
	// -------------------------------------------------------------------------

	/**
	 * ToolCallingAdvisor被称为Recursive Advisor（递归/循环型 Advisor）：它在进入节点后，通过一个do-while循环，反复调用自己下游的半条链，
	 * 并在每轮收到工具请求时调用ToolCallingManager执行真正的Java方法或MCP工具，直到满足终止条件才把最终响应交还给上游。
	 *
	 * ChatModel（下游终点ChatModelCallAdvisor）：只负责发一次HTTP请求给LLM，返回“纯文本答案”或“工具调用指令（toolCalls）”。
	 * ToolCallingManager（DefaultToolCallingManager）：只负责单批工具调用的解析、限额检查、串行执行、组装ToolResponseMessage并拼出新历史，不持有跨轮状态，也不调模型。
	 * ToolCallingAdvisor.adviseCall()：总控调度器！负责串联循环、复制下游链、维护双历史、处理3种退出出口、跨轮累加Token用量，并暴露5个Hook给子类扩展。
	 *
	 * @param chatClientRequest
	 * @param callAdvisorChain
	 * @return
	 */
	@Override
	public ChatClientResponse adviseCall(ChatClientRequest chatClientRequest, CallAdvisorChain callAdvisorChain) {
		Assert.notNull(callAdvisorChain, "callAdvisorChain must not be null");
		Assert.notNull(chatClientRequest, "chatClientRequest must not be null");
		// 在DefaultChatClientUtils中将所有的ToolCallback获取设置到ChatOptions中，并将ChatOptions设置到Prompt
		// 这个ChatOptions是具体模型的如OpenAiChatOptions
		ChatOptions options = chatClientRequest.prompt().getOptions();
		// 选项随ChatClientRequest中的Prompt传入；不支持工具选项的模型直接走普通Advisor链
		if (!(options instanceof ToolCallingChatOptions toolCallingChatOptions)) {
			// No tool calling options - skip the tool calling advisor
			// 如果当前Prompt的ChatOptions为null或不是ToolCallingChatOptions（比如某些不支持工具调用的模型配置）， 直接跳过整个工具循环，
			// 甚至不触发doInitializeLoop/doFinalizeLoop，原样交由callAdvisorChain.nextCall(chatClientRequest)继续往下走。
			return callAdvisorChain.nextCall(chatClientRequest);
		}

		// 只要options是ToolCallingChatOptions实例（哪怕当前toolCallbacks为空），就会进入循环——因为后续的doBeforeCall或下游Advisor仍可能在运行时动态注入工具

		// 整个工具循环开始前仅执行一次的Hook，子类可在此做一次性准备（例如ToolSearchToolCallingAdvisor在此建立工具索引、给SystemMessage追加提示）
		chatClientRequest = this.doInitializeLoop(chatClientRequest, callAdvisorChain);

		// 从进入本节点的Prompt取初始消息。外层记忆Advisor可能已在其中加入先前的会话消息。
		var instructions = chatClientRequest.prompt().getInstructions();
		// Always the complete history for this turn, independent of what
		// doGetNextInstructionsForToolCall trims `instructions` down to for forwarding
		// to the rest of the chain (e.g. for a memory advisor nested inside the loop
		// that doesn't itself de-duplicate). This is what the ToolCallingManager sees,
		// so trimming the forwarded prompt never hides earlier rounds from its tool
		// call limit counting.
		/**
		 * 起初instructions与fullTurnHistory指向同一份初始消息列表（可能已经包含外层MessageChatMemoryAdvisor注入的历史对话），后续在工具执行后可能分叉
		 */
		var fullTurnHistory = instructions;

		// instructions是下一次模型调用使用的消息，fullTurnHistory保留各次工具结果供管理器计算限额。
		ChatClientResponse chatClientResponse = null;
		// 每次 adviseCall 独立 new 一个局部变量实例（非成员变量），保证并发请求之间完全线程安全、互不串扰
		UsageAccumulator usageAccumulator = new UsageAccumulator();

		boolean isToolCall = false;

		do {

			/**
			 * 用最新的instructions组装新Prompt：第1轮是用户原始消息；第2轮起则是追加了Assistant(toolCalls) + ToolResponse（或裁剪后）的新消息列表。
			 * 透传chatClientRequest.context()：保证会话ID（CONVERSATION_ID）、结构化输出格式（OUTPUT_FORMAT）等Advisor上下文参数在每一轮都完整保留。
			 */
			var processedChatClientRequest = ChatClientRequest.builder()
					.prompt(new Prompt(instructions, toolCallingChatOptions))
					.context(chatClientRequest.context())
					.build();

			// 扩展hook可以按轮次动态选择工具；下方会重新读取它处理后的选项用于本轮执行。
			processedChatClientRequest = this.doBeforeCall(processedChatClientRequest, callAdvisorChain);

			/**
			 * Re-read the options doBeforeCall() may have mutated (e.g. a subclass
			 * injecting per-iteration tool callbacks) so executeToolCalls() below sees
			 * what was actually sent to the model, not the pre-doBeforeCall snapshot.
			 *
			 * 重读toolCallingChatOptions：如果子类重写doBeforeCall修改了本轮发给模型的工具集（如动态挂载新ToolCallback），
			 * 重新赋值能确保本轮下面executeToolCalls()拿着的是最新工具集，不会出现“模型调了刚注入的新工具、Manager却找不到”的问题
			 */
			toolCallingChatOptions = (ToolCallingChatOptions) processedChatClientRequest.prompt().getOptions();
			Assert.notNull(toolCallingChatOptions,
					"redundant check that should never fail (doBeforeCall must not change the options type away from ToolCallingChatOptions), but here to help NullAway");

			// 整段代码最关键的一行！复制出“排在当前ToolCallingAdvisor之后不包含ToolCallingAdvisor”的一条全新未消费链并执行，最终到达链尾的ChatModelCallAdvisor发起一次LLM请求。
			// 复制不包含当前工具Advisor，避免把每一轮又包装为一个新的完整工具循环。
			chatClientResponse = callAdvisorChain.copy(this).nextCall(processedChatClientRequest);

			// 每轮模型返回后立刻触发，子类可在判断工具前检查或加工响应
			chatClientResponse = this.doAfterCall(chatClientResponse, callAdvisorChain);

			// 获取调用具体的Advisor的响应结果
			ChatResponse chatResponse = chatClientResponse.chatResponse();
			// 无论本轮是触发工具调用还是最终回答，都先把本轮消耗的 Token 累加进总账本
			usageAccumulator.addRoundResponse(chatResponse);
			// 默认实现为chatResponse != null && chatResponse.hasToolCalls()（内部遍历 results 看是否有任意 AssistantMessage.hasToolCalls()）
			// 若为false，跳过下面整个if (isToolCall)，while (false) 自然结束循环
			isToolCall = this.toolExecutionEligibilityChecker.isToolCallResponse(chatResponse);

			if (isToolCall) {
				Assert.notNull(chatResponse, "redundant check that should never fail, but here to help NullAway");

				ToolExecutionResult toolExecutionResult;
				try {
					// 把fullTurnHistory（不是裁剪后的instructions）与最新toolCallingChatOptions包装成Prompt交给ToolCallingManager。
					// Manager在当前线程按for循环串行执行本批所有工具, 这里没有异步派发或工具并行化。
					toolExecutionResult = this.toolCallingManager
							.executeToolCalls(new Prompt(fullTurnHistory, toolCallingChatOptions), chatResponse);
				} catch (ToolCallLimitExceededException ex) {
					// Return the breach as a single generation - directly to the
					// application client instead of looping back to the LLM.
					// 若触发每工具/总次数限额且策略为THROW，不抛给客户端、也不再问模型，而是把违规说明封装成单个Generation并break退出循环
					// 限额是本层显式处理的终止信号；其他未被 Manager 转为工具结果的异常继续向上抛出。
					chatClientResponse = chatClientResponse.mutate()
							.chatResponse(ChatResponse.builder()
									.from(chatResponse)
									.generations(List.of(ex.buildGeneration()))
									.build())
							.build();
					break;
				}

				// fullTurnHistory 变为 [...原历史, AssistantMessage(toolCalls), ToolResponseMessage(results)]
				fullTurnHistory = toolExecutionResult.conversationHistory();

				// 如果本批所有工具的元数据都声明returnDirect=true，直接把工具返回的字符串转成AssistantMessage列表装进ChatResponse并break，省去最后一次让LLM润色的网络调用
				if (toolExecutionResult.returnDirect()) {
					// 把本批 tool 结果转换为 AssistantMessage/Generation，保留工具 ID、名称和结束原因。
					// 直接返回意味着无需再请模型解释结果，并不表示之前的模型请求或工具执行被跳过。
					// Return tool execution result directly to the application client
					// instead of returning it to the LLM.
					chatClientResponse = chatClientResponse.mutate()
							.chatResponse(ChatResponse.builder()
									.from(chatResponse)
									.generations(ToolExecutionResult.buildGenerations(toolExecutionResult))
									.build())
							.build();
					break;
				}

				// 根据conversationHistoryEnabled决定下轮发给下游链的instructions是完整历史还是仅[SystemMessage, 最新ToolResponseMessage]，然后回到do顶部开始下一轮！
				instructions = this.doGetNextInstructionsForToolCall(processedChatClientRequest, chatClientResponse, toolExecutionResult);
			}
		}
		while (isToolCall); // loop until no tool calls are present

		// 无论是自然结束、returnDirect 提前 break，还是超限熔断 break，最终都会汇合到此处
		// 将前几轮累计的总 Token 用量盖章回写到最终 ChatResponse.metadata.usage 上（不会只报最后一轮的用量）
		chatClientResponse = usageAccumulator.applyAccumulatedUsage(chatClientResponse);
		// 调用doFinalizeLoop完成最终收尾，把ChatClientResponse返回给排在ToolCallingAdvisor外层的上游Advisor（例如默认外层MessageChatMemoryAdvisor此时才会把最终回答写入记忆库）。
		return this.doFinalizeLoop(chatClientResponse, callAdvisorChain);
	}

	protected List<Message> doGetNextInstructionsForToolCall(ChatClientRequest chatClientRequest,
															 ChatClientResponse chatClientResponse, ToolExecutionResult toolExecutionResult) {

		if (!this.conversationHistoryEnabled) {
			// 下游记忆Advisor负责补齐历史时，只转发系统指令和最新的ToolResponseMessage。ToolCallingManager仍接收独立累积的fullTurnHistory。
			List<Message> history = toolExecutionResult.conversationHistory();
			if (history.isEmpty()) {
				return history;
			}
			return List.of(chatClientRequest.prompt().getSystemMessage(), history.get(history.size() - 1));
		}
		// 返回全量的消息
		return toolExecutionResult.conversationHistory();
	}

	protected ChatClientResponse doFinalizeLoop(ChatClientResponse chatClientResponse,
												CallAdvisorChain callAdvisorChain) {
		return chatClientResponse;
	}

	protected ChatClientRequest doInitializeLoop(ChatClientRequest chatClientRequest,
												 CallAdvisorChain callAdvisorChain) {
		return chatClientRequest;
	}

	protected ChatClientRequest doBeforeCall(ChatClientRequest chatClientRequest, CallAdvisorChain callAdvisorChain) {
		return chatClientRequest;
	}

	protected ChatClientResponse doAfterCall(ChatClientResponse chatClientResponse, CallAdvisorChain callAdvisorChain) {
		return chatClientResponse;
	}

	// -------------------------------------------------------------------------
	// Streaming implementation
	// -------------------------------------------------------------------------
	@Override
	public Flux<ChatClientResponse> adviseStream(ChatClientRequest chatClientRequest,
												 StreamAdvisorChain streamAdvisorChain) {
		Assert.notNull(streamAdvisorChain, "streamAdvisorChain must not be null");
		Assert.notNull(chatClientRequest, "chatClientRequest must not be null");

		ChatOptions options = chatClientRequest.prompt().getOptions();
		if (!(options instanceof ToolCallingChatOptions toolCallingChatOptions)) {
			// No tool calling options - skip the tool calling advisor
			return streamAdvisorChain.nextStream(chatClientRequest);
		}

		return Flux.defer(() -> {
			// 初始化推迟到订阅时。每个进入这里的订阅都有独立的用量累积状态。
			ChatClientRequest initializedRequest = this.doInitializeLoopStream(chatClientRequest, streamAdvisorChain);
			// Subscription-local accumulator so usage is not shared across subscriptions.
			UsageAccumulator usageAccumulator = new UsageAccumulator();
			List<Message> initialInstructions = initializedRequest.prompt().getInstructions();
			return this.internalStream(streamAdvisorChain, initializedRequest, toolCallingChatOptions,
					initialInstructions, initialInstructions, usageAccumulator);
		});
	}

	private Flux<ChatClientResponse> internalStream(StreamAdvisorChain streamAdvisorChain,
													ChatClientRequest originalRequest, ToolCallingChatOptions toolCallingChatOptions,
													List<Message> instructions, List<Message> fullTurnHistory, UsageAccumulator usageAccumulator) {

		return Flux.deferContextual(contextView -> {
			// Build request with current instructions
			var processedRequest = ChatClientRequest.builder()
					.prompt(new Prompt(instructions, toolCallingChatOptions))
					.context(originalRequest.context())
					.build();

			processedRequest = this.doBeforeStream(processedRequest, streamAdvisorChain);

			// Get a copy of the chain excluding this advisor
			StreamAdvisorChain chainCopy = streamAdvisorChain.copy(this);

			final ChatClientRequest finalRequest = processedRequest;

			Flux<ChatClientResponse> responseFlux = chainCopy.nextStream(processedRequest);

			// Re-read the options doBeforeStream() may have mutated (e.g. a subclass
			// injecting per-iteration tool callbacks) so executeToolCalls() below sees
			// what was actually sent to the model, not the pre-doBeforeStream snapshot.
			ToolCallingChatOptions processedOptions = (ToolCallingChatOptions) finalRequest.prompt().getOptions();
			Assert.notNull(processedOptions,
					"redundant check that should never fail (doBeforeStream must not change the options type away from ToolCallingChatOptions), but here to help NullAway");

			return streamWithToolCallResponses(responseFlux, finalRequest, fullTurnHistory, streamAdvisorChain,
					originalRequest, processedOptions, usageAccumulator);
		});
	}

	private Flux<ChatClientResponse> streamWithToolCallResponses(Flux<ChatClientResponse> responseFlux,
																 ChatClientRequest finalRequest, List<Message> fullTurnHistory, StreamAdvisorChain streamAdvisorChain,
																 ChatClientRequest originalRequest, ToolCallingChatOptions optionsCopy, UsageAccumulator usageAccumulator) {

		AtomicReference<ChatClientResponse> aggregatedResponseRef = new AtomicReference<>();
		// 在本轮纳入用量前取得累计快照，用于修正本轮下发的用量片段。
		ChatResponse previousAccumulatedResponse = usageAccumulator.accumulatedResponse();

		return CHAT_CLIENT_MESSAGE_AGGREGATOR.aggregateChatClientResponse(responseFlux, aggregatedResponseRef::set)
				.map(chatClientResponse -> UsageAccumulator.applyPreviousAccumulatedUsageToChunk(chatClientResponse,
						previousAccumulatedResponse))
				.concatWith(Flux.defer(() -> this.handleToolCallRecursion(aggregatedResponseRef.get(), finalRequest,
						fullTurnHistory, streamAdvisorChain, originalRequest, optionsCopy, usageAccumulator)))
				.filter(ccr -> !this.toolExecutionEligibilityChecker.isToolCallResponse(ccr.chatResponse()));
	}

	/**
	 * Handles tool call detection and recursion after streaming completes. Returns empty
	 * flux if no tool call, or recursive stream if tool call detected.
	 * <p>
	 * 聚合器在正常完成时填入完整响应，concatWith 随后进入本方法。
	 * 这样执行工具时可以拿到完整参数，而不是尚未拼完的 JSON 片段；带工具调用的响应块会被外层过滤。
	 * 未携带工具调用的文本块仍可向外传递，因此本类不是缓存所有中间输出后只发布最终回答。
	 * 如果本轮流报错或订阅在完成前取消，则不会启动 concatWith 中的下一轮工具处理。
	 */
	private Flux<ChatClientResponse> handleToolCallRecursion(ChatClientResponse aggregatedResponse,
															 ChatClientRequest finalRequest, List<Message> fullTurnHistory, StreamAdvisorChain streamAdvisorChain,
															 ChatClientRequest originalRequest, ToolCallingChatOptions optionsCopy, UsageAccumulator usageAccumulator) {

		if (aggregatedResponse == null) {
			return Flux.empty();
		}

		aggregatedResponse = this.doAfterStream(aggregatedResponse, streamAdvisorChain);

		ChatResponse chatResponse = aggregatedResponse.chatResponse();
		ChatResponse accumulatedChatResponse = usageAccumulator.addRoundResponse(chatResponse);
		boolean isToolCall = this.toolExecutionEligibilityChecker.isToolCallResponse(chatResponse);

		if (!isToolCall) {
			// No tool call: the final round's chunks have already been streamed. If that
			// round carried no usage of its own, the usage accumulated from previous
			// rounds was never stamped onto any emitted chunk, so emit a trailing
			// usage-only response to keep the aggregated stream usage correct. Otherwise
			// nothing more needs to be emitted.
			Flux<ChatClientResponse> finalEmissions = UsageAccumulator
					.emitFinalUsageCorrectionIfNecessary(aggregatedResponse, chatResponse, accumulatedChatResponse);
			return this.doFinalizeLoopStream(finalEmissions, streamAdvisorChain);
		}

		Assert.notNull(chatResponse, "redundant check that should never fail, but here to help NullAway");
		final ChatClientResponse finalAggregatedResponse = aggregatedResponse;

		// Execute tool calls on bounded elastic scheduler (tool execution is blocking)
		// ToolCallback 是阻塞接口，所以将本段订阅移到 boundedElastic，避免在模型网络事件线程直接执行。
		// 取消订阅不等于回滚已经执行的工具；正在运行的工具能否停止仍取决于其对中断/取消的支持。
		Flux<ChatClientResponse> toolCallFlux = Flux.deferContextual(ctx -> {
			ToolExecutionResult toolExecutionResult;
			try {
				// 将本订阅 Reactor Context 暂存到当前线程，Manager 用它关联 observation，
				// AsyncMcpToolCallback 用它给内部 block() 创建的新订阅恢复上下文。
				ToolCallReactiveContextHolder.setContext(ctx);
				toolExecutionResult = this.toolCallingManager.executeToolCalls(new Prompt(fullTurnHistory, optionsCopy),
						chatResponse);
			} catch (ToolCallLimitExceededException ex) {
				// A configured tool call limit was hit. Return the breach as a single
				// generation - rather than mixing it with any successful calls from
				// the same batch as if they were equally valid alternative answers -
				// directly to the application client instead of looping back to the
				// LLM.
				ChatClientResponse limitResponse = finalAggregatedResponse.mutate()
						.chatResponse(ChatResponse.builder()
								.from(chatResponse)
								.generations(List.of(ex.buildGeneration()))
								.build())
						.build();
				return Flux.just(usageAccumulator.applyAccumulatedUsage(limitResponse));
			} finally {
				// boundedElastic 线程会复用，必须清理 ThreadLocal，避免下一次工具调用串入前一次上下文。
				ToolCallReactiveContextHolder.clearContext();
			}

			if (toolExecutionResult.returnDirect()) {
				// Return tool execution result directly to the application client
				ChatClientResponse directResponse = finalAggregatedResponse.mutate()
						.chatResponse(ChatResponse.builder()
								.from(chatResponse)
								.generations(ToolExecutionResult.buildGenerations(toolExecutionResult))
								.build())
						.build();
				return Flux.just(usageAccumulator.applyAccumulatedUsage(directResponse));
			} else {
				// Recursive call with updated conversation history
				// 下一段 Flux 在本批工具完成后才建立；完整历史继续传给 Manager，转发历史可由 hook 裁剪。
				List<Message> nextInstructions = this.doGetNextInstructionsForToolCallStream(finalRequest,
						finalAggregatedResponse, toolExecutionResult);
				return this.internalStream(streamAdvisorChain, originalRequest, optionsCopy, nextInstructions,
						toolExecutionResult.conversationHistory(), usageAccumulator);
			}
		});
		return toolCallFlux.subscribeOn(Schedulers.boundedElastic());
	}

	/**
	 * Hook method called at the start of the streaming tool call loop. Subclasses can
	 * override to customize initialization behavior.
	 *
	 * @param chatClientRequest  the initial request
	 * @param streamAdvisorChain the stream advisor chain
	 * @return the potentially modified request
	 */
	protected ChatClientRequest doInitializeLoopStream(ChatClientRequest chatClientRequest,
													   StreamAdvisorChain streamAdvisorChain) {
		return chatClientRequest;
	}

	/**
	 * Hook method called before each streaming call in the tool call loop. Subclasses can
	 * override to customize pre-call behavior.
	 *
	 * @param chatClientRequest  the request about to be processed
	 * @param streamAdvisorChain the stream advisor chain
	 * @return the potentially modified request
	 */
	protected ChatClientRequest doBeforeStream(ChatClientRequest chatClientRequest,
											   StreamAdvisorChain streamAdvisorChain) {
		return chatClientRequest;
	}

	/**
	 * Hook method called after each streaming call in the tool call loop. Subclasses can
	 * override to customize post-call behavior.
	 *
	 * @param chatClientResponse the response from the call
	 * @param streamAdvisorChain the stream advisor chain
	 * @return the potentially modified response
	 */
	protected ChatClientResponse doAfterStream(ChatClientResponse chatClientResponse,
											   StreamAdvisorChain streamAdvisorChain) {
		return chatClientResponse;
	}

	/**
	 * Hook method called at the end of the streaming tool call loop to finalize the
	 * response. Subclasses can override to customize finalization behavior.
	 *
	 * @param chatClientResponseFlux the flux of collected response chunks to emit
	 * @param streamAdvisorChain     the stream advisor chain
	 * @return the potentially modified flux of responses
	 */
	protected Flux<ChatClientResponse> doFinalizeLoopStream(Flux<ChatClientResponse> chatClientResponseFlux,
															StreamAdvisorChain streamAdvisorChain) {
		// 当前调用点位于“本轮没有工具调用”的结束分支，returnDirect 和限额分支会直接返回自己的 Flux。
		return chatClientResponseFlux;
	}

	/**
	 * Hook method to determine the next instructions for a tool call iteration in
	 * streaming mode. Subclasses can override to customize conversation history handling.
	 *
	 * @param chatClientRequest   the current request
	 * @param chatClientResponse  the current response
	 * @param toolExecutionResult the result of tool execution
	 * @return the list of messages to use as instructions for the next iteration
	 */
	protected List<Message> doGetNextInstructionsForToolCallStream(ChatClientRequest chatClientRequest,
																   ChatClientResponse chatClientResponse, ToolExecutionResult toolExecutionResult) {

		// 与同步路径相同：是否携带完整历史由工具循环与下游记忆 Advisor 的职责分配决定。
		if (!this.conversationHistoryEnabled) {
			List<Message> history = toolExecutionResult.conversationHistory();
			if (history.isEmpty()) {
				return history;
			}
			return List.of(chatClientRequest.prompt().getSystemMessage(), history.get(history.size() - 1));
		}

		return toolExecutionResult.conversationHistory();
	}

	/**
	 * Creates a new Builder instance for constructing a ToolCallingAdvisor.
	 *
	 * @return a new Builder instance
	 */
	public static Builder<?> builder() {
		return new Builder<>();
	}

	/**
	 * Builder for creating instances of ToolCallingAdvisor.
	 * <p>
	 * This builder uses the self-referential generic pattern to support extensibility.
	 *
	 * @param <T> the builder type, used for self-referential generics to support method
	 *            chaining in subclasses
	 */
	public static class Builder<T extends Builder<T>> {

		private ToolCallingManager toolCallingManager = ToolCallingManager.builder().build();

		private ToolExecutionEligibilityChecker toolExecutionEligibilityChecker = DEFAULT_TOOL_EXECUTION_ELIGIBILITY_CHECKER;

		private int advisorOrder = DEFAULT_ORDER;

		private boolean conversationHistoryEnabled = true;

		protected Builder() {
		}

		/**
		 * Returns this builder cast to the appropriate type for method chaining.
		 * Subclasses should override this method to return the correct type.
		 *
		 * @return this builder instance
		 */
		@SuppressWarnings("unchecked")
		protected T self() {
			return (T) this;
		}

		/**
		 * Sets the ToolCallingManager to be used by the advisor.
		 *
		 * @param toolCallingManager the ToolCallingManager instance
		 * @return this Builder instance for method chaining
		 */
		public T toolCallingManager(ToolCallingManager toolCallingManager) {
			this.toolCallingManager = toolCallingManager;
			return self();
		}

		/**
		 * Sets the checker that determines whether a model response should trigger tool
		 * execution. Defaults to
		 * {@code chatResponse -> chatResponse != null && chatResponse.hasToolCalls()}.
		 * Override to apply provider-specific stop-reason logic.
		 *
		 * @param toolExecutionEligibilityChecker the checker
		 * @return this Builder instance for method chaining
		 */
		public T toolExecutionEligibilityChecker(ToolExecutionEligibilityChecker toolExecutionEligibilityChecker) {
			this.toolExecutionEligibilityChecker = toolExecutionEligibilityChecker;
			return self();
		}

		/**
		 * Sets the order of the advisor in the advisor chain.
		 *
		 * @param advisorOrder the order value, must be between HIGHEST_PRECEDENCE and
		 *                     LOWEST_PRECEDENCE
		 * @return this Builder instance for method chaining
		 */
		public T advisorOrder(int advisorOrder) {
			this.advisorOrder = advisorOrder;
			return self();
		}

		/**
		 * Sets whether internal conversation history is enabled. If false, you need a
		 * ChatMemory Advisor registered next in the chain.
		 *
		 * @param conversationHistoryEnabled true to enable, false to disable
		 * @return this Builder instance for method chaining
		 */
		public T conversationHistoryEnabled(boolean conversationHistoryEnabled) {
			// conversationHistoryEnabled为true表示外层Memory只记录“用户最终提问 + 模型最终回答”，中间多轮工具请求/响应由ToolCallingAdvisor局部变量维护，不污染长期记忆库
			// conversationHistoryEnabled为false表示DefaultChatClient自动设置conversationHistoryEnabled = false此时ToolCallingAdvisor.doGetNextInstructionsForToolCall()
			// 只向下游转发[SystemMessage, 最新ToolResponseMessage]，由内层MessageChatMemoryAdvisor负责每轮读取与持久化User/Assistant(toolCalls)/ToolResponse全量轨迹；
			// 同时ToolCallingAdvisor仍私下维护完整fullTurnHistory交给ToolCallingManager做限额计数！
			this.conversationHistoryEnabled = conversationHistoryEnabled;
			return self();
		}

		/**
		 * Disables internal conversation history. You need a ChatMemory Advisor
		 * registered next in the chain.
		 *
		 * @return this Builder instance for method chaining
		 */
		public T disableInternalConversationHistory() {
			this.conversationHistoryEnabled = false;
			return self();
		}

		/**
		 * Returns the configured ToolCallingManager.
		 *
		 * @return the ToolCallingManager instance
		 */
		protected ToolCallingManager getToolCallingManager() {
			return this.toolCallingManager;
		}

		/**
		 * Returns the configured advisor order.
		 *
		 * @return the advisor order value
		 */
		public int getAdvisorOrder() {
			return this.advisorOrder;
		}

		/**
		 * Returns the configured ToolExecutionEligibilityChecker.
		 *
		 * @return the ToolExecutionEligibilityChecker instance
		 */
		public ToolExecutionEligibilityChecker getToolExecutionEligibilityChecker() {
			return this.toolExecutionEligibilityChecker;
		}

		/**
		 * Creates a shallow copy of this builder with all current settings. The copy can
		 * be used as a template from which per-call overrides (e.g.
		 * {@code conversationHistoryEnabled}) are applied without mutating the original.
		 * <p>
		 * Subclasses must override {@link #newCopy()} to return an instance of their own
		 * type, and override this method to copy their additional fields into it.
		 *
		 * @return a new {@link Builder} with the same configuration
		 */
		public Builder<?> copy() {
			Builder<?> copy = newCopy();
			copy.toolCallingManager = this.toolCallingManager;
			copy.toolExecutionEligibilityChecker = this.toolExecutionEligibilityChecker;
			copy.advisorOrder = this.advisorOrder;
			copy.conversationHistoryEnabled = this.conversationHistoryEnabled;
			return copy;
		}

		/**
		 * Factory method called by {@link #copy()} to create the blank builder instance
		 * that will receive the copied fields. Subclasses must override this to return an
		 * instance of their own builder type so that {@link #copy()} preserves the full
		 * subtype.
		 *
		 * @return a new, unconfigured builder of the same concrete type
		 */
		protected Builder<?> newCopy() {
			return new Builder<>();
		}

		/**
		 * Returns whether internal conversation history is enabled.
		 *
		 * @return true if internal conversation history is enabled, false if disabled
		 */
		protected boolean isConversationHistoryEnabled() {
			return this.conversationHistoryEnabled;
		}

		/**
		 * Builds and returns a new ToolCallingAdvisor instance with the configured
		 * properties.
		 *
		 * @return a new ToolCallingAdvisor instance
		 * @throws IllegalArgumentException if toolCallingManager is null or advisorOrder
		 *                                  is out of valid range
		 */
		public ToolCallingAdvisor build() {
			return new ToolCallingAdvisor(
					this.toolCallingManager,
					this.toolExecutionEligibilityChecker,
					this.advisorOrder,
					this.conversationHistoryEnabled);
		}

	}

}
