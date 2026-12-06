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

import io.micrometer.observation.Observation;
import io.micrometer.observation.ObservationRegistry;
import io.micrometer.observation.contextpropagation.ObservationThreadLocalAccessor;
import org.jspecify.annotations.Nullable;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientMessageAggregator;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.api.*;
import org.springframework.ai.chat.client.advisor.observation.AdvisorObservationContext;
import org.springframework.ai.chat.client.advisor.observation.AdvisorObservationConvention;
import org.springframework.ai.chat.client.advisor.observation.AdvisorObservationDocumentation;
import org.springframework.ai.chat.client.advisor.observation.DefaultAdvisorObservationConvention;
import org.springframework.core.OrderComparator;
import org.springframework.util.Assert;
import org.springframework.util.CollectionUtils;
import reactor.core.publisher.Flux;

import java.util.ArrayList;
import java.util.Deque;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedDeque;

/**
 * Default implementation for the {@link BaseAdvisorChain}. Used by the {@link ChatClient}
 * to delegate the call to the next {@link CallAdvisor} or {@link StreamAdvisor} in the
 * chain.
 * <p>
 * 中文导读：这是责任链的运行时执行器，可以类比 Servlet Filter 的嵌套调用。
 * Advisor 调用 nextCall/nextStream 才继续向下，也可以直接返回以短路后续处理。
 * 同步和流式按各自接口拆成两条队列；只实现 CallAdvisor 的组件不会参与流式请求。
 * <p>
 * 请求按 order 从小到大进入，返回逻辑按调用栈逐层退出。
 * 原始 Advisor 列表保留完整拓扑，Deque 保存当前尚未执行的节点；next 操作会 pop，
 * 因而链实例是一次执行的游标。工具循环或重试必须复制下游链，不能重用已经耗尽的队列。
 *
 * @author Christian Tzolov
 * @author Dariusz Jedrzejczyk
 * @author Thomas Vitale
 * @since 1.0.0
 */
public class DefaultAroundAdvisorChain implements BaseAdvisorChain {

	public static final AdvisorObservationConvention DEFAULT_OBSERVATION_CONVENTION = new DefaultAdvisorObservationConvention();

	private static final ChatClientMessageAggregator CHAT_CLIENT_MESSAGE_AGGREGATOR = new ChatClientMessageAggregator();

	// 1. 双视图结构：original* 保存完整不可变拓扑；Deque 保存“当前尚未执行”的游标队列
	private final List<CallAdvisor> originalCallAdvisors;

	private final List<StreamAdvisor> originalStreamAdvisors;

	// ConcurrentLinkedDeque，按 order 升序排列
	private final Deque<CallAdvisor> callAdvisors;

	private final Deque<StreamAdvisor> streamAdvisors;

	private final ObservationRegistry observationRegistry;

	private final AdvisorObservationConvention observationConvention;

	DefaultAroundAdvisorChain(ObservationRegistry observationRegistry, Deque<CallAdvisor> callAdvisors,
							  Deque<StreamAdvisor> streamAdvisors, @Nullable AdvisorObservationConvention observationConvention) {

		Assert.notNull(observationRegistry, "the observationRegistry must be non-null");
		Assert.notNull(callAdvisors, "the callAdvisors must be non-null");
		Assert.notNull(streamAdvisors, "the streamAdvisors must be non-null");

		this.observationRegistry = observationRegistry;
		this.callAdvisors = callAdvisors;
		this.streamAdvisors = streamAdvisors;
		// 这里会拷贝一份原始的callAdvisors存储到originalCallAdvisors中，callAdvisors中每次工具执行都会被pop会变化
		this.originalCallAdvisors = List.copyOf(callAdvisors);
		// 这里会拷贝一份原始的streamAdvisors存储到originalStreamAdvisors中，streamAdvisors中每次工具执行都会被pop会变化
		this.originalStreamAdvisors = List.copyOf(streamAdvisors);
		this.observationConvention = observationConvention != null ? observationConvention
				: DEFAULT_OBSERVATION_CONVENTION;
	}

	public static Builder builder(ObservationRegistry observationRegistry) {
		return new Builder(observationRegistry);
	}

	@Override
	public ChatClientResponse nextCall(ChatClientRequest chatClientRequest) {
		Assert.notNull(chatClientRequest, "the chatClientRequest cannot be null");

		if (this.callAdvisors.isEmpty()) {
			throw new IllegalStateException("No CallAdvisors available to execute");
		}

		// 一次性游标消费：执行前先 pop() 出队！传给adviseCall的this已指向下一个待执行节点。
		var advisor = this.callAdvisors.pop();

		var observationContext = AdvisorObservationContext.builder()
				.advisorName(advisor.getName())
				.chatClientRequest(chatClientRequest)
				.order(advisor.getOrder())
				.build();

		// 自动为每个节点包一层 AI_ADVISOR Observation，再进入具体 Advisor.adviseCall()
		return AdvisorObservationDocumentation.AI_ADVISOR
				.observation(
						this.observationConvention,
						DEFAULT_OBSERVATION_CONVENTION,
						() -> observationContext,
						this.observationRegistry)
				.observe(() -> {
					// Advisor可修改请求后调用nextCall继续，也可直接返回响应以结束本次链式调用。
					var chatClientResponse = advisor.adviseCall(chatClientRequest, this);
					observationContext.setChatClientResponse(chatClientResponse);
					return chatClientResponse;
				});
	}

	@Override
	public Flux<ChatClientResponse> nextStream(ChatClientRequest chatClientRequest) {
		Assert.notNull(chatClientRequest, "the chatClientRequest cannot be null");

		// 流式节点在订阅时出队。重复订阅同一条链会继续消费当前队列。
		return Flux.deferContextual(contextView -> {
			if (this.streamAdvisors.isEmpty()) {
				return Flux.error(new IllegalStateException("No StreamAdvisors available to execute"));
			}

			var advisor = this.streamAdvisors.pop();

			AdvisorObservationContext observationContext = AdvisorObservationContext.builder()
					.advisorName(advisor.getName())
					.chatClientRequest(chatClientRequest)
					.order(advisor.getOrder())
					.build();

			var observation = AdvisorObservationDocumentation.AI_ADVISOR.observation(this.observationConvention,
					DEFAULT_OBSERVATION_CONVENTION, () -> observationContext, this.observationRegistry);

			// 父子观测沿 Reactor Context 传递；线程切换后，当前线程的观测不一定是本请求的父节点。
			Observation parentObservation = contextView.getOrDefault(ObservationThreadLocalAccessor.KEY, null);
			observation.parentObservation(parentObservation);
			// Briefly make the parent observation current while starting this one, so
			// Micrometer tracing derives the span's parent from the parent observation
			// rather than from whatever scope happens to be open on the current thread
			// (e.g.
			// the servlet HTTP span). This keeps span parenting correct without relying
			// on
			// automatic context propagation.
			try (Observation.Scope ignored = parentObservation != null ? parentObservation.openScope()
					: Observation.Scope.NOOP) {
				observation.start();
			}

			// @formatter:off
			Flux<ChatClientResponse> chatClientResponse = Flux.defer(() -> advisor.adviseStream(chatClientRequest, this)
						.doOnError(observation::error)
						.doFinally(s -> observation.stop())
						.contextWrite(ctx -> ctx.put(ObservationThreadLocalAccessor.KEY, observation)));
			// @formatter:on
			return CHAT_CLIENT_MESSAGE_AGGREGATOR.aggregateChatClientResponse(chatClientResponse,
					observationContext::setChatClientResponse);
		});
	}

	/**
	 * ToolCallingAdvisor每轮循环调用chain.copy(this)截取subList(indexOf(this) + 1, size)
	 */
	@Override
	public CallAdvisorChain copy(CallAdvisor after) {
		// getCallAdvisors获取的不会变化的originalCallAdvisors
		return this.copyAdvisorsAfter(this.getCallAdvisors(), after);
	}

	@Override
	public StreamAdvisorChain copy(StreamAdvisor after) {
		return this.copyAdvisorsAfter(this.getStreamAdvisors(), after);
	}

	// 循环/重试的基石：从不可变的originalCallAdvisors切片，重建after之后的崭新下游链！
	private DefaultAroundAdvisorChain copyAdvisorsAfter(List<? extends Advisor> advisors, Advisor after) {
		Assert.notNull(after, "The after advisor must not be null");
		Assert.notNull(advisors, "The advisors must not be null");

		//  在原始列表中定位当前Advisor的index
		int afterAdvisorIndex = advisors.indexOf(after);
		// 如果当前的Advisor不在原始队列里直接抛出异常
		if (afterAdvisorIndex < 0) {
			throw new IllegalArgumentException("The specified advisor is not part of the chain: " + after.getName());
		}
		// 截取当前的Advisor其后的节点创建新队列remainingStreamAdvisors
		var remainingStreamAdvisors = advisors.subList(afterAdvisorIndex + 1, advisors.size());
		// 用新创建的队列remainingStreamAdvisors来重新构建返回一个新的DefaultAroundAdvisorChain
		return DefaultAroundAdvisorChain.builder(this.getObservationRegistry())
				.observationConvention(this.observationConvention)
				// 复用原Advisor实例，但拥有全新的未消费Deque！
				.pushAll(remainingStreamAdvisors)
				.build();
	}

	@Override
	public List<CallAdvisor> getCallAdvisors() {
		return this.originalCallAdvisors;
	}

	@Override
	public List<StreamAdvisor> getStreamAdvisors() {
		return this.originalStreamAdvisors;
	}

	@Override
	public ObservationRegistry getObservationRegistry() {
		return this.observationRegistry;
	}

	@Override
	public Builder mutate() {
		LinkedHashSet<Advisor> all = new LinkedHashSet<>(this.originalCallAdvisors);
		all.addAll(this.originalStreamAdvisors);
		return DefaultAroundAdvisorChain.builder(this.observationRegistry)
				.observationConvention(this.observationConvention)
				.pushAll(new ArrayList<>(all));
	}

	public static final class Builder implements BaseAdvisorChain.Builder<Builder> {

		private final ObservationRegistry observationRegistry;

		private final Deque<CallAdvisor> callAdvisors;

		private final Deque<StreamAdvisor> streamAdvisors;

		private @Nullable AdvisorObservationConvention observationConvention;

		public Builder(ObservationRegistry observationRegistry) {
			this.observationRegistry = observationRegistry;
			this.callAdvisors = new ConcurrentLinkedDeque<>();
			this.streamAdvisors = new ConcurrentLinkedDeque<>();
		}

		public Builder observationConvention(@Nullable AdvisorObservationConvention observationConvention) {
			this.observationConvention = observationConvention;
			return this;
		}

		public Builder push(Advisor advisor) {
			Assert.notNull(advisor, "the advisor must be non-null");
			return this.pushAll(List.of(advisor));
		}

		public Builder pushAll(List<? extends Advisor> advisors) {
			Assert.notNull(advisors, "the advisors must be non-null");
			Assert.noNullElements(advisors, "the advisors must not contain null elements");
			if (!CollectionUtils.isEmpty(advisors)) {
				// 同一对象可以同时实现两个接口并进入两条链；两条链分别排序和消费。
				List<CallAdvisor> callAroundAdvisorList = advisors.stream()
						// ToolCallingAdvisor、MessageChatMemoryAdvisor即是CallAdvisor也是StreamAdvisor
						.filter(a -> a instanceof CallAdvisor)
						.map(a -> (CallAdvisor) a)
						.toList();

				if (!CollectionUtils.isEmpty(callAroundAdvisorList)) {
					callAroundAdvisorList.forEach(this.callAdvisors::push);
				}

				List<StreamAdvisor> streamAroundAdvisorList = advisors.stream()
						// ToolCallingAdvisor、MessageChatMemoryAdvisor即是CallAdvisor也是StreamAdvisor
						.filter(a -> a instanceof StreamAdvisor)
						.map(a -> (StreamAdvisor) a)
						.toList();

				if (!CollectionUtils.isEmpty(streamAroundAdvisorList)) {
					streamAroundAdvisorList.forEach(this.streamAdvisors::push);
				}

				this.reOrder();
			}
			return this;
		}

		/**
		 * (Re)orders the advisors in priority order based on their Ordered attribute.
		 */
		private void reOrder() {
			// 按Ordered数值升序执行；不要把pushAll的传入顺序当成不同order节点的执行顺序。
			ArrayList<CallAdvisor> callAdvisors = new ArrayList<>(this.callAdvisors);
			OrderComparator.sort(callAdvisors);
			this.callAdvisors.clear();
			callAdvisors.forEach(this.callAdvisors::addLast);

			ArrayList<StreamAdvisor> streamAdvisors = new ArrayList<>(this.streamAdvisors);
			OrderComparator.sort(streamAdvisors);
			this.streamAdvisors.clear();
			streamAdvisors.forEach(this.streamAdvisors::addLast);
		}

		public DefaultAroundAdvisorChain build() {
			return new DefaultAroundAdvisorChain(
					this.observationRegistry,
					this.callAdvisors,
					this.streamAdvisors,
					this.observationConvention);
		}

	}

}
