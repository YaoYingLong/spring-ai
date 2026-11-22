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

package org.springframework.ai.chat.messages.part;

import java.util.Map;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonSubTypes;
import com.fasterxml.jackson.annotation.JsonTypeInfo;
import org.jspecify.annotations.Nullable;

/**
 * One element of the ordered content of a chat message.
 * <p>
 * A message is a list of parts in the order the model produced or the caller supplied
 * them, so interleavings such as reasoning, tool call, text, tool call survive a round
 * trip through memory and back to the provider. The hierarchy is sealed: provider
 * adapters live in the Spring AI repository and dispatch over the permitted types, while
 * {@link UnknownPart} keeps anything an adapter does not model yet.
 * <p>
 * Parts are serialized with a {@code type} discriminator. A {@code type} value this
 * version does not know deserializes to an {@link UnknownPart} instead of failing.
 * <p>
 * 消息角色和内容块是两层概念。例如，一条 {@code USER} 消息可以依次包含
 * {@link TextPart}、{@link MediaPart} 和另一个 {@link TextPart}。
 * {@link org.springframework.ai.chat.messages.AbstractMessage#getParts()} 保留三个块的顺序，
 * {@code getText()} 只按顺序拼接两个文本块。
 * <p>
 * {@code sealed} 和 {@code permits} 限制 Java 中能直接实现本接口的类型。
 * 每个实现用 {@code record} 定义自己的内容字段，例如 {@link TextPart#text()}。
 *
 * @author Christian Tzolov
 * @since 2.1.0
 */
// Jackson 读取 type 后查下面的名称映射。visible 让反序列化器也能读到 type，
// 因此 UnknownPart 可以记录未识别的类型名并保留整个 JSON 对象。
@JsonTypeInfo(use = JsonTypeInfo.Id.NAME, property = "type", visible = true, defaultImpl = UnknownPart.class)
@JsonSubTypes({ @JsonSubTypes.Type(value = TextPart.class, name = "text"),
		@JsonSubTypes.Type(value = ReasoningPart.class, name = "reasoning"),
		@JsonSubTypes.Type(value = ToolCallPart.class, name = "tool_call"),
		@JsonSubTypes.Type(value = ToolResultPart.class, name = "tool_result"),
		@JsonSubTypes.Type(value = MediaPart.class, name = "media"),
		@JsonSubTypes.Type(value = UnknownPart.class, name = "unknown") })
// 已识别的内容块上若多出未声明的 JSON 字段，Jackson 可以忽略这些字段。
@JsonIgnoreProperties(ignoreUnknown = true)
public sealed interface MessagePart
		permits MediaPart, ReasoningPart, TextPart, ToolCallPart, ToolResultPart, UnknownPart {

	/**
	 * Provider-owned data that must be replayed verbatim to the same provider, such as a
	 * thinking signature or encrypted reasoning, or {@code null} when the part carries
	 * none.
	 * <p>
	 * 例如，模型返回的推理签名可随内容块保存，供适配器在下一轮原样送回生成它的服务商。
	 * @return the opaque payload, or {@code null}
	 */
	@Nullable OpaquePayload payload();

	/**
	 * Free-form, serialization-safe attributes of this part, such as a streaming part
	 * index or a provider item id. Never {@code null}, never modifiable.
	 * <p>
	 * 这里保存的是块级字符串属性。例如，{@link StreamingParts} 用 {@code partIndex}
	 * 标明流式增量属于哪个内容块，用 {@code partial} 标明它是增量。
	 * @return the attributes
	 */
	Map<String, String> attributes();

	/**
	 * Returns a copy of this part with the given attributes replacing the current ones.
	 * All other components are unchanged.
	 * <p>
	 * 返回同类型的新块，沿用原块的内容和 {@code payload}，并使用整张新属性表。
	 * 如需追加一个属性，先复制旧属性，再把更新后的 Map 传入。
	 * @param attributes the new attributes, copied
	 * @return the copy
	 */
	MessagePart withAttributes(Map<String, String> attributes);

}
