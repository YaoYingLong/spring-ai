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

package org.springframework.ai.chat.messages;

/**
 * 对话中一条 {@link Message} 的角色，用来区分应用给模型的指令、用户输入、助手输出和工具结果。
 */
public enum MessageType {

	/**
	 * 用户输入，例如问题、任务要求或要模型处理的资料。应用也可以代用户构造这类消息。
	 * @see UserMessage
	 */
	USER("user"),

	/**
	 * 助手输出，可以是给用户的回答，也可以携带模型发出的 {@link AssistantMessage.ToolCall 工具调用请求}。
	 * 多轮对话中，之前的助手输出可以作为历史消息再次传给模型。
	 * @see AssistantMessage
	 */
	ASSISTANT("assistant"),

	/**
	 * 应用提供给模型的对话指令，例如设定助手身份、回答风格或输出格式。
	 * @see SystemMessage
	 */
	SYSTEM("system"),

	/**
	 * 应用执行模型请求的工具后生成的结果消息，例如查到的物流状态。
	 * 结果通过调用 ID 对应原请求，可以送回模型，供模型生成回答。
	 * @see ToolResponseMessage
	 */
	TOOL("tool");

	private final String value;

	MessageType(String value) {
		this.value = value;
	}

	/**
	 * 返回小写的角色名称，可用于构造模型请求中的角色字段。
	 * @return 消息角色的字符串值，例如 {@code tool}
	 */
	public String getValue() {
		return this.value;
	}

}
