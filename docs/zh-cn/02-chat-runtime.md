# ChatClient、Advisor 与模型

执行 `client.prompt().user(u -> u.text("用一句话解释{concept}。").param("concept", "告警收敛")).call().content()`，模型收到的是渲染后的消息。
Spring AI 先组装 `Prompt`，再让 Advisor 处理请求，最后由模型适配器将消息转成提供方的请求体。

## `ChatClient.Builder` 从哪里注入

`spring-ai-starter-model-openai` 引入 OpenAI 模型、OpenAI 自动配置和 ChatClient 自动配置。
Spring Boot 从各自动配置模块的 `AutoConfiguration.imports` 读取配置类。
`OpenAiChatAutoConfiguration` 根据 `spring.ai.model.chat` 和 `spring.ai.openai.chat.api` 装配 Chat Completions 模型，配置类再将连接参数和 `OpenAiChatOptions` 交给 SDK 客户端及 `OpenAiChatModel`。
Embedding 有自己的装配条件和选项。[OpenAI Starter](../../starters/spring-ai-starter-model-openai/pom.xml) · [OpenAiChatAutoConfiguration](../../auto-configurations/models/spring-ai-autoconfigure-model-openai/src/main/java/org/springframework/ai/model/openai/autoconfigure/OpenAiChatAutoConfiguration.java#L68) · [OpenAiEmbeddingAutoConfiguration](../../auto-configurations/models/spring-ai-autoconfigure-model-openai/src/main/java/org/springframework/ai/model/openai/autoconfigure/OpenAiEmbeddingAutoConfiguration.java#L55)

`ChatClientAutoConfiguration#chatClientBuilder` 注入一个可解析的 `ChatModel`，调用 `ChatClient.builder(...)`，再应用 Builder 定制器。
Bean 的 scope 是 **prototype**，每次向容器请求该 Bean 都会创建新的 Builder。
应用中的 `builder.defaultSystem(...).build()` 设置自己的默认值，后续每次调用 `client.prompt()` 得到当前请求的 spec。
若同时加载多个 `ChatModel`，可以配置提供方，或显式为不同用途创建各自绑定模型的 `ChatClient`。[ChatClientAutoConfiguration](../../auto-configurations/models/chat/client/spring-ai-autoconfigure-model-chat-client/src/main/java/org/springframework/ai/model/chat/client/autoconfigure/ChatClientAutoConfiguration.java#L129) · [DefaultChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClient.java#L107)

## `Prompt`、模型选项和上下文

在入门例子里，`defaultSystem` 给出角色要求，`user` 给出当前问题。
`DefaultChatClientUtils#toChatClientRequest` 按 **system → 显式 messages → 当前 user** 组装消息。
system 和 user 各用自己的模板变量渲染，显式传入的 `Message` 保留原值。
模型选项从 `chatModel.getOptions().mutate()` 开始，请求自定义选项通过 `combineWith` 合入，随后在支持工具的选项类型上设置工具和本地工具上下文。[DefaultChatClientUtils](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClientUtils.java#L55) · [DefaultChatClientUtils](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClientUtils.java#L116)

| 调用入口 | 最终落点 | 值班助手里的用途 |
| --- | --- | --- |
| `user(u -> u.text(...).param(...))` | 渲染成 `UserMessage` 文本 | 把 `concept` 替换成「告警收敛」 |
| `messages(...)` | `Prompt.instructions` | 应用显式传入的多轮消息 |
| `options(...)` | `Prompt.options` | 本轮模型参数 |
| `advisors(a -> a.param(...))` | `ChatClientRequest.context` | 会话 ID、RAG 过滤条件 |
| `toolContext(...)` | 工具选项中的 `ToolContext` | 应用交给工具的租户或请求标识 |

`Prompt` 是模型调用入参，主要携带消息与模型选项。
`ChatClientRequest` 再加一份 Advisor 用的上下文，对应的 `ChatClientResponse` 可同时带回模型响应与 Advisor 数据。
写入某个 context 后，只有实际读取它的组件才会用到这个值。[Prompt](../../spring-ai-model/src/main/java/org/springframework/ai/chat/prompt/Prompt.java#L59) · [ChatClientRequest](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/ChatClientRequest.java#L43) · [ChatClientResponse](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/ChatClientResponse.java#L42)

## Advisor 执行顺序

`call()` 和 `stream()` 构建执行链及请求对象。
同步取结果时进入 `nextCall`，流式在订阅后进入 `nextStream`。
两条链分别收集实现了 `CallAdvisor` 或 `StreamAdvisor` 的节点，并按 `getOrder()` 从小到大排序。
请求由外向内传递，响应经过已执行的外层 Advisor 返回。[DefaultChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClient.java#L1261) · [DefaultAroundAdvisorChain](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/DefaultAroundAdvisorChain.java#L289)

```text
content()
  └─ ChatClient Observation
     └─ Advisor A.before
        └─ Advisor B.before
           └─ ChatModelCallAdvisor → ChatModel.call(Prompt)
        └─ Advisor B.after
     └─ Advisor A.after
```

`BaseAdvisor` 的同步入口提供常见的 before、next、after 包装，流式入口在调度器上运行 before，再对符合结束条件的响应执行 after。
工具和记忆 Advisor 各自实现了有状态的流式处理。
`DefaultAroundAdvisorChain` 从队列取出下一个 Advisor，工具循环通过 `copy(this)` 拿到后续链。
同一个响应 spec 会持有本次链，若要发起独立调用，从新的 `client.prompt()` 开始。[BaseAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/api/BaseAdvisor.java#L54) · [BaseAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/api/BaseAdvisor.java#L64) · [DefaultAroundAdvisorChain](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/DefaultAroundAdvisorChain.java#L184)

同步路径中，`BaseAdvisor` 的三行代码对应图里的请求与响应方向。[BaseAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/api/BaseAdvisor.java#L60)

```java
ChatClientRequest processedChatClientRequest = before(chatClientRequest, callAdvisorChain);
ChatClientResponse chatClientResponse = callAdvisorChain.nextCall(processedChatClientRequest);
return after(chatClientResponse, callAdvisorChain);
```

## OpenAI 同步和流式调用

同步终点 `ChatModelCallAdvisor` 将处理后的 `Prompt` 交给 `ChatModel.call`。
以 `OpenAiChatModel` 为例，`createRequest` 把角色消息、模型参数和工具定义转成 SDK 参数，随后用 `OpenAIClient` 请求 Chat Completions。
每个返回的 `choice` 转成一个 `Generation`，生成的 `AssistantMessage` 保存文本或工具请求，用量和其他元数据随 `ChatResponse` 返回。
这一层的同步 SDK 调用在调用线程等待结果。[ChatModelCallAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/ChatModelCallAdvisor.java#L63) · [OpenAiChatModel](../../models/spring-ai-openai/src/main/java/org/springframework/ai/openai/OpenAiChatModel.java#L233)

直接用 `ChatModel.call(new Prompt(...))` 时，需要自行准备消息和选项。
本 checkout 的 `OpenAiChatModel#buildRequestPrompt` 在整份选项为空时补入模型默认选项，使用 ChatClient 时的逐字段合并发生在前面的 `DefaultChatClientUtils`。
模型适配器只解析并返回工具请求，由上层决定如何执行。[OpenAiChatModel](../../models/spring-ai-openai/src/main/java/org/springframework/ai/openai/OpenAiChatModel.java#L1274) · [OpenAiChatModel](../../models/spring-ai-openai/src/main/java/org/springframework/ai/openai/OpenAiChatModel.java#L968)

流式终点 `ChatModelStreamAdvisor` 调用 `ChatModel.stream`。
`OpenAiChatModel#internalStream` 在订阅时创建 SDK 流，把回调桥接成 `Flux`。
常规文本增量可以逐段输出，工具参数片段会缓冲并合并后再交给上层。
流式模型终点还用 `publishOn(Schedulers.boundedElastic())` 切换下游信号处理线程，SDK 回调线程由底层客户端管理。
SDK 流响应挂到 `sink.onDispose(response::close)`，完成、异常或取消时释放本次流响应。
应用要查看工具调用或用量时，读取 `chatResponse()`，因为 `content()` 只保留非空文本。[ChatModelStreamAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/ChatModelStreamAdvisor.java#L59) · [OpenAiChatModel](../../models/spring-ai-openai/src/main/java/org/springframework/ai/openai/OpenAiChatModel.java#L352) · [DefaultChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClient.java#L773)

## 结构化输出如何变成 Java 对象

`entity(AlertSummary.class)` 创建 `BeanOutputConverter`，从目标类型生成格式要求，再把模型返回文本转换为 Java 对象。
默认路径将格式说明追加到用户提示，模型输出格式和转换结果取决于实际响应。
`useProviderStructuredOutput()` 请求在支持该能力的模型选项中下发 Schema，`validateSchema()` 另行加入本地校验 Advisor，可将校验错误反馈给模型重试。
建议先用普通 `chatResponse()` 检查原始输出，再判断错误来自模型生成、Schema 校验还是反序列化。[DefaultChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClient.java#L581) · [DefaultChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClient.java#L630) · [BeanOutputConverter](../../spring-ai-model/src/main/java/org/springframework/ai/converter/BeanOutputConverter.java#L62) · [StructuredOutputValidationAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/StructuredOutputValidationAdvisor.java#L72)

[会话记忆、工具调用与 MCP](03-memory-tools-mcp.md)
