# 会话记忆、工具调用与 MCP

「刚才说的是哪个告警编号」需要上轮消息，「AL-42 现在是什么状态」需要实时读取业务数据。
前者通过 `MessageChatMemoryAdvisor` 补充历史，后者通过 `ToolCallingAdvisor` 执行模型选择的工具。

## 会话 ID 与消息窗口

Boot 自动配置提供 `ChatMemory` 和默认的 `InMemoryChatMemoryRepository`。
要使模型看到历史，还需要注册记忆 Advisor，并在请求上下文放入会话 ID。

```java
var memoryAdvisor = MessageChatMemoryAdvisor.builder(chatMemory).build();
String answer = client.prompt("刚才说的是哪个告警编号？")
    .advisors(memoryAdvisor)
    .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, conversationId))
    .call().content();
```

`MessageChatMemoryAdvisor#before` 以 `conversationId` 查历史，把它放入当前 Prompt，并在调用模型前写入本轮最后一条用户消息或工具响应。
若当前 Prompt 已含一段连续且相等的历史，Advisor 复用其中的消息。
`after` 保存模型的 `AssistantMessage`。
流式路径在成功完成后聚合输出再保存回答，出错或取消时，前置阶段已写入的用户消息仍保留。[ChatMemoryAutoConfiguration](../../auto-configurations/models/chat/memory/spring-ai-autoconfigure-model-chat-memory/src/main/java/org/springframework/ai/model/chat/memory/autoconfigure/ChatMemoryAutoConfiguration.java#L57) · [BaseChatMemoryAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/api/BaseChatMemoryAdvisor.java#L41) · [MessageChatMemoryAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/MessageChatMemoryAdvisor.java#L85) · [MessageChatMemoryAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/MessageChatMemoryAdvisor.java#L170)

`MessageWindowChatMemory` 默认按 **20 条消息**维护窗口。
它从 Repository 读出旧列表，加入新消息，保留系统消息，并将普通消息的裁剪位置向后移动到一轮对话的用户消息处。
例如 `[U1, A1, U2, A2]` 在上限为 3 时会保留 `[U2, A2]`。
这是一组读改写操作，同一会话并发请求可能覆盖彼此或打乱对话次序。
内存仓库随进程生命周期保存，应用需要持久化时可接入 JDBC、Redis 等 Repository，并用应用侧认证信息隔离用户和会话。[MessageWindowChatMemory](../../spring-ai-model/src/main/java/org/springframework/ai/chat/memory/MessageWindowChatMemory.java#L56) · [MessageWindowChatMemory](../../spring-ai-model/src/main/java/org/springframework/ai/chat/memory/MessageWindowChatMemory.java#L70) · [MessageWindowChatMemory](../../spring-ai-model/src/main/java/org/springframework/ai/chat/memory/MessageWindowChatMemory.java#L127) · [InMemoryChatMemoryRepository](../../spring-ai-model/src/main/java/org/springframework/ai/chat/memory/InMemoryChatMemoryRepository.java#L42)

## `@Tool` 方法怎样收到参数

`.tools(new AlertTools())` 通过 `ToolCallbacks.from` 找出带 `@Tool` 的方法，构造 `MethodToolCallback`。
工具定义包含名字、描述和输入 Schema。
发送给模型的是工具定义，Java 方法本身在收到工具请求之后才执行。[DefaultChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClient.java#L1088) · [ToolCallbacks](../../spring-ai-model/src/main/java/org/springframework/ai/support/ToolCallbacks.java#L51) · [MethodToolCallbackProvider](../../spring-ai-model/src/main/java/org/springframework/ai/tool/method/MethodToolCallbackProvider.java#L86)

```mermaid
sequenceDiagram
    participant C as ChatClient
    participant A as ToolCallingAdvisor
    participant M as ChatModel
    participant T as ToolCallingManager
    participant L as AlertTools
    C->>A: Prompt 与 alertStatus 定义
    A->>M: 第 1 次模型请求
    M-->>A: tool_call(alertStatus, AL-42)
    A->>T: 执行工具请求
    T->>L: alertStatus("AL-42")
    L-->>T: RECOVERED
    T-->>A: 助手工具请求及 ToolResponseMessage
    A->>M: 第 2 次模型请求，携带工具结果
    M-->>A: 解释告警当前状态
    A-->>C: 最终回复
```

`DefaultToolCallingManager` 按工具名匹配回调，执行 `toolCallback.call(arguments, toolContext)`。
`MethodToolCallback` 反序列化模型给出的 JSON，将其绑定到方法参数并调用 Java 方法。
工具返回值按结果转换器转成文本，Manager 以原工具调用 ID 封装为 `ToolResponseMessage`，下一轮模型请求用该 ID 关联工具请求与结果。
应用可以给方法附加 `ToolContext`，例如携带可信租户 ID，方法据此做授权。[DefaultToolCallingManager](../../spring-ai-model/src/main/java/org/springframework/ai/model/tool/DefaultToolCallingManager.java#L350) · [DefaultToolCallingManager](../../spring-ai-model/src/main/java/org/springframework/ai/model/tool/DefaultToolCallingManager.java#L370) · [MethodToolCallback](../../spring-ai-model/src/main/java/org/springframework/ai/tool/method/MethodToolCallback.java#L111)

Manager 准备下一轮历史时，把模型给出的 AssistantMessage 和执行结果依次追加到当前消息列表。[DefaultToolCallingManager](../../spring-ai-model/src/main/java/org/springframework/ai/model/tool/DefaultToolCallingManager.java#L376)

```java
List<Message> messages = new ArrayList<>(previousMessages);
messages.add(assistantMessage);
messages.add(toolResponseMessage);
return messages;
```

## 工具回合何时结束

当前 checkout 的 `DefaultChatClient` 默认自动注册工具 Advisor，即使本轮尚无静态工具也会注册，用于接住下游动态添加的工具。
已有显式 `ToolAdvisor` 时用现有节点，关闭自动注册时也可以只发送定义并读取工具请求。
链上最多允许一个 `ToolAdvisor`。
直接调用 `ChatModel` 的应用需要自己驱动工具循环。
在 Spring AI 1.x，一些模型适配器在模型层执行工具循环，升级时应检查原来的 `ChatModel.call` 调用。[DefaultChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClient.java#L1292) · [DefaultChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClient.java#L1322) · [Spring AI 2.0 升级说明](https://docs.spring.io/spring-ai/reference/2.0/upgrade-notes.html)

同步路径每轮复制工具 Advisor 下游的链，收到可执行的 tool call 后在当前线程调用 Manager。
模型返回普通回答时退出循环。
若本批执行结果允许 `returnDirect`，Advisor 把工具结果转成 `Generation` 并直接返回。
Manager 在执行前检查工具调用限额，默认允许单个工具 40 次、所有工具合计 150 次。
限额策略决定中断批次或返回工具错误，工具执行异常则交给配置的异常处理器。[ToolCallingAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/ToolCallingAdvisor.java#L141) · [DefaultToolCallingManager](../../spring-ai-model/src/main/java/org/springframework/ai/model/tool/DefaultToolCallingManager.java#L110) · [ToolCallingAutoConfiguration](../../auto-configurations/models/tool/spring-ai-autoconfigure-model-tool/src/main/java/org/springframework/ai/model/tool/autoconfigure/ToolCallingAutoConfiguration.java#L147)

流式路径先转发普通响应片段并聚合本轮模型输出，收到完整工具调用后才执行工具。
阻塞的 `ToolCallback` 在 `boundedElastic` 上执行，得到工具结果后再按需进入下一次模型流。
外层应用可以持续订阅文本，若需要查到工具执行这一层，可观察工具调用 span。[ToolCallingAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/ToolCallingAdvisor.java#L342) · [ToolCallingAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/ToolCallingAdvisor.java#L442)

### 记忆和检索放在循环的哪一边

默认记忆 Advisor 的 order 为 `HIGHEST_PRECEDENCE + 200`，默认工具 Advisor 为 `HIGHEST_PRECEDENCE + 300`。
因此记忆在外层，默认保存一次应用调用的输入与最终回答，工具 Advisor 自己保有本轮工具对话。
自动注册时若发现下游有 `MemoryAdvisor`，框架会关闭工具 Advisor 的内部历史转发，让下游记忆 Advisor 逐轮补消息。[Advisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/api/Advisor.java#L39) · [ToolCallingAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/ToolCallingAdvisor.java#L92) · [DefaultChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClient.java#L1314)

`QuestionAnswerAdvisor` 的默认 order 是 `0`，位于默认工具 Advisor 下游。
两者同时使用时，每次工具回合都可能重新进入 RAG，第二次模型请求前也可能产生 Embedding 调用。
若业务要让检索只做一次，可把 RAG Advisor 放在工具循环外层，例如设为 `HIGHEST_PRECEDENCE + 250`，此时默认记忆先补历史，检索结果再进入工具循环。[QuestionAnswerAdvisor](../../advisors/spring-ai-vector-store-advisor/src/main/java/org/springframework/ai/chat/client/advisor/vectorstore/QuestionAnswerAdvisor.java#L85) · [ToolCallingAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/ToolCallingAdvisor.java#L192)

## MCP 工具通过同一个入口注册

使用 `spring-ai-starter-mcp-client` 连接 MCP Server。
下面是 Streamable HTTP 的配置示例，`url` 和 `endpoint` 取自实际 MCP Server。

```yaml
spring:
  ai:
    mcp:
      client:
        type: SYNC
        streamable-http:
          connections:
            alert-center:
              url: http://localhost:8081
              endpoint: /mcp
```

在业务 Bean 中注入 `SyncMcpToolCallbackProvider`，随后像本地工具一样把它加到当前请求。

```java
String answer = client.prompt("请查询 AL-42 的当前状态。")
    .tools(mcpToolCallbackProvider)
    .call().content();
```

构建请求时，`DefaultChatClientUtils` 展开 Provider。同步 MCP Provider 通过 `listTools()` 获取远端工具，应用过滤与名称前缀，再将结果缓存为 `ToolCallback`。
模型选择这类工具后，`SyncMcpToolCallback#call` 将参数组装成 `CallToolRequest`，调用 `McpSyncClient.callTool(...)`。
Boot 创建的 MCP 客户端由应用上下文负责关闭。
远端工具的鉴权、超时与返回错误可在 MCP 客户端及目标 Server 侧排查，模型选择则可从请求工具列表和模型 tool call 查看。[McpStreamableHttpClientProperties](../../auto-configurations/mcp/spring-ai-autoconfigure-mcp-client-common/src/main/java/org/springframework/ai/mcp/client/common/autoconfigure/properties/McpStreamableHttpClientProperties.java#L47) · [McpToolCallbackAutoConfiguration](../../auto-configurations/mcp/spring-ai-autoconfigure-mcp-client-common/src/main/java/org/springframework/ai/mcp/client/common/autoconfigure/McpToolCallbackAutoConfiguration.java#L71) · [SyncMcpToolCallbackProvider](../../mcp/common/src/main/java/org/springframework/ai/mcp/SyncMcpToolCallbackProvider.java#L125) · [SyncMcpToolCallback](../../mcp/common/src/main/java/org/springframework/ai/mcp/SyncMcpToolCallback.java#L150) · [McpClientAutoConfiguration](../../auto-configurations/mcp/spring-ai-autoconfigure-mcp-client-common/src/main/java/org/springframework/ai/mcp/client/common/autoconfigure/McpClientAutoConfiguration.java#L317)

[文档入库与 RAG](04-rag.md)
