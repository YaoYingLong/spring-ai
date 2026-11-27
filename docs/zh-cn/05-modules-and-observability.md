# 模块索引、观测与排查

从 `ChatClient` 入口可以找到问答的编排代码，从具体模型或向量存储找到网络请求。
运行时看 Micrometer Observation，也可以用相同的组件边界定位延迟和异常。

## Maven 模块怎么读

```mermaid
flowchart LR
    C["spring-ai-client-chat"] --> M["spring-ai-model"]
    M --> B["spring-ai-commons"]
    S["spring-ai-vector-store"] --> M
    R["spring-ai-rag"] --> C
    R --> S
    Q["spring-ai-vector-store-advisor"] --> C
    Q --> S
```

箭头表示依赖方向。
模型与存储适配器选择具体外部系统，自动配置匹配 Boot 条件并构造 Bean，Starter 将相关依赖组合起来。

| 职责 | 模块和源码入口 |
| --- | --- |
| 文档、Reader、文本拆分 | [spring-ai-commons](../../spring-ai-commons/pom.xml) · [Document](../../spring-ai-commons/src/main/java/org/springframework/ai/document/Document.java#L136) · [TokenTextSplitter](../../spring-ai-commons/src/main/java/org/springframework/ai/transformer/splitter/TokenTextSplitter.java#L48) |
| 聊天、Embedding、提示模板、结构化转换 | [spring-ai-model](../../spring-ai-model/pom.xml) · [ChatModel](../../spring-ai-model/src/main/java/org/springframework/ai/chat/model/ChatModel.java#L42) · [EmbeddingModel](../../spring-ai-model/src/main/java/org/springframework/ai/embedding/EmbeddingModel.java#L48) · [PromptTemplate](../../spring-ai-model/src/main/java/org/springframework/ai/chat/prompt/PromptTemplate.java#L56) |
| Advisor、同步和流式编排 | [spring-ai-client-chat](../../spring-ai-client-chat/pom.xml) · [ChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/ChatClient.java#L82) · [DefaultAroundAdvisorChain](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/DefaultAroundAdvisorChain.java#L61) |
| 向量搜索和元数据过滤 | [spring-ai-vector-store](../../spring-ai-vector-store/pom.xml) · [SearchRequest](../../spring-ai-vector-store/src/main/java/org/springframework/ai/vectorstore/SearchRequest.java#L48) · [SimpleVectorStore](../../spring-ai-vector-store/src/main/java/org/springframework/ai/vectorstore/SimpleVectorStore.java#L104) |
| 文档问答、模块化检索 | [spring-ai-vector-store-advisor](../../advisors/spring-ai-vector-store-advisor/pom.xml) · [spring-ai-rag](../../spring-ai-rag/pom.xml) |
| 聊天模型接入 | [OpenAI](../../models/spring-ai-openai/pom.xml) · [Ollama](../../models/spring-ai-ollama/pom.xml) · [Anthropic](../../models/spring-ai-anthropic/pom.xml) |
| 存储适配 | [PgVector](../../vector-stores/spring-ai-pgvector-store/pom.xml) · [JDBC 记忆仓库](../../memory-repositories/spring-ai-model-chat-memory-repository-jdbc/pom.xml) |
| 读取器与扩展能力 | [PDF 读取器](../../document-readers/spring-ai-pdf-document-reader/pom.xml) · [MCP 模块](../../mcp/common/pom.xml) · [工具检索 Advisor](../../advisors/spring-ai-tool-search-advisor/pom.xml) |
| Spring Boot 装配、依赖版本 | [OpenAI 自动配置](../../auto-configurations/models/spring-ai-autoconfigure-model-openai/pom.xml) · [OpenAI Starter](../../starters/spring-ai-starter-model-openai/pom.xml) · [Spring AI BOM](../../spring-ai-bom/pom.xml) |

生成图像从 `ImageModel.call(ImagePrompt)` 进入，语音转文本使用 `TranscriptionModel`，文本转语音使用 `TextToSpeechModel`。
这些接口沿用模型、请求和响应的分层，各自返回对应的媒体或文本结果。[ImageModel](../../spring-ai-model/src/main/java/org/springframework/ai/image/ImageModel.java#L22) · [TranscriptionModel](../../spring-ai-model/src/main/java/org/springframework/ai/audio/transcription/TranscriptionModel.java#L32) · [TextToSpeechModel](../../spring-ai-model/src/main/java/org/springframework/ai/audio/tts/TextToSpeechModel.java#L28)

工具很多时，`ToolSearchToolCallingAdvisor` 可以先索引可用工具，向模型提供一个搜索工具，再把查到的工具加入后续回合。
这使用工具索引检索可执行能力，文档 RAG 则使用向量存储检索可供生成回答的资料。[ToolSearchToolCallingAdvisor](../../advisors/spring-ai-tool-search-advisor/src/main/java/org/springframework/ai/chat/client/advisor/toolsearch/ToolSearchToolCallingAdvisor.java#L76)
确认能力时要看实际 Starter 引入的适配器、自动配置条件和使用的模型名，可以从仓库参考手册按能力查找入口。[仓库参考手册目录](../../spring-ai-docs/src/main/antora/modules/ROOT/nav.adoc)

## 一次工具问答的观测边界

运行入门例子的 `tool` 模式时，一次 ChatClient 调用里可以有两次 ChatModel 调用和一次工具执行。
需要区分整体耗时、模型调用耗时及单次 HTTP 尝试。
使用 OpenAI Java SDK 的聊天适配器时，底层 HTTP 观测和 SDK 重试配置可继续查 `OpenAiSetup`。
`gen_ai.client.token.usage` 对应模型调用的用量，工具循环还会把各回合的 usage 汇总到最终响应中。[OpenAiSetup](../../models/spring-ai-openai/src/main/java/org/springframework/ai/openai/setup/OpenAiSetup.java#L55) · [ToolCallingAdvisor](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/advisor/ToolCallingAdvisor.java#L247) · [仓库观测文档](../../spring-ai-docs/src/main/antora/modules/ROOT/pages/observability/index.adoc)

| 观测名称 | 对应的实际操作 | 排查时看什么 |
| --- | --- | --- |
| `spring.ai.chat.client` | 取一次 ChatClient 响应 | 应用侧整体耗时，含 Advisor、模型和相关工具回合 |
| `spring.ai.advisor` | 执行 Advisor 链上的节点 | 看节点名称与子观测，外层 Advisor 的耗时会包含其下游 |
| `gen_ai.client.operation` | 一次聊天或 Embedding 模型操作 | 用 operation、provider 和 model 区分，工具循环可出现多个聊天模型操作 |
| `spring.ai.tool` | Manager 执行一个工具回调 | 工具名、结果和执行失败位置 |
| `db.vector.client.operation` | 向量存储的 query、add、upsert、delete 等 | 关注检索及入库耗时，检索可能包含查询向量化 |

`ObservationRegistry` 接收观测事件，Convention 定义名称与键值，Handler 将事件用于指标或追踪。
`VectorStoreObservationContext` 保存一次向量操作的数据，公开的 `similaritySearch` 等方法通过 `AbstractObservationVectorStore` 包装并调用 `doSimilaritySearch` 等具体实现。
构造向量存储的观测上下文时可能先读取模型维数，若适配器尚未缓存维数，会多发一次用于探测的 Embedding 请求。[SimpleVectorStore](../../spring-ai-vector-store/src/main/java/org/springframework/ai/vectorstore/SimpleVectorStore.java#L291) · [AbstractEmbeddingModel](../../spring-ai-model/src/main/java/org/springframework/ai/embedding/AbstractEmbeddingModel.java#L95)

流式路径从 Reactor Context 关联父级观测，并在结束、错误或取消时停止已启动的观测。[AbstractObservationVectorStore](../../spring-ai-vector-store/src/main/java/org/springframework/ai/vectorstore/observation/AbstractObservationVectorStore.java#L168) · [DefaultChatModelObservationConvention](../../spring-ai-model/src/main/java/org/springframework/ai/chat/observation/DefaultChatModelObservationConvention.java#L40) · [DefaultChatClient](../../spring-ai-client-chat/src/main/java/org/springframework/ai/chat/client/DefaultChatClient.java#L720)

模型名、提供方、操作类型等可用于指标聚合。
会话 ID、工具调用 ID 和查询正文取值多，适合按需查询 trace 或日志。
若需要临时看内容，可核对 `spring.ai.chat.client.observations.log-prompt`、`spring.ai.tools.observations.include-content`、`spring.ai.vectorstore.observations.log-query-response`。
这些开关默认关闭，应结合实际数据范围和采集策略启用。[仓库观测文档](../../spring-ai-docs/src/main/antora/modules/ROOT/pages/observability/index.adoc)

## 常见症状与检查位置

| 现象 | 先检查 | 接着确认 |
| --- | --- | --- |
| 注入 Builder 失败或 ChatModel 有歧义 | 模型 Starter 和 `spring.ai.model.chat` | 自动配置条件报告中的模型 Bean 以及构造器注入类型 |
| 聊天可用，向量查询失败 | `spring.ai.model.embedding` 与向量模型名 | Embeddings 路由、实际返回维数、索引列维数 |
| 提示词里没有上轮消息 | Memory Advisor 是否注册，是否使用同一 `conversationId` | Repository 实际保存的消息与模型请求的消息顺序 |
| 模型有 tool call，业务方法未执行 | 调用入口是 ChatClient 还是直接 ChatModel | 工具 Advisor 有没有进入、定义名和回调名是否匹配 |
| 一次问答出现多次 Embedding | 区分维数探测、入库和查询 | RAG Advisor 是否位于工具循环下游，是否打开多查询扩展 |
| 检索结果为空 | `SearchRequest` 中的 query、filter、threshold 和 topK | 切片是否保留，索引有无记录，使用同一向量模型 |
| 回答与资料不一致 | 响应元数据中的召回文档是否包含条款 | 增强后的用户消息中是否含同一段文本，模型输出又如何使用 |
| 流有响应但前端没有逐段显示 | 服务端订阅的是 `stream().content()` 还是最终聚合结果 | 响应类型、HTTP 代理缓冲和前端读取方式 |

## 对照仓库测试

在当前源码 checkout 阅读已有测试时，可以分别找以下入口。
这些用例有助于区分应用编排、检索算法与模型适配器各自应满足的契约。

| 流程 | 入口 |
| --- | --- |
| Boot 生成 Builder、ChatClient 请求构造 | [ChatClientAutoConfigurationTests](../../auto-configurations/models/chat/client/spring-ai-autoconfigure-model-chat-client/src/test/java/org/springframework/ai/model/chat/client/autoconfigure/ChatClientAutoConfigurationTests.java#L43) · [DefaultChatClientTests](../../spring-ai-client-chat/src/test/java/org/springframework/ai/chat/client/DefaultChatClientTests.java#L85) |
| 工具自动注册及回合、会话窗口 | [ToolCallingAdvisorAutoRegistrationTests](../../spring-ai-client-chat/src/test/java/org/springframework/ai/chat/client/ToolCallingAdvisorAutoRegistrationTests.java#L74) · [ToolCallingAdvisorTests](../../spring-ai-client-chat/src/test/java/org/springframework/ai/chat/client/advisor/ToolCallingAdvisorTests.java#L77) · [MessageWindowChatMemoryTests](../../spring-ai-model/src/test/java/org/springframework/ai/chat/memory/MessageWindowChatMemoryTests.java#L38) |
| 文本分块、过滤、RAG | [TokenTextSplitterTest](../../spring-ai-commons/src/test/java/org/springframework/ai/transformer/splitter/TokenTextSplitterTest.java#L35) · [SimpleVectorStoreWithFilterTests](../../spring-ai-vector-store/src/test/java/org/springframework/ai/vectorstore/SimpleVectorStoreWithFilterTests.java#L46) · [RetrievalAugmentationAdvisorTests](../../spring-ai-rag/src/test/java/org/springframework/ai/chat/client/advisor/RetrievalAugmentationAdvisorTests.java#L50) |
| SDK 映射和模型端集成 | [OpenAiChatModelTests](../../models/spring-ai-openai/src/test/java/org/springframework/ai/openai/OpenAiChatModelTests.java#L100) · [OpenAiChatModelIT](../../models/spring-ai-openai/src/test/java/org/springframework/ai/openai/chat/OpenAiChatModelIT.java#L97) |

例如在仓库根目录使用项目规定的 JDK 运行 ChatClient 的定向单测。

```bash
./mvnw -am -pl spring-ai-client-chat -Dspring-javaformat.skip=true \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Dtest=DefaultChatClientTests,ToolCallingAdvisorAutoRegistrationTests,ToolCallingAdvisorTests test
```

需连真实模型的用例按仓库的 Integration Test 配置运行，缺少 API Key 时可能被跳过。
先检查测试报告里的实际执行数和跳过数，再解读结果。[构建和集成测试说明](../../AGENTS.md)

[回到 Spring AI 文档目录](README.md)
