# Spring AI 从接入到源码

Spring AI 把聊天、向量化和工具调用接入 Spring 应用。
这个系列从一个值班助手开始，用文档回答「告警恢复后多久关闭」，用工具查询「告警 AL-42 现在是什么状态」，再沿请求找到真正调用模型、读取历史和访问存储的位置。

| 章节 | 可以查到什么 |
| --- | --- |
| [01 接入 Spring Boot](01-quickstart.md) | 从一个 Maven 工程启动，试验同步、流式、结构化输出、多轮记忆、工具调用和文档问答 |
| [02 ChatClient、Advisor 与模型](02-chat-runtime.md) | Builder 从哪里注入，Prompt 怎样组装，Advisor 怎样执行，OpenAI SDK 在哪一层收发请求 |
| [03 会话记忆、工具调用与 MCP](03-memory-tools-mcp.md) | 会话 ID 如何选历史，工具参数怎么传给 Java 或 MCP，哪些 Advisor 会在工具回合重跑 |
| [04 文档入库与 RAG](04-rag.md) | Reader、切片、Embedding、向量搜索、元数据过滤、引用来源和模块化 RAG |
| [05 模块索引、观测与排查](05-modules-and-observability.md) | Maven 模块如何依赖，一次问答有哪些观测边界，常见症状从哪里开始查 |

入门例子固定使用 **Spring AI `2.0.1`、Spring Boot `4.1.1` 和 Java 17 或以上**，源码章节以当前 checkout 的 **`2.1.0-SNAPSHOT`** 为准。
本仓库的 `HEAD` 为 `e736b9cc9`，父 POM 声明 Boot `4.2.0-SNAPSHOT`、OpenAI Java SDK `4.49.0` 和 MCP SDK `2.0.0`。
源码链接按整理时的工作区定位，后续提交移动行号时可按类名和方法名继续查找。[父 POM](../../pom.xml)

## 一次值班问答走过哪些组件

```mermaid
flowchart LR
    U["业务代码"] --> C["ChatClient"]
    C --> A["Advisor 链"]
    A --> M["ChatModel"]
    M --> P["模型服务"]
    A --> H["ChatMemory"]
    H --> HR["ChatMemoryRepository"]
    A --> V["VectorStore"]
    V --> E["EmbeddingModel"]
    A --> T["ToolCallingManager"]
    T --> L["本地 ToolCallback"]
    T --> R["MCP ToolCallback"]
```

模型服务根据当前 `Prompt` 生成文本或给出工具调用请求。
Spring AI 在应用侧准备消息、检索资料、运行工具，并决定是否将工具结果带入下一次模型请求。
聊天模型、向量模型、向量存储和会话存储各有自己的接口，能独立选型。

阅读源码时，可以先跑一次 `chat` 找到 `ChatModel.call(Prompt)`，再用 `tool` 对照两次模型请求。
最后跑 `rag` 并查看召回的文档 ID、元数据和分数，区分应用实际检索到的内容与模型生成的答案。[入门示例](01-quickstart.md)
