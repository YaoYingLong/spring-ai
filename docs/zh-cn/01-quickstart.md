# 接入 Spring Boot

这个命令行应用使用 OpenAI Chat Completions 和 Embeddings。
它用同一个 `ChatClient` 演示六种调用方式，问答文档和告警状态都来自示例数据。

## Maven 依赖

在独立目录创建下面的 `pom.xml`。
Boot 父 POM 管理 Spring Boot 依赖和打包插件，Spring AI BOM 统一管理 Spring AI 模块版本。
`spring-ai-starter-model-openai` 负责装配模型和 ChatClient Builder，`spring-ai-vector-store-advisor` 提供 `QuestionAnswerAdvisor` 并引入向量存储接口及 `SimpleVectorStore`。

```xml
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">
    <modelVersion>4.0.0</modelVersion>
    <parent>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-parent</artifactId>
        <version>4.1.1</version>
        <relativePath/>
    </parent>
    <groupId>example</groupId>
    <artifactId>duty-assistant</artifactId>
    <version>0.0.1</version>

    <dependencyManagement>
        <dependencies>
            <dependency>
                <groupId>org.springframework.ai</groupId>
                <artifactId>spring-ai-bom</artifactId>
                <version>2.0.1</version>
                <type>pom</type>
                <scope>import</scope>
            </dependency>
        </dependencies>
    </dependencyManagement>

    <dependencies>
        <dependency>
            <groupId>org.springframework.ai</groupId>
            <artifactId>spring-ai-starter-model-openai</artifactId>
        </dependency>
        <dependency>
            <groupId>org.springframework.ai</groupId>
            <artifactId>spring-ai-vector-store-advisor</artifactId>
        </dependency>
    </dependencies>

    <build>
        <plugins>
            <plugin>
                <groupId>org.springframework.boot</groupId>
                <artifactId>spring-boot-maven-plugin</artifactId>
            </plugin>
        </plugins>
    </build>
</project>
```

在 `src/main/resources/application.yml` 配置提供方、模型名和凭据。
示例模型名可通过环境变量替换，账号和网关需开通对应能力。
`spring.ai.model.chat` 与 `spring.ai.model.embedding` 分别选择提供方。
`spring.ai.openai.chat.model` 与 `spring.ai.openai.embedding.model` 分别指定发送给提供方的模型名。

```yaml
spring:
  main:
    web-application-type: none
  ai:
    model:
      chat: openai
      embedding: openai
    openai:
      api-key: ${OPENAI_API_KEY}
      chat:
        model: ${OPENAI_CHAT_MODEL:gpt-4.1-mini}
      embedding:
        model: ${OPENAI_EMBEDDING_MODEL:text-embedding-3-small}
```

## 值班助手

将以下代码保存为 `src/main/java/example/duty/DutyAssistantApplication.java`。
`rag` 模式只在当次进程内构建示例索引，`memory` 模式在同一次应用运行中发两条消息。
`stream` 模式在命令行等待流完成，WebFlux 接口可以直接返回 `Flux<String>` 交给 Web 层订阅。

```java
package example.duty;

import java.time.Duration;
import java.util.List;
import java.util.Map;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.MessageChatMemoryAdvisor;
import org.springframework.ai.chat.client.advisor.vectorstore.QuestionAnswerAdvisor;
import org.springframework.ai.chat.memory.ChatMemory;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.tool.annotation.Tool;
import org.springframework.ai.tool.annotation.ToolParam;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.SimpleVectorStore;
import org.springframework.boot.ApplicationRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Bean;

@SpringBootApplication
public class DutyAssistantApplication {

    public static void main(String[] args) {
        var context = SpringApplication.run(DutyAssistantApplication.class, args);
        System.exit(SpringApplication.exit(context));
    }

    @Bean
    ApplicationRunner demo(ChatClient.Builder builder, ChatMemory memory, EmbeddingModel embeddingModel) {
        ChatClient client = builder.defaultSystem("你是值班助手，使用简短的中文回答。").build();

        return args -> {
            String mode = args.getNonOptionArgs().stream().findFirst().orElse("chat");
            switch (mode) {
                case "chat" -> System.out.println(client.prompt()
                    .user(u -> u.text("用一句话解释{concept}。").param("concept", "告警收敛"))
                    .call().content());
                case "stream" -> {
                    client.prompt("用两句话解释告警收敛。").stream().content()
                        .doOnNext(System.out::print)
                        .blockLast(Duration.ofSeconds(60));
                    System.out.println();
                }
                case "json" -> System.out.println(client.prompt("给出一条 P2 告警摘要。")
                    .call().entity(AlertSummary.class));
                case "memory" -> {
                    var advisor = MessageChatMemoryAdvisor.builder(memory).build();
                    String id = "duty-demo";
                    client.prompt("这次讨论的告警编号是 AL-42。")
                        .advisors(advisor)
                        .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, id))
                        .call().content();
                    System.out.println(client.prompt("刚才说的是哪个告警编号？")
                        .advisors(advisor)
                        .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, id))
                        .call().content());
                }
                case "tool" -> System.out.println(client.prompt("请调用工具查询 AL-42 的当前状态。")
                    .tools(new AlertTools())
                    .call().content());
                case "rag" -> {
                    var store = SimpleVectorStore.builder(embeddingModel).build();
                    store.add(List.of(new Document("runbook-close",
                        "恢复后连续观察 15 分钟，确认指标平稳后才能关闭告警。",
                        Map.of("topic", "alerts"))));
                    var advisor = QuestionAnswerAdvisor.builder(store)
                        .searchRequest(SearchRequest.builder()
                            .topK(2).similarityThreshold(0.0).filterExpression("topic == 'alerts'").build())
                        .build();
                    var response = client.prompt("告警恢复后多久可以关闭？")
                        .advisors(advisor).call().chatResponse();
                    if (response != null) {
                        var result = response.getResult();
                        if (result != null) {
                            System.out.println(result.getOutput().getText());
                        }
                        List<Document> sources = response.getMetadata().get(QuestionAnswerAdvisor.RETRIEVED_DOCUMENTS);
                        if (sources != null) {
                            sources.forEach(doc -> System.out.println(doc.getId() + " score=" + doc.getScore()));
                        }
                    }
                }
                default -> throw new IllegalArgumentException("未知模式 " + mode);
            }
        };
    }

    public record AlertSummary(String title, String severity) {}

    public static class AlertTools {

        @Tool(description = "查询指定告警的当前状态")
        public String alertStatus(@ToolParam(description = "告警编号") String alertId) {
            return "AL-42".equals(alertId) ? "RECOVERED" : "UNKNOWN";
        }

    }

}
```

## 启动并查看结果

使用 JDK 17 或以上和 Maven 3.6.3 或以上运行。
将 API Key 注入环境后，在示例工程目录执行以下命令。

```bash
mvn spring-boot:run -Dspring-boot.run.arguments=chat
mvn spring-boot:run -Dspring-boot.run.arguments=stream
mvn spring-boot:run -Dspring-boot.run.arguments=json
mvn spring-boot:run -Dspring-boot.run.arguments=memory
mvn spring-boot:run -Dspring-boot.run.arguments=tool
mvn spring-boot:run -Dspring-boot.run.arguments=rag
```

| 模式 | 观察位置 |
| --- | --- |
| `chat` | `{concept}` 渲染后发送给模型，`content()` 返回回答文本 |
| `stream` | 文本片段逐次打印，最终换行发生在流结束后 |
| `json` | 终端打印 `AlertSummary` 实例，生成内容无法转换时检查模型原始输出 |
| `memory` | 第二次请求带有同一会话的历史，预期能答出 `AL-42` |
| `tool` | 若模型返回工具调用，Java 方法执行后返回 `RECOVERED`，模型据此生成回答 |
| `rag` | 预期召回 `runbook-close`，模型回答包含 15 分钟，打印的 `score` 是检索分数 |

示例把相似度阈值设为 `0.0`，这是 `SearchRequest` 接受的最低阈值。
实际检索阈值要结合所用后端、Embedding 模型和召回样本确定。
换成自建 OpenAI 兼容网关时，可在同一段配置加入 `spring.ai.openai.base-url`，例如 `http://localhost:8081/v1`，并核对它是否暴露所需的聊天和向量接口。

## 本地模拟验证

本次用 Spring AI `2.0.1` 和 Spring Boot `4.1.1` 启动示例，并用本地 HTTP 服务模拟 OpenAI 的聊天、SSE 和 Embeddings 响应。
六种模式都执行成功。
其中 `memory` 的第二次请求携带首轮消息，`tool` 的第二次请求携带 Java 方法返回的 `RECOVERED`。
`rag` 捕获到了维数探测、文档向量化、查询向量化和聊天请求，模型请求的用户消息包含「15 分钟」，示例打印 `runbook-close score=1.0`。
模型生成质量及账号权限需要在实际服务环境中确认。

## 选择返回类型

`content()` 取首条候选回答的文本，`chatResponse()` 保留候选、响应元数据和用量，`chatClientResponse()` 进一步保留 Advisor 上下文。
需要输出 Java 对象时用 `entity(Type.class)`，需要同时保留模型响应和对象时用 `responseEntity(Type.class)`。
`stream().chatResponse()` 适合需要逐段读取文本之外信息的调用方。

[ChatClient 源码与请求执行顺序](02-chat-runtime.md)
