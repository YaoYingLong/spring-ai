# 文档入库与 RAG

值班手册规定「恢复后连续观察 15 分钟，确认指标平稳后才能关闭告警」。
检索增强生成（RAG）在回答前查到相关条款，把正文和问题一起发给聊天模型。
Embedding 模型把文档或问题编码成向量，向量存储据此选出相关条款，聊天模型用查到的内容回答。

## 从手册到向量索引

```mermaid
flowchart LR
    R["手册文件"] --> D["DocumentReader"]
    D --> S["DocumentTransformer / 拆分"]
    S --> V["VectorStore.add"]
    V --> E["EmbeddingModel"]
    E --> I["文档向量和元数据"]
    Q["用户问题"] --> SE["VectorStore.similaritySearch"]
    I --> SE
    SE --> P["Advisor 补充 Prompt"]
    P --> M["ChatModel"]
```

`DocumentReader` 将文本、PDF 或 Markdown 等输入转成 `Document`。
一个 Document 有 ID、正文或媒体、元数据，检索返回时还可带 score。
`DocumentTransformer` 可以拆分正文或补充元数据。
`VectorStore` 接受转换后的 Document 并写入索引。
基础接口和 `TextReader` 在 `spring-ai-commons`，PDF、Markdown 等读取器位于 `document-readers/`。[Document](../../spring-ai-commons/src/main/java/org/springframework/ai/document/Document.java#L136) · [TextReader](../../spring-ai-commons/src/main/java/org/springframework/ai/reader/TextReader.java#L87) · [DocumentTransformer](../../spring-ai-commons/src/main/java/org/springframework/ai/document/DocumentTransformer.java#L22) · [VectorStore](../../spring-ai-vector-store/src/main/java/org/springframework/ai/vectorstore/VectorStore.java#L55)

入门示例直接构造一篇短文档。
换成文件时，可从类路径加载 `runbook.txt`，在分块时沿用 `topic` 过滤字段。

```java
var reader = new TextReader(new ClassPathResource("runbook.txt"));
reader.getCustomMetadata().put("topic", "alerts");

var splitter = TokenTextSplitter.builder()
    .withChunkSize(400)
    .withMinChunkLengthToEmbed(0)
    .build();
List<Document> chunks = splitter.apply(reader.get());
if (!chunks.isEmpty()) {
    vectorStore.add(chunks);
}
```

`TextSplitter` 为文本片段创建 Document 并带上元数据。
`TokenTextSplitter` 默认用 JTokkit 的 `CL100K_BASE` 编码，先按 800 token 取候选片段。
剩余文本超过一个候选块时，它尝试从候选片段的最后一个配置标点切开，标点下标要大于字符阈值。
分块会消费已处理的 token，块之间没有重叠。
短块是否保留取决于清理后的文本长度是否 **严格大于** `minChunkLengthToEmbed`，示例设为 `0` 以保留有正文的短条款。
默认标点为英文句点、问号、感叹号和换行，中文标点可按材料通过 `withPunctuationMarks` 指定。[TextSplitter](../../spring-ai-commons/src/main/java/org/springframework/ai/transformer/splitter/TextSplitter.java#L133) · [TokenTextSplitter](../../spring-ai-commons/src/main/java/org/springframework/ai/transformer/splitter/TokenTextSplitter.java#L50) · [TokenTextSplitter](../../spring-ai-commons/src/main/java/org/springframework/ai/transformer/splitter/TokenTextSplitter.java#L172)

`SimpleVectorStore#doAdd` 对每篇 Document 调用 `EmbeddingModel.embed(document)`，按 ID 保存正文、元数据和向量。
同 ID 会覆盖本地条目。
查询时调用 `EmbeddingModel.embed(query)` 生成查询向量。
以 OpenAI 为例，Embedding 适配器把文本、模型名和维数等选项转为 SDK 请求，调用 Embeddings API 后将响应转换成向量。
入库与查询需要使用相同的向量空间，换模型或改变向量维数时应一起重建索引并核对后端 schema。[SimpleVectorStore](../../spring-ai-vector-store/src/main/java/org/springframework/ai/vectorstore/SimpleVectorStore.java#L129) · [SimpleVectorStore](../../spring-ai-vector-store/src/main/java/org/springframework/ai/vectorstore/SimpleVectorStore.java#L281) · [OpenAiEmbeddingModel](../../models/spring-ai-openai/src/main/java/org/springframework/ai/openai/OpenAiEmbeddingModel.java#L273)

## 查询、过滤与相似度

示例把「告警恢复后多久可以关闭」传入 `QuestionAnswerAdvisor`。
它复制预设的 `SearchRequest`，用当前用户消息覆盖 query，再调用 `vectorStore.similaritySearch(...)`。
`topic == 'alerts'` 是文档元数据条件。
`SimpleVectorStore` 先生成查询向量，再过滤候选、计算余弦相似度、按相似度阈值筛选、按分数降序取 Top K。
元数据匹配且分数达到阈值的文档才能参加排序，`topK=2` 表示返回至多两条。
当前实现计算原始余弦分数，因此 `0.0` 阈值会排除负分。
`SearchRequest` 的默认阈值为 `0.0`，默认 Top K 为 `4`。[QuestionAnswerAdvisor](../../advisors/spring-ai-vector-store-advisor/src/main/java/org/springframework/ai/chat/client/advisor/vectorstore/QuestionAnswerAdvisor.java#L119) · [SimpleVectorStore](../../spring-ai-vector-store/src/main/java/org/springframework/ai/vectorstore/SimpleVectorStore.java#L169) · [SearchRequest](../../spring-ai-vector-store/src/main/java/org/springframework/ai/vectorstore/SearchRequest.java#L55)

```java
var request = SearchRequest.builder()
    .query("告警恢复后多久可以关闭？")
    .filterExpression("topic == 'alerts'")
    .topK(2)
    .similarityThreshold(0.0)
    .build();
List<Document> sources = vectorStore.similaritySearch(request);
```

过滤与打分分别处理元数据和向量。
`SimpleVectorStore` 取到查询向量后，按下列顺序消费候选。

```java
return this.store.values().stream()
    .filter(document -> doFilterPredicate(request.getFilterExpression()).test(document))
    .map(content -> content
        .toDocument(EmbeddingMath.cosineSimilarity(userQueryEmbedding, content.getEmbedding())))
    .filter(document -> document.getScore() != null && document.getScore() >= request.getSimilarityThreshold())
    .sorted(Comparator.comparing(Document::getScore).reversed())
    .limit(request.getTopK())
    .toList();
```

运行时可通过 `QuestionAnswerAdvisor.FILTER_EXPRESSION` 提供本轮过滤条件。
非空动态条件会覆盖静态条件，租户与主题等必须同时成立的条件需要放在同一表达式里。
上面的打分与阈值解释针对 `SimpleVectorStore`，切换后端时应检查它实际使用的距离度量、过滤表达式转换和索引类型。
例如 `PgVectorStore` 会把查询向量和距离条件下推到 SQL。[QuestionAnswerAdvisor](../../advisors/spring-ai-vector-store-advisor/src/main/java/org/springframework/ai/chat/client/advisor/vectorstore/QuestionAnswerAdvisor.java#L176) · [PgVectorStore](../../vector-stores/spring-ai-pgvector-store/src/main/java/org/springframework/ai/vectorstore/pgvector/PgVectorStore.java#L425)

## 把召回结果带入模型

`QuestionAnswerAdvisor#before` 拼接召回文档的正文，用模板增强当前用户消息。
当本次检索为空时，它用空的文档上下文渲染提示并继续执行。
`after` 将召回 Document 放入响应元数据的 `qa_retrieved_documents`，可以由业务层读出 ID、元数据及分数。
此列表描述实际召回项，展示引用时可以用这些字段构造链接。
正文拼接使用 `Document.getText()`，要让模型输出某个来源 ID，需要在增强文本中提供该 ID。[QuestionAnswerAdvisor](../../advisors/spring-ai-vector-store-advisor/src/main/java/org/springframework/ai/chat/client/advisor/vectorstore/QuestionAnswerAdvisor.java#L142) · [QuestionAnswerAdvisor](../../advisors/spring-ai-vector-store-advisor/src/main/java/org/springframework/ai/chat/client/advisor/vectorstore/QuestionAnswerAdvisor.java#L160)

## 需要改写查询或重排时

「它恢复后还要等多久」缺少实体，向量查询可先根据历史改写成完整问题。
需要这些处理步骤时，引入 `spring-ai-rag`，用 `RetrievalAugmentationAdvisor` 替换简单的 `QuestionAnswerAdvisor`。

```java
var ragAdvisor = RetrievalAugmentationAdvisor.builder()
    .documentRetriever(VectorStoreDocumentRetriever.builder()
        .vectorStore(vectorStore)
        .topK(4)
        .build())
    .build();

var response = client.prompt("告警恢复后多久可以关闭？")
    .advisors(ragAdvisor).call().chatResponse();
```

启用改写时，`QueryTransformer` 读取当前 Prompt 已有的消息历史并顺序变换 `Query`。
配置 `QueryExpander` 后，可以提交多条查询并行检索。
当前 Advisor 用 `taskExecutor` 提交任务，然后等待检索完成再合并结果。
默认 Joiner 会按文档 ID 去重并排序，配置的 `DocumentPostProcessor` 在合并后运行。
`QueryAugmenter` 用**原始问题**和处理后的文档生成最终用户消息。
默认 `ContextualQueryAugmenter` 在无文档时生成提示模型无法回答的指令，随后由模型生成结果。
应用可从 `ChatResponse.metadata` 的 `rag_document_context` 字段读取最终资料列表。[RetrievalAugmentationAdvisor](../../spring-ai-rag/src/main/java/org/springframework/ai/rag/advisor/RetrievalAugmentationAdvisor.java#L124) · [RetrievalAugmentationAdvisor](../../spring-ai-rag/src/main/java/org/springframework/ai/rag/advisor/RetrievalAugmentationAdvisor.java#L156) · [RetrievalAugmentationAdvisor](../../spring-ai-rag/src/main/java/org/springframework/ai/rag/advisor/RetrievalAugmentationAdvisor.java#L201) · [ContextualQueryAugmenter](../../spring-ai-rag/src/main/java/org/springframework/ai/rag/generation/augmentation/ContextualQueryAugmenter.java#L145)

多查询的 `topK` 限制单次检索的返回量。
若需要控制合并后的文档总数或 Prompt 预算，可在后处理中截断。
流式 Advisor 调度 before 的调度器和并行检索执行器是两个配置位置。
长期运行的应用可以通过 `taskExecutor(...)` 注入由容器管理生命周期的执行器。[RetrievalAugmentationAdvisor](../../spring-ai-rag/src/main/java/org/springframework/ai/rag/advisor/RetrievalAugmentationAdvisor.java#L231) · [RetrievalAugmentationAdvisor](../../spring-ai-rag/src/main/java/org/springframework/ai/rag/advisor/RetrievalAugmentationAdvisor.java#L314)

[模块索引、观测与排查](05-modules-and-observability.md)
