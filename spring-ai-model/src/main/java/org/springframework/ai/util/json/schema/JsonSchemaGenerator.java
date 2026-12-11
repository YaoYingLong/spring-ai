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

package org.springframework.ai.util.json.schema;

import java.lang.reflect.Method;
import java.lang.reflect.Parameter;
import java.lang.reflect.Type;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.annotation.JsonPropertyDescription;
import com.github.victools.jsonschema.generator.Module;
import com.github.victools.jsonschema.generator.Option;
import com.github.victools.jsonschema.generator.OptionPreset;
import com.github.victools.jsonschema.generator.SchemaGenerator;
import com.github.victools.jsonschema.generator.SchemaGeneratorConfig;
import com.github.victools.jsonschema.generator.SchemaGeneratorConfigBuilder;
import com.github.victools.jsonschema.generator.SchemaVersion;
import com.github.victools.jsonschema.module.jackson.JacksonOption;
import com.github.victools.jsonschema.module.jackson.JacksonSchemaModule;
import com.github.victools.jsonschema.module.swagger2.Swagger2Module;
import io.swagger.v3.oas.annotations.media.Schema;
import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.node.ObjectNode;

import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.model.KotlinModule;
import org.springframework.ai.tool.annotation.ToolParam;
import org.springframework.ai.util.JacksonUtils;
import org.springframework.core.KotlinDetector;
import org.springframework.core.Nullness;
import org.springframework.util.Assert;
import org.springframework.util.ClassUtils;
import org.springframework.util.StringUtils;

/**
 * Utilities to generate JSON Schemas from Java types and method signatures. It's designed
 * to work well in the context of tool calling and structured outputs, aiming at ensuring
 * consistency and robustness across different model providers.
 * <p>
 * Metadata such as descriptions and required properties can be specified using one of the
 * following supported annotations:
 * <p>
 * <ul>
 * <li>{@code @ToolParam(required = ..., description = ...)}</li>
 * <li>{@code @JsonProperty(required = ...)}</li>
 * <li>{@code @JsonClassDescription(...)}</li>
 * <li>{@code @JsonPropertyDescription(...)}</li>
 * <li>{@code @Schema(required = ..., description = ...)}</li>
 * <li>{@code @Nullable}</li>
 * </ul>
 * <p>
 * If none of these annotations are present, the default behavior is to consider the
 * property as required and not to include a description.
 * <p>
 *
 * @author Thomas Vitale
 * @author Sebastien Deleuze
 * @since 1.0.0
 */
public final class JsonSchemaGenerator {

	/**
	 * To ensure consistency and robustness across different model providers, all
	 * properties in the JSON Schema are considered required by default. This behavior can
	 * be overridden by setting the {@link ToolParam#required()},
	 * {@link JsonProperty#required()}, or {@link Schema#requiredMode()}} annotation.
	 */
	private static final boolean PROPERTY_REQUIRED_BY_DEFAULT = true;

	private static final SchemaGenerator typeSchemaGenerator;

	private static final SchemaGenerator subtypeSchemaGenerator;

	/*
	 * Initialize JSON Schema generators.
	 */
	static {
		// 组合 Jackson、Swagger 与 Spring AI 三个模块，用于解析对象内部字段的必填性、顺序和描述
		Module jacksonModule = new JacksonSchemaModule(JacksonOption.RESPECT_JSONPROPERTY_REQUIRED,
				JacksonOption.RESPECT_JSONPROPERTY_ORDER);
		Module openApiModule = new Swagger2Module();
		Module springAiSchemaModule = PROPERTY_REQUIRED_BY_DEFAULT ? new SpringAiSchemaModule()
				: new SpringAiSchemaModule(SpringAiSchemaModule.Option.PROPERTY_REQUIRED_FALSE_BY_DEFAULT);

		// 基于 JSON Schema Draft 2020-12 构建配置；PLAIN_DEFINITION_KEYS 生成扁平可读的 $defs 键名
		SchemaGeneratorConfigBuilder schemaGeneratorConfigBuilder = new SchemaGeneratorConfigBuilder(
				SchemaVersion.DRAFT_2020_12, OptionPreset.PLAIN_JSON)
			.with(jacksonModule)
			.with(openApiModule)
			.with(springAiSchemaModule)
			.with(Option.EXTRA_OPEN_API_FORMAT_VALUES)
			.with(Option.PLAIN_DEFINITION_KEYS);

		if (KotlinDetector.isKotlinReflectPresent()) {
			schemaGeneratorConfigBuilder.with(new KotlinModule());
		}

		// 顶层类型生成器（保留 $schema 版本字段），供 generateForType 使用
		SchemaGeneratorConfig typeSchemaGeneratorConfig = schemaGeneratorConfigBuilder.build();
		typeSchemaGenerator = new SchemaGenerator(typeSchemaGeneratorConfig);

		// 子类型生成器（去掉 $schema 版本字段），供 generateForMethodInput 为单个方法参数生成内嵌子 Schema
		SchemaGeneratorConfig subtypeSchemaGeneratorConfig = schemaGeneratorConfigBuilder
			.without(Option.SCHEMA_VERSION_INDICATOR)
			.build();
		subtypeSchemaGenerator = new SchemaGenerator(subtypeSchemaGeneratorConfig);
	}

	private JsonSchemaGenerator() {
	}

	// 对静态共享的 victools SchemaGenerator 实例加锁，保证并发生成 Schema 时的线程安全
	private static ObjectNode generateSchema(SchemaGenerator generator, Type type) {
		synchronized (generator) {
			return generator.generateSchema(type);
		}
	}

	/**
	 * Generate a JSON Schema for a method's input parameters.
	 *
	 * 负责把一个Java方法的参数列表整体包装成一个JSON Schema Draft 2020-12的object Schema字符串，供大模型在发起Tool Call时按字段构造入参JSON
	 * MethodToolCallbackProvider扫描@Tool方法时通过ToolDefinitions.from(method)触发。
	 *
	 */
	// 将Java方法的参数列表整体包装为一个JSON Schema Draft 2020-12的object Schema（主要供ToolDefinitions.from/builder调用）
	public static String generateForMethodInput(Method method, SchemaOption... schemaOptions) {
		// 1. 初始化根Schema骨架：方法入参对外表现为单个JSON对象，$defs先占位承接子Schema提升上来的类型定义
		ObjectNode schema = JacksonUtils.getDefaultJsonMapper().createObjectNode();
		schema.put("$schema", SchemaVersion.DRAFT_2020_12.getIdentifier());
		schema.put("type", "object");
		ObjectNode defs = schema.putObject("$defs");

		ObjectNode properties = schema.putObject("properties");
		List<String> required = new ArrayList<>();

		// 2. 按方法声明顺序遍历参数，逐个生成子 Schema 并收集必填项
		for (int i = 0; i < method.getParameterCount(); i++) {
			// 依赖编译选项-parameters保留真实参数名，需与MethodToolCallback运行时按参数名取值保持一致
			String parameterName = method.getParameters()[i].getName();
			// 使用genericParameterTypes保留List<T>、Map<K,V>等完整泛型信息
			Type parameterType = method.getGenericParameterTypes()[i];
			// 跳过ToolContext（及其子类）：由应用侧在执行期注入，不暴露给大模型
			if (parameterType instanceof Class<?> parameterClass
					&& ClassUtils.isAssignable(ToolContext.class, parameterClass)) {
				// A ToolContext method parameter is not included in the JSON Schema
				// generation.
				// It's a special type used by Spring AI to pass contextual data to tools
				// outside the model interaction flow.
				continue;
			}
			// 跳过Kotlin suspend函数末尾由编译器生成的合成Continuation参数
			// A Kotlin suspend function carries a synthetic trailing Continuation
			// parameter that is not part of the tool contract and must not appear in
			// the generated schema.
			if (KotlinDetector.isSuspendingFunction(method) && i == method.getParameterCount() - 1) {
				continue;
			}
			// 判定参数是否必填（优先级：@ToolParam > @JsonProperty > @Schema > @Nullable > 默认必填）
			if (isMethodParameterRequired(method, i)) {
				required.add(parameterName);
			}
			// 使用不含$schema标识的subtypeSchemaGenerator为当前参数生成独立子Schema
			ObjectNode parameterNode = generateSchema(subtypeSchemaGenerator, parameterType);
			// 将子Schema中的$defs提升到根Schema，避免内联到properties.<paramName>后"#/$defs/..."引用悬空；
			// 若不同参数出现同名但结构不同的定义，hoistDefsToRoot会加数字后缀重命名并同步重写本批次的$ref
			// victools generates self-contained schemas where $defs and the $ref
			// pointers into them are rooted at the sub-schema. Inlining the
			// sub-schema under properties.<paramName> re-parents existing
			// "#/$defs/<Name>" refs to the outer root, leaving them unresolvable.
			// Hoist $defs to the outer root so those refs resolve again.
			JsonSchemaUtils.hoistDefsToRoot(schema, parameterNode);
			// 移除参数顶层节点的OpenAPI format（如date-time/uuid），避免部分模型（如Mistral）不兼容；注意此处未递归移除嵌套字段的format
			// Remove OpenAPI format as some LLMs (like Mistral) don't handle them.
			parameterNode.remove("format");
			// 提取参数级描述（优先级：@ToolParam > @JsonPropertyDescription > @Schema），有值时会覆盖类型自身生成的description
			String parameterDescription = getMethodParameterDescription(method, i);
			if (StringUtils.hasText(parameterDescription)) {
				parameterNode.put("description", parameterDescription);
			}
			properties.set(parameterName, parameterNode);
		}

		// 3. 收尾与后处理：无引用定义时移除空的 $defs，保持输出简洁
		if (defs.isEmpty()) {
			schema.remove("$defs");
		}

		// 始终输出 required 数组（无参或全部可选时为空数组 []）
		var requiredArray = schema.putArray("required");
		required.forEach(requiredArray::add);

		// 应用额外选项：默认禁止额外属性（additionalProperties: false），可选将所有type值转为大写
		processSchemaOptions(schemaOptions, schema);

		return schema.toPrettyString();
	}

	/**
	 * Generate a JSON Schema for a class type.
	 */
	public static String generateForType(Type type, SchemaOption... schemaOptions) {
		Assert.notNull(type, "type cannot be null");
		ObjectNode schema = generateSchema(typeSchemaGenerator, type);
		if ((type == Void.class) && !schema.has("properties")) {
			schema.putObject("properties");
		}
		processSchemaOptions(schemaOptions, schema);
		return schema.toPrettyString();
	}

	private static void processSchemaOptions(SchemaOption[] schemaOptions, ObjectNode schema) {
		// 未显式允许额外属性时，默认递归补齐"additionalProperties":false
		if (Stream.of(schemaOptions)
			.noneMatch(option -> option == SchemaOption.ALLOW_ADDITIONAL_PROPERTIES_BY_DEFAULT)) {
			forbidAdditionalProperties(schema);
		}
		// 适配要求 JSON Schema type 为大写（如 OBJECT/STRING）的模型接口
		if (Stream.of(schemaOptions).anyMatch(option -> option == SchemaOption.UPPER_CASE_TYPE_VALUES)) {
			convertTypeValuesToUpperCase(schema);
		}
	}

	/**
	 * Determines whether a property is required based on the presence of a series of *
	 * annotations.
	 *
	 * <p>
	 * <ul>
	 * <li>{@code @ToolParam(required = ...)}</li>
	 * <li>{@code @JsonProperty(required = ...)}</li>
	 * <li>{@code @Schema(required = ...)}</li>
	 * <li>{@code @Nullable}</li>
	 * </ul>
	 * <p>
	 *
	 * If none of these annotations are present, the default behavior is to consider the *
	 * property as required.
	 */
	// 按优先级判断参数是否必填；注意此处直接调用parameter.getAnnotation，不做跨注解@AliasFor合并
	private static boolean isMethodParameterRequired(Method method, int index) {
		Parameter parameter = method.getParameters()[index];

		var toolParamAnnotation = parameter.getAnnotation(ToolParam.class);
		if (toolParamAnnotation != null) {
			return toolParamAnnotation.required();
		}

		var propertyAnnotation = parameter.getAnnotation(JsonProperty.class);
		if (propertyAnnotation != null) {
			return propertyAnnotation.required();
		}

		// 注意：@Schema 的 requiredMode 默认值为 AUTO，会被判定为必填且不会继续检查 @Nullable；需显式设为 NOT_REQUIRED 才是可选
		var schemaAnnotation = parameter.getAnnotation(Schema.class);
		if (schemaAnnotation != null) {
			return schemaAnnotation.requiredMode() == Schema.RequiredMode.REQUIRED
					|| schemaAnnotation.requiredMode() == Schema.RequiredMode.AUTO || schemaAnnotation.required();
		}

		// 识别Spring/JSpecify @Nullable、Kotlin可空参数等空安全标记
		Nullness nullness = Nullness.forParameter(parameter);
		if (nullness == Nullness.NULLABLE) {
			return false;
		}

		return PROPERTY_REQUIRED_BY_DEFAULT;
	}

	/**
	 * Determines a property description based on the presence of a series of annotations.
	 *
	 * <p>
	 * <ul>
	 * <li>{@code @ToolParam(description = ...)}</li>
	 * <li>{@code @JsonPropertyDescription(...)}</li>
	 * <li>{@code @Schema(description = ...)}</li>
	 * </ul>
	 * <p>
	 */
	// 按 @ToolParam > @JsonPropertyDescription > @Schema 顺序提取首个非空白描述；同样只读参数直接注解
	private static @Nullable String getMethodParameterDescription(Method method, int index) {
		Parameter parameter = method.getParameters()[index];

		var toolParamAnnotation = parameter.getAnnotation(ToolParam.class);
		if (toolParamAnnotation != null && StringUtils.hasText(toolParamAnnotation.description())) {
			return toolParamAnnotation.description();
		}

		var jacksonAnnotation = parameter.getAnnotation(JsonPropertyDescription.class);
		if (jacksonAnnotation != null && StringUtils.hasText(jacksonAnnotation.value())) {
			return jacksonAnnotation.value();
		}

		var schemaAnnotation = parameter.getAnnotation(Schema.class);
		if (schemaAnnotation != null && StringUtils.hasText(schemaAnnotation.description())) {
			return schemaAnnotation.description();
		}

		return null;
	}

	/**
	 * Recursively adds {@code "additionalProperties": false} to all object schemas (nodes
	 * with a {@code "properties"} key) that do not already define
	 * {@code "additionalProperties"}. The guard preserves {@code Map<K,V>} schemas where
	 * {@code "additionalProperties"} is a type reference rather than a boolean.
	 */
	private static void forbidAdditionalProperties(ObjectNode node) {
		// 仅对含 properties 且尚未声明 additionalProperties 的对象节点补 false，避免覆盖 Map<K, V> 的值类型 Schema
		if (node.has("properties") && !node.has("additionalProperties")) {
			node.put("additionalProperties", false);
		}
		node.properties().forEach(entry -> {
			JsonNode value = entry.getValue();
			if (value.isObject()) {
				forbidAdditionalProperties((ObjectNode) value);
			}
			else if (value.isArray()) {
				value.forEach(element -> {
					if (element.isObject()) {
						forbidAdditionalProperties((ObjectNode) element);
					}
				});
			}
		});
	}

	public static void convertTypeValuesToUpperCase(ObjectNode node) {
		if (node.isObject()) {
			node.properties().forEach(entry -> {
				JsonNode value = entry.getValue();
				if (value.isObject()) {
					convertTypeValuesToUpperCase((ObjectNode) value);
				}
				else if (value.isArray()) {
					value.forEach(element -> {
						if (element.isObject() || element.isArray()) {
							convertTypeValuesToUpperCase((ObjectNode) element);
						}
					});
				}
				else if (value.isString() && entry.getKey().equals("type")) {
					String oldValue = node.get("type").asString();
					node.put("type", oldValue.toUpperCase(Locale.ROOT));
				}
			});
		}
		else if (node.isArray()) {
			node.forEach(element -> {
				if (element.isObject() || element.isArray()) {
					convertTypeValuesToUpperCase((ObjectNode) element);
				}
			});
		}
	}

	/**
	 * Options for generating JSON Schemas.
	 */
	public enum SchemaOption {

		/**
		 * Allow an object to contain additional key/values not defined in the schema.
		 */
		ALLOW_ADDITIONAL_PROPERTIES_BY_DEFAULT,

		/**
		 * Convert all "type" values to upper case.
		 */
		UPPER_CASE_TYPE_VALUES

	}

}
