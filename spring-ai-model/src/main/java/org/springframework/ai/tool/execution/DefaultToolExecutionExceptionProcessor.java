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

package org.springframework.ai.tool.execution;

import java.util.Collections;
import java.util.List;

import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;

import org.springframework.util.Assert;

/**
 * Default implementation of {@link ToolExecutionExceptionProcessor}. Can be configured
 * with an allowlist of exceptions that will be unwrapped from the
 * {@link ToolExecutionException} and rethrown as is.
 *
 * @author Thomas Vitale
 * @author Daniel Garnier-Moiroux
 * @author YunKui Lu
 * @since 1.0.0
 */
public class DefaultToolExecutionExceptionProcessor implements ToolExecutionExceptionProcessor {

	private static final Log logger = LogFactory.getLog(DefaultToolExecutionExceptionProcessor.class);
	// 默认值为false，允许普通工具运行时失败转成结果文本，并非吞掉所有异常
	private static final boolean DEFAULT_ALWAYS_THROW = false;

	private final boolean alwaysThrow;

	private final List<Class<? extends RuntimeException>> rethrownExceptions;

	public DefaultToolExecutionExceptionProcessor(boolean alwaysThrow) {
		this(alwaysThrow, Collections.emptyList());
	}

	public DefaultToolExecutionExceptionProcessor(boolean alwaysThrow,
			List<Class<? extends RuntimeException>> rethrownExceptions) {
		this.alwaysThrow = alwaysThrow;
		this.rethrownExceptions = Collections.unmodifiableList(rethrownExceptions);
	}

	@Override
	public String process(ToolExecutionException exception) {
		Assert.notNull(exception, "exception cannot be null");
		Throwable cause = exception.getCause();
		if (cause instanceof RuntimeException runtimeException) {
			if (this.rethrownExceptions.stream().anyMatch(rethrown -> rethrown.isAssignableFrom(cause.getClass()))) {
				// 如果异常类为rethrownExceptions中设置的就直接抛出异常
				throw runtimeException;
			}
		} else {
			// If the cause is not a RuntimeException (e.g., IOException, OutOfMemoryError), rethrow the tool exception.
			// 如果该异常不是RuntimeException异常也直接抛出异常
			throw exception;
		}

		if (this.alwaysThrow) {
			// 再其次如果允许抛出异常才抛出异常
			throw exception;
		}
		// 如果alwaysThrow为false，允许普通工具运行时失败转成结果文本，并非吞掉所有异常
		String message = exception.getMessage();
		if (message == null || message.isBlank()) {
			message = "Exception occurred in tool: " + exception.getToolDefinition().name() + " ("
					+ cause.getClass().getSimpleName() + ")";
		}
		if (logger.isDebugEnabled()) {
			logger.debug("Exception thrown by tool: " + exception.getToolDefinition().name() + ". Message: " + message,
					exception);
		}
		// 返回异常的信息
		return message;
	}

	public static Builder builder() {
		return new Builder();
	}

	public static final class Builder {

		private boolean alwaysThrow = DEFAULT_ALWAYS_THROW;

		private List<Class<? extends RuntimeException>> exceptions = Collections.emptyList();

		/**
		 * Rethrow the {@link ToolExecutionException}
		 * @param alwaysThrow when true, throws; when false, returns the exception message
		 * @return the builder instance
		 */
		public Builder alwaysThrow(boolean alwaysThrow) {
			// 默认值为false，允许普通工具运行时失败转成结果文本，并非吞掉所有异常
			this.alwaysThrow = alwaysThrow;
			return this;
		}

		/**
		 * An allowlist of exceptions thrown by tools, which will be unwrapped and
		 * re-thrown without further processing.
		 * @param exceptions the list of exceptions
		 * @return the builder instance
		 */
		public Builder rethrowExceptions(List<Class<? extends RuntimeException>> exceptions) {
			this.exceptions = exceptions;
			return this;
		}

		public DefaultToolExecutionExceptionProcessor build() {
			return new DefaultToolExecutionExceptionProcessor(this.alwaysThrow, this.exceptions);
		}

	}

}
