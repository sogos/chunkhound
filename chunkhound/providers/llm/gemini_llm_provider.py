"""Google Gemini LLM provider implementation for ChunkHound deep research."""

import asyncio
import json
from typing import Any

from loguru import logger

from chunkhound.interfaces.llm_provider import LLMProvider, LLMResponse

try:
    from google import genai
    from google.genai import types

    GEMINI_AVAILABLE = True
except ImportError:
    genai = None  # type: ignore
    types = None  # type: ignore
    GEMINI_AVAILABLE = False
    logger.warning("Google GenAI not available - install with: uv pip install google-genai[aiohttp]")


class GeminiLLMProvider(LLMProvider):
    """Google Gemini LLM provider using Gemini models."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.0-flash-exp",
        timeout: int = 60,
        max_retries: int = 3,
    ):
        """Initialize Gemini LLM provider.

        Args:
            api_key: Gemini API key (defaults to GEMINI_API_KEY or GOOGLE_API_KEY env var)
            model: Model name to use (e.g., gemini-2.0-flash-exp, gemini-1.5-pro, gemini-1.5-flash)
            timeout: Request timeout in seconds
            max_retries: Number of retry attempts for failed requests
        """
        if not GEMINI_AVAILABLE:
            raise ImportError(
                "Google GenAI not available - install with: uv pip install google-genai[aiohttp]"
            )

        self._model = model
        self._timeout = timeout
        self._max_retries = max_retries

        # Initialize client
        client_kwargs: dict[str, Any] = {}
        if api_key:
            client_kwargs["api_key"] = api_key

        self._client = genai.Client(**client_kwargs)

        # Usage tracking
        self._requests_made = 0
        self._tokens_used = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0

    @property
    def name(self) -> str:
        """Provider name."""
        return "gemini"

    @property
    def model(self) -> str:
        """Model name."""
        return self._model

    async def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_completion_tokens: int = 4096,
        timeout: int | None = None,
    ) -> LLMResponse:
        """Generate a completion for the given prompt.

        Args:
            prompt: The user prompt
            system: Optional system prompt
            max_completion_tokens: Maximum tokens to generate
            timeout: Optional timeout in seconds (overrides default)
        """
        # Use provided timeout or fall back to default
        request_timeout = timeout if timeout is not None else self._timeout

        try:
            # Build configuration
            config_kwargs: dict[str, Any] = {
                "max_output_tokens": max_completion_tokens,
                "temperature": 0.7,
            }

            # Add system instruction if provided
            if system:
                config_kwargs["system_instruction"] = system

            config = types.GenerateContentConfig(**config_kwargs)

            # Generate content asynchronously
            response = await asyncio.wait_for(
                self._client.aio.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=config,
                ),
                timeout=request_timeout,
            )

            # Extract content
            content = response.text if hasattr(response, 'text') else str(response)

            # Track usage
            self._requests_made += 1

            # Extract token usage from metadata
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0

            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                prompt_tokens = getattr(response.usage_metadata, 'prompt_token_count', 0)
                completion_tokens = getattr(response.usage_metadata, 'candidates_token_count', 0)
                total_tokens = prompt_tokens + completion_tokens

            self._prompt_tokens += prompt_tokens
            self._completion_tokens += completion_tokens
            self._tokens_used += total_tokens

            # Extract finish reason
            finish_reason = None
            if hasattr(response, 'candidates') and response.candidates:
                finish_reason = str(response.candidates[0].finish_reason) if hasattr(response.candidates[0], 'finish_reason') else None

            return LLMResponse(
                content=content,
                tokens_used=total_tokens,
                model=self._model,
                finish_reason=finish_reason,
            )

        except asyncio.TimeoutError:
            logger.error(f"Gemini API request timed out after {request_timeout}s")
            raise
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            raise

    async def complete_structured(
        self,
        prompt: str,
        json_schema: dict[str, Any],
        system: str | None = None,
        max_completion_tokens: int = 4096,
    ) -> dict[str, Any]:
        """Generate a structured JSON completion conforming to the given schema.

        Gemini supports structured outputs via response_schema parameter.

        Args:
            prompt: User prompt
            json_schema: JSON Schema definition for structured output
            system: Optional system message
            max_completion_tokens: Maximum completion tokens to generate

        Returns:
            Parsed JSON object conforming to schema
        """
        try:
            # Build configuration with schema
            config_kwargs: dict[str, Any] = {
                "max_output_tokens": max_completion_tokens,
                "temperature": 0.7,
                "response_mime_type": "application/json",
            }

            # Add system instruction if provided
            if system:
                config_kwargs["system_instruction"] = system

            # Convert JSON schema to Gemini schema format
            # Gemini uses a simplified schema format
            if "properties" in json_schema:
                config_kwargs["response_schema"] = json_schema

            config = types.GenerateContentConfig(**config_kwargs)

            # Generate content
            response = await asyncio.wait_for(
                self._client.aio.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=config,
                ),
                timeout=self._timeout,
            )

            # Parse JSON response
            content = response.text if hasattr(response, 'text') else str(response)
            result = json.loads(content)

            # Track usage
            self._requests_made += 1
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                prompt_tokens = getattr(response.usage_metadata, 'prompt_token_count', 0)
                completion_tokens = getattr(response.usage_metadata, 'candidates_token_count', 0)
                total_tokens = prompt_tokens + completion_tokens
                self._prompt_tokens += prompt_tokens
                self._completion_tokens += completion_tokens
                self._tokens_used += total_tokens

            return result

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Gemini structured output: {e}")
            raise
        except Exception as e:
            logger.error(f"Gemini structured output error: {e}")
            raise

    async def batch_complete(
        self,
        prompts: list[str],
        system: str | None = None,
        max_completion_tokens: int = 4096,
    ) -> list[LLMResponse]:
        """Generate completions for multiple prompts concurrently.

        Args:
            prompts: List of user prompts
            system: Optional system message (same for all)
            max_completion_tokens: Maximum completion tokens to generate per completion

        Returns:
            List of LLMResponse objects
        """
        # Execute completions concurrently
        tasks = [
            self.complete(prompt, system, max_completion_tokens)
            for prompt in prompts
        ]
        return await asyncio.gather(*tasks)

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text.

        Args:
            text: Text to estimate

        Returns:
            Estimated token count
        """
        # Gemini uses a similar tokenization to GPT models
        # Rough estimate: ~0.75 tokens per character for English text
        return int(len(text) * 0.75)

    async def health_check(self) -> dict[str, Any]:
        """Perform health check.

        Returns:
            Health status dictionary
        """
        status = {
            "provider": self.name,
            "model": self.model,
            "errors": [],
        }

        try:
            # Test with a simple completion
            await self.complete("Hello", max_completion_tokens=10)
            status["connectivity"] = "ok"
        except Exception as e:
            status["errors"].append(f"API connectivity test failed: {str(e)}")
            status["connectivity"] = "failed"

        return status

    def get_usage_stats(self) -> dict[str, Any]:
        """Get usage statistics.

        Returns:
            Usage stats dictionary
        """
        return {
            "provider": self.name,
            "model": self.model,
            "requests_made": self._requests_made,
            "total_tokens": self._tokens_used,
            "prompt_tokens": self._prompt_tokens,
            "completion_tokens": self._completion_tokens,
        }

    def get_synthesis_concurrency(self) -> int:
        """Get recommended concurrency for parallel synthesis operations.

        Returns:
            Number of concurrent synthesis tasks this provider can handle.
            Gemini has good rate limits, so we can be more aggressive.
        """
        return 5  # Gemini supports good concurrency
