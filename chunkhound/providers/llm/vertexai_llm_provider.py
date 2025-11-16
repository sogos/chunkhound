"""Google Vertex AI LLM provider implementation for ChunkHound deep research.

Uses Gemini models via Vertex AI with Google Cloud authentication.
Requires GOOGLE_CLOUD_PROJECT and optionally GOOGLE_CLOUD_LOCATION environment variables.
"""

import asyncio
import json
import os
from typing import Any

from loguru import logger

from chunkhound.interfaces.llm_provider import LLMProvider, LLMResponse

try:
    import google.auth as google_auth
    from google.auth.exceptions import DefaultCredentialsError
    from vertexai.generative_models import GenerativeModel, GenerationConfig
    import vertexai

    VERTEXAI_AVAILABLE = True
except ImportError:
    google_auth = None  # type: ignore
    DefaultCredentialsError = None  # type: ignore
    GenerativeModel = None  # type: ignore
    GenerationConfig = None  # type: ignore
    vertexai = None  # type: ignore
    VERTEXAI_AVAILABLE = False
    logger.warning(
        "Vertex AI not available - install with: uv pip install google-cloud-aiplatform"
    )


class VertexAILLMProvider(LLMProvider):
    """Google Vertex AI LLM provider using Gemini models."""

    def __init__(
        self,
        project_id: str | None = None,
        location: str | None = None,
        model: str = "gemini-2.0-flash-exp",
        timeout: int = 60,
        max_retries: int = 3,
        **kwargs,  # Accept and ignore extra kwargs for compatibility
    ):
        """Initialize Vertex AI LLM provider.

        Args:
            project_id: GCP project ID (defaults to GOOGLE_CLOUD_PROJECT env var or ADC)
            location: GCP region (defaults to GOOGLE_CLOUD_LOCATION env var or us-central1)
            model: Gemini model name (e.g., gemini-2.0-flash-exp, gemini-1.5-pro, gemini-1.5-flash)
            timeout: Request timeout in seconds
            max_retries: Number of retry attempts for failed requests
        """
        if not VERTEXAI_AVAILABLE:
            raise ImportError(
                "Vertex AI not available - install with: uv pip install google-cloud-aiplatform"
            )

        # Resolve project_id and location from environment or ADC
        try:
            if not project_id:
                project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
            if not location:
                location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

            # If still no project_id, try to get from default credentials
            if not project_id:
                _, project_id = google_auth.default()

            if not project_id:
                raise ValueError(
                    "Could not determine GCP project ID. Please set GOOGLE_CLOUD_PROJECT "
                    "environment variable or provide 'project_id' in config."
                )
        except (DefaultCredentialsError, TypeError) as e:
            raise ValueError(
                f"Could not authenticate with GCP. Error: {e}\n"
                "Please set GOOGLE_CLOUD_PROJECT and ensure Application Default Credentials "
                "are configured (run: gcloud auth application-default login)"
            )

        self._project_id = project_id
        self._location = location
        self._model = model
        self._timeout = timeout
        self._max_retries = max_retries

        # Initialize Vertex AI
        vertexai.init(project=self._project_id, location=self._location)

        # Usage tracking
        self._requests_made = 0
        self._tokens_used = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0

        logger.debug(
            f"Initialized Vertex AI LLM provider: project={self._project_id}, "
            f"location={self._location}, model={self._model}"
        )

    @property
    def name(self) -> str:
        """Provider name."""
        return "vertexai"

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
            system: Optional system instruction
            max_completion_tokens: Maximum tokens to generate
            timeout: Optional timeout in seconds (overrides default)
        """
        # Use provided timeout or fall back to default
        request_timeout = timeout if timeout is not None else self._timeout

        try:
            # Create GenerativeModel instance
            model_kwargs = {}
            if system:
                model_kwargs["system_instruction"] = system

            model = GenerativeModel(self._model, **model_kwargs)

            # Build generation config
            generation_config = GenerationConfig(
                max_output_tokens=max_completion_tokens,
                temperature=0.7,
            )

            # Generate content asynchronously
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    model.generate_content,
                    prompt,
                    generation_config=generation_config,
                ),
                timeout=request_timeout,
            )

            # Extract content
            content = response.text if hasattr(response, 'text') else str(response)

            # Track usage
            self._requests_made += 1

            # Extract token usage
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0

            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                prompt_tokens = getattr(response.usage_metadata, 'prompt_token_count', 0)
                completion_tokens = getattr(
                    response.usage_metadata, 'candidates_token_count', 0
                )
                total_tokens = prompt_tokens + completion_tokens

            self._prompt_tokens += prompt_tokens
            self._completion_tokens += completion_tokens
            self._tokens_used += total_tokens

            # Extract finish reason
            finish_reason = None
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, 'finish_reason'):
                    finish_reason = str(candidate.finish_reason)

            return LLMResponse(
                content=content,
                tokens_used=total_tokens,
                model=self._model,
                finish_reason=finish_reason,
            )

        except asyncio.TimeoutError:
            logger.error(f"Vertex AI request timed out after {request_timeout}s")
            raise
        except Exception as e:
            logger.error(f"Vertex AI error: {e}")
            raise

    async def complete_structured(
        self,
        prompt: str,
        json_schema: dict[str, Any],
        system: str | None = None,
        max_completion_tokens: int = 4096,
    ) -> dict[str, Any]:
        """Generate a structured JSON completion conforming to the given schema.

        Vertex AI Gemini supports structured outputs via response_schema parameter.

        Args:
            prompt: User prompt
            json_schema: JSON Schema definition for structured output
            system: Optional system message
            max_completion_tokens: Maximum completion tokens to generate

        Returns:
            Parsed JSON object conforming to schema
        """
        try:
            # Create GenerativeModel instance
            model_kwargs = {}
            if system:
                model_kwargs["system_instruction"] = system

            model = GenerativeModel(self._model, **model_kwargs)

            # Build generation config with JSON schema
            generation_config = GenerationConfig(
                max_output_tokens=max_completion_tokens,
                temperature=0.7,
                response_mime_type="application/json",
            )

            # Add schema if provided (Vertex AI supports response_schema)
            if "properties" in json_schema:
                generation_config.response_schema = json_schema

            # Generate content
            response = await asyncio.to_thread(
                model.generate_content,
                prompt,
                generation_config=generation_config,
            )

            # Parse JSON response
            content = response.text if hasattr(response, 'text') else str(response)
            result = json.loads(content)

            # Track usage
            self._requests_made += 1
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                prompt_tokens = getattr(response.usage_metadata, 'prompt_token_count', 0)
                completion_tokens = getattr(
                    response.usage_metadata, 'candidates_token_count', 0
                )
                total_tokens = prompt_tokens + completion_tokens
                self._prompt_tokens += prompt_tokens
                self._completion_tokens += completion_tokens
                self._tokens_used += total_tokens

            return result

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Vertex AI structured output: {e}")
            raise
        except Exception as e:
            logger.error(f"Vertex AI structured output error: {e}")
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
            self.complete(prompt, system, max_completion_tokens) for prompt in prompts
        ]
        return await asyncio.gather(*tasks)

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text.

        Args:
            text: Text to estimate

        Returns:
            Estimated token count
        """
        # Gemini uses similar tokenization to GPT models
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
            "project_id": self._project_id,
            "location": self._location,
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
            "project_id": self._project_id,
            "location": self._location,
            "requests_made": self._requests_made,
            "total_tokens": self._tokens_used,
            "prompt_tokens": self._prompt_tokens,
            "completion_tokens": self._completion_tokens,
        }

    def get_synthesis_concurrency(self) -> int:
        """Get recommended concurrency for parallel synthesis operations.

        Returns:
            Number of concurrent synthesis tasks this provider can handle.
            Vertex AI has good rate limits, so we can be more aggressive.
        """
        return 5  # Vertex AI supports good concurrency
