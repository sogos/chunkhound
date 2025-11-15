"""Vertex AI embedding provider implementation for ChunkHound."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from loguru import logger

from chunkhound.interfaces.embedding_provider import (
    APIEmbeddingProvider,
    EmbeddingConfig,
    RerankResult,
)

from google.cloud import aiplatform
import google.auth as google_auth
from google.auth.exceptions import DefaultCredentialsError
import google.api_core.exceptions


class VertexAIEmbeddingProvider(APIEmbeddingProvider):
    """Vertex AI embedding provider."""

    def __init__(
        self,
        project_id: str | None = None,
        location: str | None = None,
        model: str = "textembedding-gecko@003",
        batch_size: int = 250,
        timeout: int = 30,
        retry_attempts: int = 3,
        retry_delay: float = 1.0,
    ):
        # No need to check VERTEXAI_AVAILABLE here, as import will fail if not installed

        try:
            if not project_id or not location:
                _, project_id = google_auth.default()
                if not location:
                    # Default to us-central1 if no location is provided
                    location = "us-central1"
        except (DefaultCredentialsError, TypeError):
            raise ValueError(
                "Could not determine project ID. Please provide 'project_id' and 'location' in your config."
            )

        self._project_id = project_id
        self._location = location
        self._model = model
        self._batch_size = batch_size
        self._timeout = timeout
        self._retry_attempts = retry_attempts
        self._retry_delay = retry_delay

        aiplatform.init(project=self._project_id, location=self._location)
        self._client = aiplatform.gapic.PredictionServiceClient()


    @property
    def name(self) -> str:
        return "vertexai"

    @property
    def model(self) -> str:
        return self._model

    @property
    def dims(self) -> int:
        # This might need to be model-dependent
        return 768

    @property
    def distance(self) -> str:
        return "cosine"

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def project_id(self) -> str | None:
        return self._project_id

    @property
    def location(self) -> str | None:
        return self._location

    @property
    def max_tokens(self) -> int | None:
        # Vertex AI models have token limits, but they are not always clearly documented.
        # Returning None to indicate that we don't have a specific limit to enforce.
        return None

    @property
    def config(self) -> EmbeddingConfig:
        return EmbeddingConfig(
            provider=self.name,
            model=self.model,
            dims=self.dims,
            distance=self.distance,
            batch_size=self.batch_size,
            max_tokens=self.max_tokens,
            project_id=self._project_id,
            location=self._location,
            timeout=self._timeout,
            retry_attempts=self._retry_attempts,
            retry_delay=self._retry_delay,
        )

    async def initialize(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass

    async def health_check(self) -> dict[str, Any]:
        status = {
            "provider": self.name,
            "model": self.model,
            "project_id": self._project_id,
            "location": self._location,
            "errors": [],
        }

        try:
            # A simple test to see if we can get embeddings for a short string.
            await self.embed_single("test")
            status["connectivity"] = "ok"
        except Exception as e:
            status["errors"].append(f"API connectivity test failed: {str(e)}")

        return status

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            batch_embeddings = await self._embed_batch(batch)
            all_embeddings.extend(batch_embeddings)
        return all_embeddings

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        endpoint = f"projects/{self._project_id}/locations/{self._location}/publishers/google/models/{self._model}"
        instances = [{"content": text} for text in texts]

        for attempt in range(self._retry_attempts):
            try:
                response = await asyncio.to_thread(
                    self._client.predict,
                    endpoint=endpoint,
                    instances=instances,
                )
                # Extract embeddings from response
                # Vertex AI returns predictions as a list of protobuf messages
                # The structure is: prediction['embeddings']['values'] for text-embedding models
                embeddings = []
                for prediction in response.predictions:
                    # Convert protobuf message to dict if needed
                    if hasattr(prediction, 'items'):
                        # It's a dict-like object (MapComposite)
                        pred_dict = dict(prediction.items())
                    else:
                        pred_dict = dict(prediction)

                    # Try different field names based on the model
                    if 'embeddings' in pred_dict:
                        # text-embedding-004 format
                        emb_data = pred_dict['embeddings']
                        if hasattr(emb_data, 'items'):
                            emb_dict = dict(emb_data.items())
                        else:
                            emb_dict = dict(emb_data)
                        values = emb_dict.get('values', [])
                    elif 'values' in pred_dict:
                        # textembedding-gecko format
                        values = pred_dict['values']
                    else:
                        # Fallback: try to convert directly
                        values = list(prediction)

                    embeddings.append(list(values))
                return embeddings
            except google.api_core.exceptions.GoogleAPICallError as e:
                logger.warning(f"Vertex AI API call failed (attempt {attempt + 1}/{self._retry_attempts}): {e}")
                if attempt < self._retry_attempts - 1:
                    await asyncio.sleep(self._retry_delay * (attempt + 1))
                else:
                    raise
        raise RuntimeError(f"Failed to get embeddings from Vertex AI after {self._retry_attempts} attempts")


    async def embed_single(self, text: str) -> list[float]:
        embeddings = await self.embed([text])
        return embeddings[0] if embeddings else []

    async def embed_streaming(self, texts: list[str]) -> AsyncIterator[list[float]]:
        for text in texts:
            embedding = await self.embed_single(text)
            yield embedding

    def supports_reranking(self) -> bool:
        return False

    async def rerank(
        self, query: str, documents: list[str], top_k: int | None = None
    ) -> list[RerankResult]:
        raise NotImplementedError("Vertex AI provider does not support reranking.")

    def get_supported_distances(self) -> list[str]:
        """Get list of supported distance metrics."""
        return ["cosine"]

    def get_optimal_batch_size(self) -> int:
        """Get optimal batch size for this provider."""
        return self._batch_size

    def get_max_tokens_per_batch(self) -> int:
        """Get maximum tokens per batch for Vertex AI."""
        # Vertex AI text-embedding-004 supports up to 20,000 tokens per request
        # However, the API counts tokens differently than our estimation
        # Empirical testing shows we need to be very conservative
        # Service layer applies 20% safety margin (multiplies by 0.8)
        # We return 8000 so service calculates: 8000 * 0.8 = 6400 tokens per batch
        # With our conservative token estimation (1.2 chars/token), this should be safe
        return 8000

    def get_max_documents_per_batch(self) -> int:
        """Get maximum documents per batch for Vertex AI."""
        return self._batch_size

    def get_recommended_concurrency(self) -> int:
        """Get recommended number of concurrent batches for Vertex AI."""
        # Vertex AI has good concurrency support, similar to OpenAI
        return 5
