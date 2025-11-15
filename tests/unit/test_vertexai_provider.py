"""Unit tests for the Vertex AI embedding provider."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from chunkhound.providers.embeddings.vertexai_provider import VertexAIEmbeddingProvider


@pytest.fixture
def mock_vertexai_client():
    with patch("chunkhound.providers.embeddings.vertexai_provider.aiplatform") as mock_aiplatform:
        mock_client = MagicMock()
        mock_aiplatform.gapic.PredictionServiceClient.return_value = mock_client
        yield mock_client

@pytest.fixture
def mock_google_auth():
    with patch("chunkhound.providers.embeddings.vertexai_provider.google_auth") as mock_auth:
        mock_auth.default.return_value = (None, "test-project")
        yield mock_auth

def test_vertexai_provider_initialization(mock_google_auth, mock_vertexai_client):
    """Test that the VertexAI provider initializes correctly."""
    provider = VertexAIEmbeddingProvider(
        project_id="test-project",
        location="us-central1",
        model="textembedding-gecko@003",
    )
    assert provider.name == "vertexai"
    assert provider.model == "textembedding-gecko@003"
    assert provider.dims == 768
    assert provider.project_id == "test-project"
    assert provider.location == "us-central1"

@pytest.mark.asyncio
async def test_vertexai_embed_single(mock_google_auth, mock_vertexai_client):
    """Test embedding a single text with Vertex AI."""
    provider = VertexAIEmbeddingProvider(
        project_id="test-project",
        location="us-central1",
    )

    # Mock prediction with embeddings structure (text-embedding-004 format)
    mock_prediction = MagicMock()
    mock_prediction.items = lambda: [('embeddings', {'values': [0.1, 0.2, 0.3]})]
    mock_vertexai_client.predict.return_value = MagicMock(predictions=[mock_prediction])

    embedding = await provider.embed_single("hello world")

    assert embedding == [0.1, 0.2, 0.3]
    mock_vertexai_client.predict.assert_called_once()

@pytest.mark.asyncio
async def test_vertexai_embed_batch(mock_google_auth, mock_vertexai_client):
    """Test embedding a batch of texts with Vertex AI."""
    provider = VertexAIEmbeddingProvider(
        project_id="test-project",
        location="us-central1",
        batch_size=2,
    )

    # Mock predictions with embeddings structure (text-embedding-004 format)
    mock_prediction1 = MagicMock()
    mock_prediction1.items = lambda: [('embeddings', {'values': [0.1, 0.2, 0.3]})]
    mock_prediction2 = MagicMock()
    mock_prediction2.items = lambda: [('embeddings', {'values': [0.4, 0.5, 0.6]})]
    mock_prediction3 = MagicMock()
    mock_prediction3.items = lambda: [('embeddings', {'values': [0.7, 0.8, 0.9]})]

    mock_vertexai_client.predict.side_effect = [
        MagicMock(predictions=[mock_prediction1, mock_prediction2]),
        MagicMock(predictions=[mock_prediction3]),
    ]

    embeddings = await provider.embed(["text 1", "text 2", "text 3"])

    assert embeddings == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    assert mock_vertexai_client.predict.call_count == 2
