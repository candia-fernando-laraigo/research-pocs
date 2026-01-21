from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..services.bertopic_service import cluster_texts

router = APIRouter()


class ClusterRequest(BaseModel):
    texts: list[str]
    min_cluster_size: int | None = None
    min_samples: int | None = None
    n_neighbors: int | None = None
    n_components: int | None = None
    top_n_terms: int | None = None


@router.post("/cluster")
async def cluster(request: ClusterRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="`texts` list is empty")

    try:
        result = cluster_texts(
            texts=request.texts,
            min_cluster_size=request.min_cluster_size,
            min_samples=request.min_samples,
            n_neighbors=request.n_neighbors,
            n_components=request.n_components,
            top_n_terms=request.top_n_terms,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
