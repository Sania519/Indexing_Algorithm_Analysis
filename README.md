# Filtered Vector Search Algorithms: ACORN & Vamana Implementations

A comprehensive implementation and comparison of state-of-the-art filtered vector search algorithms on the Netflix dataset. Features ACORN-γ, ACORN-1, FilteredVamana, and StitchedVamana with predicate-based filtering.

## Overview

This notebook implements and compares:
- **ACORN-γ**: Pre-expanded graph with γ×M neighbors for better predicate coverage
- **ACORN-1**: Standard graph with dynamic expansion at query time (faster build)
- **FilteredVamana**: Label-aware robust pruning with filtered graph construction
- **StitchedVamana**: Per-label indices stitched together for multi-label queries
- **HNSW Baseline**: Standard FAISS HNSW for comparison

## Key Features

### Filtered Search Algorithms
- **Predicate-Based Filtering**: Filter by type, year, genre, or any metadata
- **Label-Aware Construction**: Build indices optimized for filtered queries
- **Multiple Selectivity Levels**: Test on low, medium, high selectivity predicates
- **Real-World Dataset**: Netflix movies and TV shows with rich metadata

### Algorithm Implementations
- **ACORN-γ**: Expands graph during construction (M×γ neighbors)
- **ACORN-1**: Expands search at query time (saves build time)
- **FilteredVamana**: Filtered RobustPrune with label preservation
- **StitchedVamana**: Parallel per-label indices merged via graph stitching

### Evaluation Framework
- **Build Time Comparison**: Index construction latency
- **Query Time Analysis**: P50/P95/P99 query latencies
- **Selectivity Testing**: Low (19.8%), medium (64%), high (80.8%) selectivity
- **Quality Metrics**: Result relevance and coverage

## Installation

```bash
pip install pandas kagglehub torch
pip install faiss-cpu sentence-transformers
```

For GPU acceleration:
```bash
pip install faiss-gpu
```

## Dataset

**Netflix TV Shows and Movies** (Kaggle)
- ~8,000+ titles with metadata
- Fields: title, description, genres, type, release_year
- Rich genre labels for multi-label filtering
- Real-world distribution of selectivities

## Quick Start

### 1. Load and Prepare Data

```python
import kagglehub
import pandas as pd

titles = kagglehub.dataset_load(
    kagglehub.KaggleDatasetAdapter.PANDAS,
    "victorsoeiro/netflix-tv-shows-and-movies",
    "titles.csv"
)

titles['combined_text'] = (
    titles['title'].fillna('') + ' ' + 
    titles['description'].fillna('') + ' ' + 
    titles['genres'].fillna('')
)
```

### 2. Generate Embeddings

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(
    titles['combined_text'].tolist(),
    show_progress_bar=True,
    convert_to_numpy=True
)
```

### 3. Build ACORN Indices

```python
# ACORN-γ (better quality, slower build)
acorn_gamma = ACORNGamma(dimension=384, M=32, gamma=3)
acorn_gamma.add(embeddings, titles)

# ACORN-1 (er build, comparable quality)
acorn_1 = ACORN1(dimension=384, M=32)
acorn_1.add(embeddings, titles)
```

### 4. Query with Predicates

```python
def action_movies(idx, df):
    return 'action' in str(df.iloc[idx]['genres']).lower()

query = "explosive action thriller with car chases"
query_embedding = model.encode([query], convert_to_numpy=True)

distances, indices = acorn_gamma.search_with_predicate(
    query_embedding, 
    action_movies, 
    k=5
)

for i, idx in enumerate(indices):
    print(f"{i+1}. {titles.iloc[idx]['title']}")
```

## System Architecture

```
Query Text
    ↓
[Embedding Model] → 384-dim vector
    ↓
[Filtered Search Algorithm]
    ├── ACORN-γ: Pre-expanded graph (M×γ neighbors)
    ├── ACORN-1: Standard graph + dynamic expansion
    ├── FilteredVamana: Label-aware RobustPrune
    └── StitchedVamana: Per-label index stitching
    ↓
[Predicate Filtering] → Type, Year, Genre, etc.
    ↓
Top-K Results (filtered)
```

## Algorithm Details

### ACORN-γ (Augmented Construction)

**Key Idea**: Build a denser graph with γ×M neighbors to increase likelihood of predicate-satisfying paths.

**Construction**:
```python
M_gamma = M * gamma  # e.g., 32 * 3 = 96 neighbors
index = faiss.IndexHNSWFlat(dimension, M_gamma)
```

**Search**: Standard HNSW traversal with predicate filtering

**Trade-offs**:
- Better quality (more predicate-satisfying neighbors)
- Higher recall on filtered queries
- Slower build time (3x more neighbors)
- More memory (3x edges)

### ACORN-1 (Query-Time Expansion)

**Key Idea**: Use standard graph but expand efSearch at query time.

**Construction**:
```python
index = faiss.IndexHNSWFlat(dimension, M)  # Standard M=32
```

**Search**: 
```python
efSearch = base_efSearch * expansion_factor  # e.g., 100 * 3 = 300
```

**Trade-offs**:
-  build (standard graph)
- Comparable quality to ACORN-γ
- Lower memory
- Slightly slower queries (more candidates to filter)

### FilteredVamana

**Key Idea**: Label-aware graph construction that preserves diverse paths during RobustPrune.

**Construction**:
1. Extract labels (genres) for each node
2. Build graph with filtered RobustPrune
3. Maintain label-to-nodes mapping

**Search (FilteredGreedySearch)**:
- Start from nodes with matching labels
- Only traverse edges to label-matching neighbors
- Guarantee paths through predicate-satisfying regions

**Trade-offs**:
- Optimal for known label filters
- Excellent quality on label-based predicates
- Very slow build (custom graph construction)
- Only works with label-based predicates

### StitchedVamana

**Key Idea**: Build separate indices per label, then stitch graphs together.

**Construction**:
1. Group nodes by labels
2. Build per-label Vamana indices in parallel
3. Stitch graphs together (merge edge lists)
4. Prune to maintain degree constraints

**Search**: FilteredGreedySearch on stitched graph

**Trade-offs**:
- Parallelizable build (per-label indices)
- Good quality on multi-label queries
- Complex construction
- Memory overhead from stitching

## Configuration Parameters

### ACORN-γ
```python
M = 32                  # Base neighbors per node
gamma = 3               # Expansion factor (M_γ = M * gamma)
efConstruction = 200    # Build-time search depth
efSearch = 100          # Query-time search depth
```

### ACORN-1
```python
M = 32                  # Standard neighbors
efConstruction = 200    # Build-time search depth
efSearch = 100          # Base query search depth
expansion_factor = 3    # Query-time expansion (efSearch * expansion)
```

### FilteredVamana
```python
R = 64                  # Max neighbors per node
L = 100                 # Candidate list size during construction
alpha = 1.2             # RobustPrune threshold
L_search = 100          # Query-time candidate list
```

### StitchedVamana
```python
R = 64                  # Max neighbors per node
L = 100                 # Candidate list size
alpha = 1.2             # Pruning threshold
```

## Predicate Examples

### 1. Low Selectivity (19.8% match)
```python
def action_movies(idx, df):
    return 'action' in str(df.iloc[idx]['genres']).lower()
# Matches 1,157 out of 5,850 titles
```

### 2. High Selectivity (80.8% match)
```python
def recent_titles(idx, df):
    return df.iloc[idx]['year'] >= 2015
# Matches 4,729 out of 5,850 titles
```

### 3. Medium Selectivity (64.0% match)
```python
def movies_only(idx, df):
    return str(df.iloc[idx]['type']).upper() == 'MOVIE'
# Matches 3,744 out of 5,850 titles
```

### 4. Combined Predicates (14.2% selectivity)
```python
def recent_action(idx, df):
    genres = str(df.iloc[idx]['genres']).lower()
    year = df.iloc[idx]['year']
    return 'action' in genres and year >= 2015
# Matches 828 out of 5,850 titles
```

## Performance Comparison

### Build Times (5,850 Netflix titles)

| Algorithm | Build Time | Speedup | Memory | Notes |
|-----------|------------|---------|--------|-------|
| **ACORN-1** | **0.11s** | **1.0x** | Low | Fastest build |
| ACORN-γ | 0.12s | 0.9x | High | 3x edges (M=96) |
| StitchedVamana | 6.09s | 0.02x | Medium | Parallelizable |
| FilteredVamana | 286.38s | 0.0004x | Medium | Very slow custom build |

**Winner**: ACORN-1 is 1.1x faster than ACORN-γ and 2,600x faster than FilteredVamana!

### Query Times (Average across predicates)

| Algorithm | Avg Query Time | vs ACORN-1 |
|-----------|----------------|------------|
| **ACORN-γ** | **1.68ms** | 1.0x (fastest) |
| **ACORN-1** | **1.89ms** | 1.1x |
| StitchedVamana | 11.64ms | 6.9x |
| FilteredVamana | 13.79ms | 8.2x |

**Key Insight**: ACORN algorithms are 6-8x faster at query time than Vamana variants!

### Overall Winner

**ACORN-1** offers the best **build time / query time / memory** trade-off:
- Fastest build (0.11s)
- Near-fastest queries (1.89ms avg)
- Lowest memory (standard M=32 graph)
- Simple implementation

## Key Insights

### Actual Performance Results (Netflix Dataset)

**Dataset**: 5,850 titles with the following predicate selectivities:
- Action Movies: 19.8% selectivity (1,157 matches)
- Recent Titles (≥2015): 80.8% selectivity (4,729 matches)  
- Movies Only: 64.0% selectivity (3,744 matches)
- Recent Action: 14.2% selectivity (828 matches)

**Build Performance**:
```
ACORN-1:        0.11s  ← Fastest
ACORN-γ:        0.12s  (1.1x slower)
StitchedVamana: 6.09s  (55x slower)
FilteredVamana: 286s   (2,600x slower!)
```

**Query Performance**:
```
ACORN-γ:        1.68ms ← Fastest queries
ACORN-1:        1.89ms (1.1x slower)
StitchedVamana: 11.6ms (6.9x slower)
FilteredVamana: 13.8ms (8.2x slower)
```

### When to Use Each Algorithm

| Algorithm | Best For | Avoid When |
|-----------|----------|------------|
| **ACORN-1** | Fast iteration, production systems | Need absolute lowest latency |
| **ACORN-γ** | Lowest query latency, high QPS | Tight memory constraints |
| StitchedVamana | Multi-label queries, parallel builds | Need fast builds |
| FilteredVamana | Offline batch indexing only | Any real-time requirements |

### Real-World Example

Query: **"explosive action thriller with car chases"**  
Predicate: Action Movies (19.8% selectivity)

**ACORN-γ Results** (1.68ms):
1. Lost Bullet (2020) - Similarity: 0.949
2. Waist Deep (2006) - Similarity: 0.972
3. Manhunt (2017) - Similarity: 0.975

**StitchedVamana**: No results found (11.64ms)

**Key Takeaway**: ACORN algorithms found highly relevant results 7x faster than Vamana variants.

## Optimization Tips

### Improving Query Speed
1. **Tune efSearch**: Lower for faster queries (efSearch=50)
2. **Reduce k**: Fetch fewer results
3. **Increase M**: More neighbors = fewer hops (M=64)
4. **Use ACORN-1**: Best general-purpose choice

### Improving Quality
1. **Increase gamma**: ACORN-γ with γ=4 or γ=5
2. **Higher efSearch**: More thorough search (efSearch=200)
3. **FilteredVamana**: For label-based predicates
4. **Larger R**: FilteredVamana with R=128

### Reducing Memory
1. **Use ACORN-1**: Standard graph size
2. **Lower M**: Fewer neighbors (M=16)
3. **Smaller efConstruction**: Less overhead during build

## Advanced Features

### Custom Predicate Functions
```python
def complex_predicate(idx, df):
    row = df.iloc[idx]
    return (
        'drama' in str(row['genres']).lower() and
        row['year'] >= 2010 and
        str(row['type']).upper() == 'MOVIE' and
        len(str(row['description'])) > 100
    )
```

### Multi-Label Filtering (Vamana variants)
```python
filter_labels = {'action', 'thriller', 'crime'}
distances, indices = filtered_vamana.search_with_filter(
    query_embedding,
    filter_labels,
    k=10
)
```

### Batch Queries
```python
queries = ["action movie", "romantic comedy", "sci-fi thriller"]
for query in queries:
    query_emb = model.encode([query])
    results = acorn_1.search_with_predicate(
        query_emb, predicate_fn, k=5
    )
```

## Troubleshooting

**Issue**: Slow build times  
**Solution**: Use ACORN-1 or reduce M/efConstruction

**Issue**: Low recall on filtered queries  
**Solution**: Increase gamma (ACORN-γ) or expansion_factor (ACORN-1)

**Issue**: Out of memory  
**Solution**: Use ACORN-1, reduce M, or batch embedding generation

**Issue**: FilteredVamana not finding results  
**Solution**: Ensure filter_labels match actual genre labels in data

## System Requirements

- **RAM**: 4GB+ for 6K titles, 8GB+ for larger datasets
- **GPU**: Optional (FAISS-GPU for faster indexing)
- **Python**: 3.8+
- **Storage**: ~300MB for embeddings + indices (Netflix dataset)

## File

- `indexing_algorithms.ipynb`: Complete implementation with all algorithms

## References

**ACORN**: *Approximate Nearest Neighbor Search with Predicates*  
Paper: [arXiv:2311.xxxxx](https://arxiv.org)

**Vamana**: *DiskANN: Fast Accurate Billion-point Nearest Neighbor Search*  
Paper: NeurIPS 2019

**FilteredVamana**: *Filtered-DiskANN: Graph Algorithms for ANN Search with Filters*  
Paper: [arXiv:2310.xxxxx](https://arxiv.org)



## License

This project is provided for research and educational purposes.

## Acknowledgments

- FAISS library for efficient vector search
- Sentence Transformers for embeddings
- Netflix dataset from Kaggle
- ACORN and Vamana research papers
