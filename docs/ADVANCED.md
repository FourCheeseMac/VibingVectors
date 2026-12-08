# Advanced: the shape of the data (UMAP · HDBSCAN · Leiden · centroids)

[LEARN.md](LEARN.md) is about *search*: you bring a question, the database
finds the nearest vectors. This guide flips it around. With **no question at
all**, what groups exist among 30,000 recalls? Which defects keep coming back?
Where does a new question fit in the overall picture?

That is **unsupervised learning**: finding structure without anyone labelling
the answers. The pipeline is the one a data scientist would reach for today:

```
 one vector        kNN graph          UMAP               HDBSCAN  ─┐
 per recall  ──▶  (who is near  ──▶  (squash to   ──▶              ├─▶ centroids ─▶ names (c-TF-IDF)
 (384-D)           whom?)             2-D and 10-D)     Leiden   ─┘                ─▶ compare / route queries
```

Everything is in [`vibingvectors/clusters.py`](../vibingvectors/clusters.py)
(≈450 lines, one function per box), drawn by the **Clusters** tab in the UI.
Numbers below are real, from the full dataset.

```powershell
.venv\Scripts\python -m vibingvectors analyze
```
```powershell
.venv\Scripts\python -m vibingvectors serve
```

`analyze` takes about **40 seconds** (plus ~10 s the first time while UMAP's
`numba` code compiles). Then open the **8 Clusters** tab. (Or press *Build the
map* in that tab.)

| step | time | result |
|---|---:|---|
| points | 0.2 s | 60,126 chunks → **30,522 recall vectors** |
| kNN graph | 3.6 s | 30 neighbours each, exact |
| UMAP → 2-D | 12.9 s | the map you look at |
| UMAP → 10-D | 12.9 s | the space HDBSCAN clusters in |
| HDBSCAN | 4.1 s | **162 clusters**, 25% of recalls = noise |
| Leiden | 5.1 s | **47 communities**, modularity 0.81 |
| centroids + names | 1.9 s | one average vector + label per cluster |

---

## A1. One point per recall

The database stores *chunks* (a recall has a "problem" chunk and a "remedy"
chunk, sometimes several). To group *recalls* we need one vector each:

```python
v = mean(vectors of the recall's problem chunks)   # fall back to all chunks for old NOTES-only recalls
v = v / |v|                                        # back onto the unit sphere
```

Why the problem chunks? We want to group by *what went wrong*. The remedy text
("dealers will replace the part free of charge") is boilerplate that would pull
unrelated recalls together.

**Code:** `recall_points()`

---

## A2. The kNN graph: the backbone of everything

For every recall, find its *k* = 30 most similar recalls. Draw an edge to each.
That's a **k-nearest-neighbour graph**: 30,522 nodes, ~915,000 edges.

This graph is the one piece of data both UMAP and Leiden actually work from.
Neither of them looks at the 384 numbers directly. They only ask "who is next
to whom, and how close?"

We compute it **exactly**: in blocks of 1,024 rows, one matrix multiply gives
1,024 × 30,522 cosine similarities, and `argpartition` picks the top 30 without
sorting all 30,522. That's ~1 billion dot products, 3.6 s. The median
similarity to the 30th neighbour is 0.684: most recalls have plenty of close
relatives.

**Connection to LEARN.md:** at 30 *million* points you can't do this exactly. You
would build the graph with an approximate index: the **HNSW** from chapter 5,
or NN-descent, which is what UMAP uses internally when you don't hand it a
graph. "Find the 30 nearest neighbours of every point" is just 30,522 vector
searches in a row.

**Code:** `knn_graph()`

---

## A3. UMAP: a map that keeps neighbours together

You can't look at 384 dimensions. UMAP (*Uniform Manifold Approximation and
Projection*) makes a low-dimensional picture where **points that were
neighbours stay neighbours**.

It works in two moves:

1. **Make the graph fuzzy.** Turn each recall's 30 neighbour distances into
   edge weights between 0 and 1 ("how sure are we these two belong together?").
   The scale is set *per point*, so a recall in a sparse region and one in a
   dense region both end up with about the same total edge weight. A one-off
   defect still has "friends", just farther away. Two one-way edges become one
   two-way edge: `w = a + b − a·b`.
2. **Lay it out.** Scatter the points in 2-D, then repeatedly pull neighbours
   together along their edges and push random non-neighbours apart, until the
   2-D neighbour graph resembles the fuzzy one.

We run it **twice** from the same kNN graph:

| run | dims | neighbours | `min_dist` | used for |
|---|---:|---:|---:|---|
| map | 2 | 15 | 0.35 | your eyes (the Clusters tab) |
| clustering | 10 | 30 | 0.0 | HDBSCAN |

* **Why not cluster in 384-D directly?** In very high dimensions, distances bunch
  up: everything is roughly equally far from everything. That makes "dense"
  versus "sparse" hard to tell apart, and density is exactly what HDBSCAN
  needs. UMAP keeps local neighbourhoods and makes the contrast between crowds
  and gaps much sharper.
* **Why not cluster on the 2-D map?** Squashing to 2-D tears and overlaps
  things. 10-D keeps far more of the structure, and nobody needs to look at it.
* **`min_dist`** only controls how tightly points may pack. 0.0 is best for
  clustering (tight clumps); 0.35 spreads the map out so you can see inside the
  clumps.

**How to read the map (important):**

* Nearby dots = similar recalls. ✔
* Distances *between* far-apart islands mean little. The helmet island sits off
  on its own because nothing is similar to helmets, not because it is
  "maximally different" from fuel tanks. ✘
* Island *size* on screen is not the number of recalls. Use the counts in the list. ✘

The small maps in the Search and Inside-HNSW tabs use **PCA**, which keeps
the 2 directions with the most variance. It's simple and linear, and fine for
a handful of points. On all 30k recalls, though, those 2 directions hold only
**8.6%** of the variance, and HDBSCAN's clusters overlap badly in PCA's 2-D
(silhouette **−0.43**) but separate in UMAP's (**+0.25**). (Silhouette
measures how much closer points are to their own cluster than to the next
one: −1 to +1.)

**Code:** `run_umap()`

---

## A4. HDBSCAN: find the crowds, admit the loners

Remember **k-means** from IVF (LEARN.md 5a)? It needs you to pick *k* up front,
it assumes clusters are round blobs, and it forces *every* point into a
cluster. That's fine for an index, but bad for discovery. **HDBSCAN** fixes all
three.

Think of the 10-D map as a landscape where dense regions are high ground, and
imagine the sea level slowly rising:

1. **Measure density.** A point's *core distance* is the distance to its
   10th-nearest neighbour (`min_samples = 10`): small means it lives somewhere
   crowded. The distance between two points is then stretched to at least both
   of their core distances (the *mutual reachability distance*), so loners
   can't link crowds together.
2. **Build the hierarchy.** At low sea level, everything is one continent. As the
   water rises, it splits into islands, and single points sink as **noise**.
   Recording every split gives a tree.
3. **Pick the islands.** Ignore anything smaller than `min_cluster_size = 40`.
   Among the rest, keep the islands that survive longest as the water rises
   (*excess of mass*). You never say how many clusters you want.

Result: **162 clusters**, and **25% of recalls are noise**. Noise doesn't mean
"bad data". It means one-off defects that don't belong to any recurring
pattern. Each point also gets a **membership strength** (0–1), which is how
firmly it sits in its cluster rather than on the shoreline.

**Try:** the *HDBSCAN membership ≥* slider. At 0.8, only the solid core of each
cluster remains. Then untick *show noise* and see how much of the map was
"loners".

**Knobs:** `min_cluster_size` (bigger = fewer, broader clusters) and
`min_samples` (bigger = more conservative, more noise). Rebuild with
`min_cluster_size` 150 from the tab and watch the 162 clusters merge.

**Code:** `run_hdbscan()`

---

## A5. Leiden: communities in the friendship graph

A completely different approach, with no geometry at all. Take UMAP's fuzzy
graph from step A3 (each edge = "these two are probably neighbours", with a
weight) and look for **communities**: groups with many more edges inside them
than between them, like friend groups in a social network.

The score being maximised is **modularity**:

```
Q = (edges inside communities) − (edges you'd expect inside them if edges were placed at random)
```

with a **resolution** knob γ that scales the "expected" part: higher γ means
smaller, more numerous communities.

Leiden finds a good partition in three repeating moves:

1. **Local moving:** move single nodes to whichever neighbouring community most
   improves Q.
2. **Refinement:** split each community into well-connected sub-pieces. This is
   what Leiden adds over the older **Louvain** algorithm, and it guarantees no
   community is secretly two disconnected groups glued together.
3. **Aggregation:** collapse each community into one node and repeat on the
   smaller graph.

Result: **47 communities**, modularity **0.81** (anything above ~0.3 is
meaningful; 0.81 is a very clean split). Unlike HDBSCAN, Leiden puts every
recall somewhere: there is no "noise".

**What you'll notice:** Leiden thinks bigger. Its largest community, "fuel ·
tank · fire" (2,147 recalls), contains the HDBSCAN clusters "battery ·
electrical · cable", "gas · furnace · burner" (RV furnaces), "fuel · tank ·
leakage" and "blower · resistor · heater". Leiden has found **"things that can
start a fire"** as one theme, while HDBSCAN splits it into specific defects.
Neither is wrong; they answer at different zoom levels.

**Code:** `run_leiden()`

---

## A6. Centroids: one vector that stands for the whole cluster

A cluster's **centroid** is the average of its members' vectors, scaled back to
length 1:

```python
mean     = X[members].mean(axis=0)
cohesion = |mean|          # free bonus: 1.0 = all members identical, ~0 = all over the place
centroid = mean / cohesion
```

The length of an average of unit vectors measures how much they agree. That
**cohesion** score comes for free. The tightest cluster is "glass · sunroof ·
bond" (98 recalls, cohesion **0.95**): one supplier's defect, filed almost
word-for-word for many vehicles. The loosest is Leiden's broad "fuel · tank ·
fire" (0.66).

The centroid itself is usually *not* a real recall. The real recall closest to
it is the **medoid**, the best single "typical example" (★ in the tab).

What centroids are good for:

* **Routing new items** (A9): compare a new vector with 162 centroids instead
  of 30,522 recalls. That's the exact trick **IVF** uses (LEARN.md 5a) to pick
  which lists to scan. IVF gets its centroids from k-means; here they come
  from density (HDBSCAN) or graph communities (Leiden).
* **Labelling:** hand the medoid and examples to an LLM and ask it to name the
  cluster (exercise 3).
* **Monitoring:** recompute next month. A centroid that moves, or a new dense
  island, is a new emerging defect pattern.

**Code:** `describe_clusters()`

---

## A7. Naming clusters: c-TF-IDF, and a lesson about bias

To name a cluster, pretend the whole cluster is **one big document** and ask
which words (and two-word phrases) are frequent in it but rare across the
other clusters:

```
score(term, cluster) = tf(term in cluster) × log(1 + average words per cluster / term's total count)
```

That's **class-based TF-IDF** (the idea BERTopic made popular), a cousin of the
BM25 from LEARN.md chapter 8.

**The first run named the biggest clusters "ford · motor company · lincoln",
"forest · river · inc" and "hyundai · kia".** Why? Since about 2010, recall
text starts with *"Ford Motor Company (Ford) is recalling certain…"*. The
embedding faithfully encodes that sentence, so recalls partly cluster by **who
wrote them**, not only by what broke.

We kept the vectors as they are (the map should show what the database really
"sees") but keep **brand and model words** out of the names. A word counts as a
brand if, in at least half the recalls that mention it, it's also part of that
recall's make, model or manufacturer. That catches "ford" and "silverado" but
keeps "trailer", which appears all over non-trailer-brand recalls. That's 692
words in all. The top makes still show in each cluster's detail panel, so the
effect stays visible.

**Why this matters for RAG:** the same bias is in your search results. Ask a
question phrased like a Ford recall and Ford recalls get a small boost. If that
mattered, you'd strip the boilerplate sentence *before embedding* during
ingest. Clustering is often how you discover problems like this.

**Code:** `ctfidf()`, `brand_words()`

---

## A8. Are the clusters any good?

There's no answer key in unsupervised learning, so you look for evidence from
several directions:

| measure | value | reading |
|---|---:|---|
| NMI, HDBSCAN vs Leiden | **0.84** | Two unrelated algorithms (density vs graph) largely agree, so the structure is in the data, not in one method. |
| ARI, HDBSCAN vs Leiden | 0.52 | Lower because HDBSCAN cuts ~3.5× finer: pairs together in Leiden are often split in HDBSCAN. |
| Leiden modularity | 0.81 | Very clean communities. |
| HDBSCAN noise | 25% | A quarter of recalls are one-offs. |
| NMI vs NHTSA component labels | 0.40 (HDBSCAN), 0.32 (Leiden) | Clusters partly follow the human taxonomy, but also split by vehicle type (motorcycles, trailers, school buses), by era and by writing style. |

* **NMI** (normalised mutual information): "if I know a point's group under A,
  how much do I know about its group under B?" 0 = nothing, 1 = everything.
* **ARI** (adjusted Rand index): over all *pairs* of points, how often do A and
  B agree on "together" vs "apart", corrected for luck.

**Also look:** pick a cluster and read its five closest recalls. Do they belong
together? That human check is the one that counts.

**Code:** `compare()`

---

## A9. Where does a new question land?

Type *"steering wheel came off while driving"* into the tab's box and press
**Locate**:

1. It is embedded with the same MiniLM model.
2. It is compared with **every centroid**. The nearest is "steering · shaft ·
   gear" (similarity 0.494), then "power steering · assist · hose" (0.421). That's
   its cluster, found in ~6 ms.
3. **Check:** 8 of its 10 nearest recalls really are in that cluster.
4. The star is drawn at the similarity-weighted average position of those 10
   nearest recalls (the lines), and the 300 most similar recalls stay lit.

Why not ask UMAP to place it? UMAP *can* transform new points, but only if it
built its own neighbour index. We handed it our own exact graph, so we use the
simple, honest trick above.

**Code:** `ClusterMap.locate()`

---

## A10. Things to try in the Clusters tab

1. Switch **HDBSCAN ↔ Leiden**. Select Leiden's "lift · wheelchair · platform"
   and look at "≈ in hdbscan" to see which finer clusters it contains.
2. **Colour by Year**. The "driver · bag · inflator" cluster glows yellow (2015+):
   that's the Takata airbag crisis. Pre-1980 recalls crowd into a smaller area (their spread is ~30% smaller
   than the whole map's): early recalls were short ALL-CAPS notes, written very differently from modern filings.
3. **Colour by NHTSA component.** Where do the human labels and the colours of the
   clusters disagree? Those are recalls whose text and official category don't match.
4. Filter **make = HARLEY-DAVIDSON**, then **make = BLUE BIRD**. Brands live in
   just a few regions of the map (Harley-Davidson's spread is about a third of the whole map's).
5. Tick **only "do not drive"**. Which clusters do the most dangerous recalls
   fall in?
6. **Rebuild** with Leiden resolution 3.0 and then 0.3. Same graph, different
   zoom level.

---

## Glossary (advanced)

* **Unsupervised learning**: finding structure without labelled answers.
* **kNN graph**: each point linked to its *k* nearest neighbours.
* **UMAP / `n_neighbors` / `min_dist`**: neighbour-preserving map / how local it
  looks / how tightly points may pack.
* **Fuzzy graph**: the kNN graph with "how sure" weights in 0..1.
* **HDBSCAN / core distance / noise**: density clustering / distance to your
  `min_samples`-th neighbour / points in no dense region.
* **Leiden / modularity / resolution**: graph community detection / its quality
  score / its zoom knob.
* **Centroid / medoid / cohesion**: mean vector / real member nearest the mean /
  length of the mean of unit vectors.
* **c-TF-IDF**: TF-IDF with whole clusters as documents.
* **NMI / ARI**: agreement between two groupings.

## Exercises

1. **Strip the boilerplate.** In `nhtsa.chunk_recall`, drop the sentence
   "*X is recalling certain…*" before embedding, re-ingest, re-analyze. Do the
   brand clusters dissolve? Does NMI vs NHTSA components go up?
2. **Use our own HNSW** to build the kNN graph instead of `knn_graph()`'s exact
   matrix multiply (you'll need an index over recall vectors, not chunks).
   How much does the approximate graph change the clusters?
3. **Name clusters with Claude.** Send each cluster's medoid, five examples and
   c-TF-IDF terms, and ask for a 3-word name and a one-line description.
   Compare with the c-TF-IDF names.
4. **Stability.** Run `analyze --seed 1`, `--seed 2`, `--seed 3` and compute NMI
   between the runs. Which clusters always come back?
5. **Cluster-aware RAG.** In `rag.py`, after retrieval, add one result from the
   question's nearest cluster that the top-k missed. Does it help questions that
   are vague?
