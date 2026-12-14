# Guide: embedding NAICS codes, flat and hierarchical

What the two scripts in this repo do, how to tell whether their output is any good, and how to use it in a statistical model. You need some statistics; you don't need any machine learning. Technical terms are explained where they first come up, and all of them are collected in the glossary at the end (section 10). Section 9 walks through the code itself.

**Summary.** There are two ways here of turning the 2,125 codes of NAICS 2022 into vectors for statistical models. The flat version embeds each code's description with an open embedding model (Google's EmbeddingGemma 2 by default). The hierarchical version adds the titles of a code's ancestors to its text, fine-tunes the model (continues its training on examples of our own) on pairs of codes so that similarity follows the NAICS tree, and blends each vector with its parent's (adds half of the parent's already-blended vector to the code's own, then rescales to length 1). The numbers that follow are for the `gemma` model. Take a six-digit code with, say, three siblings (codes with the same 5-digit parent) and look at its three nearest neighbours, the three other six-digit codes whose vectors are most similar to it. Averaged over all six-digit codes that have siblings, 99.6% of those neighbours are siblings under the hierarchical version, against 48% under flat. The hierarchical similarities for codes in different sectors keep a rank correlation of 0.77 with flat's, so most of the meaning survives. Both versions give a similarity matrix that is a valid covariance matrix and can be used directly as the prior covariance of industry effects.

## 0. The big picture

**The goal.** We want to describe every NAICS industry with numbers, chosen so that *similar industries get similar numbers*. A statistical model can then let related industries share information. For example, an estimate for a small industry with little data can borrow strength from industries that resemble it.

**The tool.** An *embedding model* is a program (a neural network) that reads a piece of text and returns a list of numbers. It learned from a very large amount of text which words and phrases mean similar things. We give it each industry's description and get back one list of numbers per industry.

**Two versions.**
- **Flat:** the model sees only each industry's own text. Two industries end up close if their *descriptions* say similar things.
- **Hierarchical:** the model is also told where each industry sits in the NAICS tree, and trained so that industries sharing a parent end up close. Two industries end up close if they are *classified* together, and to a lesser degree if their descriptions are similar.

**What you get, for each version:**
- a table of similarities between every pair of industries, which can go straight into a model as a covariance matrix;
- a short set of summary numbers per industry (principal components), usable as ordinary predictors;
- a report comparing the versions.

**The NAICS tree, in this guide's terms.** Every code except a sector has a **parent**, the code one level up. 311111 Dog and Cat Food Manufacturing sits under 31111, which sits under 3111, then 311, then the sector 31-33 Manufacturing. Codes with the same parent are **siblings**. Codes whose parents are siblings are **cousins**. A code's **depth** is its level: sector 1, subsector (3-digit) 2, industry group (4-digit) 3, NAICS industry (5-digit) 4, national industry (6-digit) 5. The **lowest common ancestor** of two codes is the deepest code above both of them. For two siblings it's their shared parent. Two codes in different sectors have no common code above them, so we place an imaginary **root**, at depth 0, above all the sectors.

**What runs where.** The arithmetic runs on a **GPU** (graphics card), which has its own memory, called **VRAM**: 12 GB on the RTX 4070 these results come from, 96 GB on the Blackwell card at work. Everything must fit in that memory, which is why some settings below exist.

**Which model.** The scripts can use any of five open models. Each is a **preset**, a named bundle of settings in `config.py`:
- three small ones that fit a 12 GB card: `gemma` (Google's EmbeddingGemma 2), `granite` (IBM) and `harrier` (Microsoft's 270-million-parameter model; in machine learning a parameter is one of the model's internal adjustable numbers, its weights, not a statistical parameter of interest). All three were run here and their results are kept side by side. None is a clear winner: by the decision rule in section 5, `gemma` is ahead of `granite` on R-precision but behind it on semantic retention (both measures are explained in section 5). `gemma` is the one the scripts pick automatically on a 12 GB card and the one this guide's examples use, so the results here are `gemma`'s unless a section says otherwise;
- two large ones, `nemotron` (NVIDIA) and `harrier27b` (Microsoft), which need a big card such as the Blackwell (section 8).

Unless told otherwise, the scripts pick a preset that fits the GPU they find, trying the large ones first; on the 4070 that is `gemma`. `uv run python src/presets.py` lists the presets and shows which one would be picked (`uv run` runs a command inside the project's own Python environment, with the right package versions).

**Using this guide with the course.** The `course/` folder holds a short hands-on course, five lessons of about 30 minutes, written as an Obsidian vault (plain Markdown files you can also read in any editor). Start with `00 Start here.md`, which checks your setup. The lessons follow this guide: lesson 1 goes with section 1, lesson 2 with sections 2 and 3, lesson 3 with section 4 (layers 1 and 3) and the tree metrics of section 5, lesson 4 with section 4 (layer 2), and lesson 5 with section 7. Read the section, then do the lesson.

## 1. What an embedding is

**A list of numbers.** An embedding model reads a text and returns a list of numbers of fixed length, called a **vector**. EmbeddingGemma 2 returns 768 numbers for any text, whether it's two words or two pages. Other models return other lengths (section 7, "How many components").

**A location.** A point on a map has 2 coordinates. An embedding is a point with 768 coordinates. Nobody can picture that, but the arithmetic is the same as on a map. The model was trained on hundreds of millions of pairs of related texts (a question and its answer, a title and its article) until texts meaning similar things landed at nearby points. "Custom computer programming services" and "software development for clients" end up close together though they share almost no words. A single coordinate means nothing on its own; coordinate 517 isn't "computer-ness". Only positions relative to each other matter.

**Cosine similarity.** Draw an arrow from the origin to each point. Arrows pointing nearly the same way mean similar texts. The **cosine** of the angle between two arrows measures this: 1 is the same direction, 0 is a right angle, -1 is opposite. For NAICS codes, no pair scores below 0.51 in the flat version, and none below 0.31 in the hierarchical one. So read cosines as a ranking (0.85 is more alike than 0.75), not as "0 means unrelated"; section 7, "The shared floor", says what this floor means for a covariance matrix. They aren't probabilities, and values from different models can't be compared.

**Normalizing.** Every vector is rescaled to length 1 (**L2-normalized**). That keeps the arrow's direction, which carries the meaning, and drops its length. It also makes cosine similarity easy to compute: for length-1 vectors it equals the **dot product**, which is to multiply the two lists number by number and add up.

**The similarity matrix.** Stack the 2,125 vectors as the rows of a table `V` (2,125 rows, 768 columns). Then `K = V Vᵀ` is a 2,125 × 2,125 table whose entry (i, j) is the cosine similarity of industries i and j. Its diagonal is 1, because every vector has length 1, and every off-diagonal entry sits above the floor just mentioned.

**A worked example.** Take three codes and pretend the model returns only 3 numbers per text. Their length-1 vectors are the rows of `V`:

```
      | 0.6  0.8  0.0 |
V  =  | 0.8  0.6  0.0 |
      | 0.0  0.6  0.8 |
```

Each row has length 1 (0.6² + 0.8² = 1). Multiplying `V` by its transpose gives

```
            | 1.00  0.96  0.48 |
K = V Vᵀ =  | 0.96  1.00  0.36 |
            | 0.48  0.36  1.00 |
```

Read the cosines off it: codes 1 and 2 point almost the same way (0.96, from 0.6·0.8 + 0.8·0.6 + 0·0), code 3 is closer to code 1 (0.48) than to code 2 (0.36), and the diagonal is 1. The real `K` is the same calculation with 2,125 rows and 768 columns.

**Why `K` works as a covariance matrix.** A table built this way is a **Gram matrix**, and Gram matrices are always **positive semidefinite** (PSD), the property any covariance matrix must have: no eigenvalue is negative. The reason is one line. For any vector `x`, `xᵀ K x = xᵀ V Vᵀ x = ‖Vᵀx‖² ≥ 0`, a squared length, which can't be negative. (The three eigenvalues of the small `K` above are 0.031, 0.725 and 2.244.) But `K` is not positive definite, which is what some software wants before it will invert a covariance matrix. With 2,125 codes and only 768 numbers per vector, `K` has rank at most 768, so at least 1,357 of its eigenvalues are 0 and it is singular by construction. Computer rounding then turns some of those zeros into tiny negatives (the smallest is about −0.00001 for `gemma`). Section 7, "As a covariance matrix", fixes both with one step: add a small amount to the diagonal, either as each industry's own effect or as a tiny "jitter".

## 2. The input text

The text for each code comes from `naics_2022.csv`, built by the companion repo `naics_descriptions`:

```
{title}. {description} Examples: {index_entries}; {canada_examples}.
```

- `description` is the official Census definition (U.S. Census Bureau 2022), cleaned up, with its standard opening removed (see "The template wording" below).
- `index_entries` are short phrases from the Census NAICS index that name activities belonging to the code, such as "Web page design services, custom".
- `canada_examples` are similar example activities from Statistics Canada. Canada uses the same codes down to 5 digits, so its examples add more everyday vocabulary for the same industries.

The examples matter because they hold the words people actually use for an activity. That helps the model place a code near related ones.

### Long texts and the context window

**Tokens.** A model doesn't read words; it reads **tokens**. Common words are one token, and rarer words are split into pieces ("photofinishing" might become "photo", "fin", "ishing"). A token averages about three-quarters of an English word. The part of a model that does the splitting is its **tokenizer**.

**The context window.** Every model has a **context window**, the most tokens it can read at once. For EmbeddingGemma 2 it is 8,192 tokens. Two of those are marker tokens, a special start token and a special end token that the tokenizer adds to every input so the model knows where a text begins and ends. Seven more go to the instruction, a short fixed phrase put in front of every text (next paragraph). That leaves 8,183 for text.

**The instruction.** Some models were trained to read a short instruction in front of each text, saying what the vector is for, because a vector made for search differs a little from one made for comparing meanings. EmbeddingGemma 2 offers twenty, such as `task: sentence similarity | query: ` and `task: clustering | query: `. The scripts used to give it `task: sentence similarity | query: `. They now give it `title: none | text: `, the instruction it was trained to put in front of documents, because that one gave the best trade-off among the ones tried (see "The template wording" below). Each preset's instruction is set by `prompt` in `config.py`, and `granite` uses none.

**How many texts are too long.** Counted with EmbeddingGemma 2's tokenizer:

| level | codes | median tokens | over 510 tokens | over 8,183 tokens | longest |
|---|---|---|---|---|---|
| Sector | 20 | 1,709 | 19 | 0 | 3,202 |
| Subsector | 96 | 1,283 | 72 | 0 | 2,952 |
| Industry group | 308 | 558 | 163 | 0 | 3,382 |
| NAICS industry (5-digit) | 689 | 266 | 176 | 1 | 13,113 |
| National industry (6-digit) | 1,012 | 188 | 140 | 1 | 13,113 |

Only two texts are too long for EmbeddingGemma 2: 31525 and 315250, both Cut and Sew Apparel Manufacturing (except Contractors), which share one text of 13,113 tokens because they carry hundreds of example garments. The "over 510" column shows why the window matters: many embedding models read only 512 tokens (a limit inherited from BERT, an early and widely copied Google language model; Devlin et al. 2019), and with those a quarter of the texts (570 of 2,125) would be too long. (510 is 512 minus the two marker tokens.) The column matters here too: fine-tuning cuts every text to 512 tokens to save GPU memory, so the longest texts are trained on roughly their first 500 tokens only (589 of them once the path and instruction are added) (section 8, "GPU memory and training length").

**Without chunking.** The model, or the library around it, cuts every text at the window and throws the rest away, with no warning. For 31525, the last 4,930 tokens of examples would be ignored. With a 512-token model, a sector's vector would describe only the first third of its description. How much of each code's text counted would depend on nothing but its length.

**What `common.encode()` does instead.** Take 31525, at 13,113 tokens.

1. **Cut it into overlapping pieces.** Each piece holds at most 8,183 tokens, and each new piece starts 8,119 tokens after the previous one (8,183 minus an overlap of 64). For 31525 that gives two pieces: tokens 1–8,183 and tokens 8,120–13,113 (4,994 tokens). Because of the overlap, a sentence split at the end of one piece appears whole at the start of the next.
2. **Embed each piece** as if it were a text of its own. Each comes back as a length-1 vector.
3. **Average the piece vectors, weighted by length.** The result is `(8,183 · v₁ + 4,994 · v₂) / (8,183 + 4,994)`, rescaled to length 1. Longer pieces hold more of the text, so they count for more. The 64 overlapping tokens get counted twice, which barely matters.
4. **Leave short texts alone.** A text of 8,183 tokens or fewer is a single piece, and the steps above reduce to ordinary embedding.

The script prints how many texts it chunked. With EmbeddingGemma 2, 2 texts become 4 pieces; `granite` also chunks 2, and `harrier`, set to read 16,384 tokens, chunks none.

**Why averaging works here.** Each piece's vector points toward what that piece is about. For a NAICS code, every piece is about the same industry (definition, examples, more examples), so the pieces point in much the same direction and their average stays sharp.

**What averaging loses.**
- *Dilution.* If a text covers several topics, the average falls between them. Here both pieces are lists of garments, so this barely matters.
- *Connections across pieces.* The model never sees a sentence in piece 1 together with one in piece 2. For definitions and example lists that rarely matters.
- *Weight of the definition.* Most of the words are examples: in the median 6-digit code they make up 68% of the words, and in Apparel Knitting Mills (315120) 1,315 of 1,339 words. So the official definition might count for little in the vector, chunked or not. The next subsection tests this.

**Other options, and why they weren't used.**
- Cutting texts at the window throws text away silently.
- Embedding only the descriptions throws away the examples, which carry the most everyday vocabulary.
- Having a language model summarize long texts first adds a model that can invent things, and makes results harder to reproduce.
- A model with a longer window is the clean fix, which is why all five presets read at least 8,192 tokens. The large presets read every NAICS text whole (section 8).

### The template wording

Nearly every NAICS description opens with the same words: "This U.S. industry comprises establishments primarily engaged in ...", or "This industry group comprises ...", or "The Manufacturing sector comprises ...". In a long text those words are a small share of the whole. In a short text they can be a third of it, and a model may then rate two short texts as alike because they share the opening, whatever industries they describe.

**How we noticed.** For every pair of 6-digit codes from different sectors, take the cosine similarity and the word count of the shorter of the two texts. Across all such pairs, the Spearman correlation (the ordinary correlation computed on the ranks of the values) between the two should be near 0: how alike two industries are has nothing to do with how long their descriptions are. Why assume that? Because a covariance built from these similarities would otherwise make two industries share more information just because the Census Bureau wrote both of them up briefly, which is a fact about the documentation, not the industries. It isn't exactly true, though: some short descriptions belong to narrow industries that may really be alike, so a small correlation is no proof of a problem. With the full template wording, EmbeddingGemma 2 gave −0.31: pairs of short texts looked more alike than pairs of long ones. `plots.py` draws this check (figure 6, section 6).

**The fix.** `strip_template()` in `src/common.py` removes the opening before the text goes to the model, so "This U.S. industry comprises establishments primarily engaged in manufacturing dog and cat food from ..." becomes "Manufacturing dog and cat food from ...". It changes 2,011 of the 2,125 descriptions; the rest open differently ("Industries in the Crop Production subsector ...") and are left as they are. Section 9 shows the code. This moved the correlation from −0.31 to −0.19.

**The instruction.** The rest came from the instruction in front of each text. We encoded every text under each of EmbeddingGemma 2's instructions and measured the same correlation, along with how well the result agreed (Spearman, on the same cross-sector pairs) with `granite`, a different model that has no instruction. Each row is one run of all the texts under that instruction. Read the columns as:

- **length correlation:** the check above. 0 is ideal. Negative means pairs of short texts look too alike, positive means pairs of long texts do; the further from 0, the stronger the pull.
- **agreement with `granite`:** whether the two models put cross-sector pairs in the same order. Higher is better. Neither model is the truth, but an instruction that makes Gemma agree less with an independent model is more likely adding a quirk of its own.
- **lowest similarity:** the smallest cosine similarity between any two codes. Lower is better: the similarities spread over a wider range, so unrelated industries look less alike, and a covariance built from them keeps them further apart.

The ideal row would have a length correlation near 0, high agreement and a low floor. No row wins on all three.

| instruction | length correlation | agreement with `granite` | lowest similarity |
|---|---|---|---|
| `task: sentence similarity \| query: ` | −0.19 | 0.52 | 0.63 |
| `task: clustering \| query: ` | −0.05 | 0.49 | 0.66 |
| `title: none \| text: ` (used) | +0.13 | 0.56 | 0.51 |
| none | +0.19 | 0.55 | 0.54 |
| `task: search result \| query: ` | +0.32 | 0.53 | 0.44 |

The sign flips with the instruction, so the instruction itself pulls short or long texts together. Why it does isn't known; we only observed it. None of them removes the effect entirely while keeping the agreement. `title: none | text: ` is the one EmbeddingGemma 2 was trained to put in front of documents; it has the highest agreement, a correlation smaller than that of the old instruction (`task: sentence similarity | query: `), and spreads the similarities over a wider range (lowest 0.51 instead of 0.63), so it is the one the scripts use. A correlation of 0.13 is small: text length accounts for under 2% of the variation in ranks.

## 3. Version 1: flat (`src/embed_flat.py`)

Each code's text is embedded on its own, with no information about the tree. Every code at every level, from sector down to 6-digit industry, gets its own vector from its own text. So 311's vector is the embedding of 311's own title and description (with its examples, if it has any), not an average of its children's vectors.

**What it captures.** It captures meaning in the words. Industries that do similar things land close together, whether or not NAICS puts them in the same branch. From the flat vectors:

- Outside manufacturing, the subsector closest to 311 Food Manufacturing is 111 Crop Production (cosine 0.84). Next come 722 Food Services and Drinking Places and 445 Food and Beverage Retailers (0.82 each), then 112 Animal Production (0.81).
- 5415 Computer Systems Design sits nearest to 5182 Computing Infrastructure Providers (0.81) and 5132 Software Publishers (0.80), both in other subsectors.

**What it misses.** Anything the text doesn't say. The model has never seen the NAICS tree, so two codes under the same parent are close only if their descriptions sound alike, and shared vocabulary can pull a code toward another branch:

- 238210 Electrical Contractors is a little closer to 423610 Electrical Equipment Merchant Wholesalers, a wholesaler in another sector (0.80), than to 238160 Roofing Contractors, which sits in its own subsector, 238 Specialty Trade Contractors (0.79).
- For 109 of the 1,012 six-digit codes, the nearest other 6-digit code is in a different sector. Most of these make sense (311811 Retail Bakeries is nearest to 445291 Baked Goods Retailers), but some are artefacts of very short texts: 311830 Tortilla Manufacturing (9 words) is nearest to 115111 Cotton Ginning (7 words), at 0.82. Section 6, "Pictures of the vectors", lists more.

## 4. Version 2: hierarchical (`src/embed_hier.py`)

We want vectors where codes sharing a parent are closer than codes sharing only a sector, and those are closer than codes in different sectors, without throwing away the meaning that the flat version captures.

The script adds three **layers** on top of the flat method, each a different way of telling the model about the tree:

1. **Path in the text.** Each code's text starts with the titles of its ancestors, so the model *reads* where the code sits.
2. **Fine-tuning.** The model is trained further on pairs of codes, so it *learns* to put relatives close together.
3. **Blending.** After the vectors are made, each one is mixed with its parent's, so relatives are *pulled* together directly.

In this guide "layer" always means one of these three steps of the method. (Machine-learning texts also call the internal stages of a neural network "layers"; when we need those, we say "the network's internal stages".)

Each layer can be switched off with a command-line option. That lets you build the version with all three layers, then versions with one or two layers missing, and compare them. The difference shows what each layer adds and what it costs. Removing one part at a time to measure its effect is called an **ablation**, a term borrowed from medicine, where it means removing tissue. With `gemma`, two scores from section 5 (R-precision at 4 digits: of each code's nearest neighbours, the share in its own 4-digit group; and semantic retention: how much of the flat version's sense of meaning survives):

| layers on | R-precision 4-digit | semantic retention |
|---|---|---|
| none (flat) | 0.50 | 1.00 |
| path | 0.65 | 0.89 |
| path + blend | 0.84 | 0.81 |
| path + fine-tune | 0.87 | 0.82 |
| all three | 0.95 | 0.77 |

Reading down the table: every layer helps the tree score and costs some meaning. The layers overlap, though; they don't simply add up. Starting from the path text (0.65), blending adds 0.19 and fine-tuning adds 0.22. If those gains added, all three would reach 1.06, which is impossible; together they add 0.30. Both layers pull families together, so part of what one does the other would have done anyway. Each still adds something the other doesn't: all three beat either pair by 0.08 to 0.11. The costs overlap the same way (0.08 and 0.07 of retention apart, 0.12 together). All three together reach 0.95 while keeping 0.77 of the meaning, above the 0.70 floor this guide uses. The ablation also prices the slow layer: fine-tuning (about an hour on the 4070) lifts path + blend from 0.84 to 0.95 for 0.04 of retention. The section "The variants on disk" at the end of this section lists the folders and commands; section 6 has the full table.

### Layer 1: path in the text

Each text starts with the titles of its ancestors:

```
Manufacturing > Food Manufacturing > Animal Food Manufacturing > Dog and Cat Food Manufacturing. Manufacturing dog and cat food from ...
```

When a level has the same title as its parent, which NAICS does often (3111 and 31111 are both "Animal Food Manufacturing"), the repeat is left out.

Codes that share ancestors now share the start of their text, so the model reads some of the same words for both. This needs no training. Its weakness is that the model treats the path as just more words. A shared "Manufacturing >" counts for little next to several hundred words of description, so the effect is real but small.

### Layer 2: fine-tuning (`src/finetune.py`)

This layer changes the model itself.

**What training is.** A neural network is a long chain of arithmetic, organized as a stack of internal stages, and controlled by adjustable numbers called **weights** (or **parameters**); EmbeddingGemma 2's text part has about 270 million of them. (The model also has parts for reading images and audio. We only give it text, so those parts are left as they are: **frozen**.) Training means nudging the weights over and over so the output moves toward what we want. The model came already trained on general text. **Fine-tuning** means training it a little more on our own task, so it adapts without losing what it knew.

Fine-tuning has three ingredients, and it helps to keep them apart:

1. **Training data:** pairs of codes, each with a **target**, the similarity the pair *should* have.
2. **A loss:** a formula that compares the model's *current* similarities with the targets and returns one number for how wrong the model is.
3. **An update rule:** a way to change the model's weights so that number gets smaller.

The tree similarity is part of the target, not the loss. The target says what we want; the loss measures how far the model is from it.

#### The same thing in statistics words

If you have fitted a model by iterative optimization, you already know the machinery:

- **Weights** play the part of regression coefficients: the unknowns being estimated. There are just far more of them.
- The **loss** is the objective function, like a sum of squared errors or a negative log-likelihood. Lower is better.
- One **training step** is one iteration of an optimizer moving downhill on the loss. It uses only the slope (the first derivatives, called the **gradient**), never a Hessian: with 270 million weights the Hessian would have 7 × 10¹⁶ entries. This is **gradient descent**.
- The **learning rate** is the step size: how far to move along the downhill direction.
- An **epoch** is one sweep through all the training data.

A one-weight example. Fit y = w·x to one point, x = 2, y = 6, with loss (y − w·x)². Start at w = 1: the loss is (6 − 2)² = 16. Its slope with respect to w is −2·x·(y − w·x) = −2 · 2 · 4 = −16. With learning rate 0.05, the step is w − 0.05 × (−16) = 1 + 0.8 = 1.8, and the loss falls to (6 − 3.6)² = 5.76. Repeat, and w creeps toward 3. Fine-tuning does the same for every weight at once, with a far smaller learning rate.

#### 1. The training data

For each code that isn't held out (2,024 of the 2,125), the script draws partners from these kinds:

- its parent;
- two siblings;
- a cousin (a code that shares its grandparent but not its parent);
- a code from the same sector but another subsector;
- two codes at random, mostly from other sectors.

That would be up to seven pairs per code, about 14,000 in all. The real count is 10,873, for three reasons, all checked by recounting the draw:

- Many codes run short of partners. The 20 sectors have no parent; 724 codes have no sibling and 324 have only one; 411 have no cousin.
- No pair includes a held-out code (see "Held-out codes" at the end of this layer).
- Each pair is kept once. When 311111 draws its sibling 311119 and 311119 later draws 311111, the second copy is dropped. That removes 1,032 pairs, three quarters of them siblings.

The pairs are then shuffled (`rng.shuffle` in `build_pairs`). About a third (3,559) are from different sectors; the rest are spread over the levels of the tree.

Here is everything drawn for 311111 Dog and Cat Food Manufacturing. Its grandparent 3111 has only one child, so it has no cousins. Three of its pairs were drawn by other codes:

| partner | kind | drawn by | tree score | target |
|---|---|---|---|---|
| 31111 Animal Food Manufacturing | parent | 311111 | 0.89 | 0.88 |
| 311119 Other Animal Food Manufacturing | sibling (its only one) | 311111 | 0.80 | 0.79 |
| 32111 Sawmills and Wood Preservation | same sector | 311111 | 0.22 | 0.28 |
| 6231 Nursing Care Facilities (Skilled Nursing Facilities) | random | 311111 | 0 | 0.05 |
| 4593 Florists | random | 311111 | 0 | 0.07 |
| 325110 Petrochemical Manufacturing | same sector | 325110 | 0.20 | 0.23 |
| 812 Personal and Laundry Services | random | 812 | 0 | 0.08 |
| 522 Credit Intermediation and Related Activities | random | 522 | 0 | 0.07 |

This mix of kinds was chosen by judgement, to cover every level of the tree and keep plenty of cross-sector pairs; it hasn't been tuned. Each pair gets a target, made of a tree part and a meaning part.

**The tree part of the target.** This is the **Wu-Palmer similarity**, a standard measure of closeness in a tree (Wu and Palmer 1994):

```
tree score(a, b) = 2 × depth(lowest common ancestor) / (depth(a) + depth(b))
```

| pair | lowest common ancestor | tree score |
|---|---|---|
| 6-digit code and its own 5-digit parent | the parent (depth 4) | 8/9 = 0.89 |
| two 6-digit siblings | their 5-digit parent (depth 4) | 8/10 = 0.80 |
| two 6-digit codes in the same subsector only | the subsector (depth 2) | 4/10 = 0.40 |
| codes in different sectors | the root (depth 0) | 0 |

We use it because it is standard, runs from 0 to 1, and depends only on the depths of the two codes and of their lowest common ancestor, so it can be computed for any two codes at any levels. Other tree distances haven't been tried.

**The meaning part of the target.** With the tree score alone, every pair from different sectors gets the same target, 0. The model is never told that food manufacturing and food retail are more related than food manufacturing and mining, and during training it forgets. Trained on the tree score alone, `gemma` keeps only 0.52 of its cross-sector meaning (section 6). So the target mixes in some meaning:

```
target(a, b) = (1 − s) × tree score(a, b) + s × meaning score(a, b)
```

- The **meaning score** is the flat version's cosine similarity for the pair, rescaled so the least similar training pair gets 0 and the most similar gets 1.
- `s`, the **semantic weight**, is 0.25 by default. Set it with `semantic_weight` in `config.py` or `--semantic-weight` on the command line. Section 6, "Choosing the semantic weight", compares 0, 0.25 and 0.5; 0.25 won back most of the lost meaning for a small cost in tree accuracy. Other values weren't tried.

At 0.25 the tree still dominates: siblings score far above strangers. But pairs from different sectors now get different targets, in order of meaning, and the model keeps that order.

Here are targets for some other pairs with 311111, worked out the same way. Only the parent and sibling are among the pairs actually drawn; the rest are there to show the pattern:

| pair with 311111 | tree score | meaning score | target |
|---|---|---|---|
| 31111 Animal Food Manufacturing (its parent) | 0.89 | 0.87 | 0.88 |
| 311119 Other Animal Food Manufacturing (sibling) | 0.80 | 0.78 | 0.79 |
| 311211 Flour Milling (same subsector) | 0.40 | 0.55 | 0.44 |
| 311812 Commercial Bakeries (same subsector) | 0.40 | 0.44 | 0.41 |
| 445110 Supermarkets and Other Grocery Retailers (other sector) | 0 | 0.40 | 0.10 |
| 212114 Surface Coal Mining (other sector) | 0 | 0.33 | 0.08 |
| 541511 Custom Computer Programming Services (other sector) | 0 | 0.24 | 0.06 |

The three pairs from other sectors all have a tree score of 0. The meaning part still puts the supermarket above coal mining, and coal mining above programming.

#### 2. The loss: CoSENT

We use **CoSENT**, from the sentence-transformers library (Reimers and Gurevych 2019; the loss is described in its documentation, Sentence Transformers n.d.). It looks at every two pairs A and B in a batch where A has the higher target, and asks: does the model also give A the higher cosine similarity? Each such comparison adds a term:

```
term = e^(20 × (cosine of B − cosine of A))
loss = log(1 + sum of all the terms)
```

- If A's cosine is well above B's (the right order, with a gap), the exponent is negative and the term is near 0.
- If the two cosines are equal, the term is 1.
- If B's cosine is above A's (the wrong order), the term is above 1, and it grows fast with the size of the mistake.

The 20 is CoSENT's **scale**: every 0.05 of gap multiplies a term by about e (2.7), so the loss keeps asking for clear gaps, not just the right order.

Notice what the targets are used for: only to decide which of two pairs should come first. CoSENT uses the *order* of the targets within a batch, never their size. A target of 0.79 against 0.44 asks for the same thing as 0.79 against 0.78. That changes how to read the meaning part. With s = 0.25 it can reverse the order of two pairs only when their tree scores differ by less than 1/3 (the meaning part can move a target by at most 0.25, and 0.75 × 1/3 = 0.25). So it mostly breaks ties and near-ties: above all among the 3,559 cross-sector pairs, which all have tree score 0 and would otherwise be one big tie.

Worked example, three of the pairs above (targets 0.79, 0.44, 0.10), with the cosine similarities `gemma` gives them before fine-tuning:

| | sibling 311119 | Flour Milling | supermarkets | loss |
|---|---|---|---|---|
| target | 0.79 | 0.44 | 0.10 | |
| cosine before training | 0.91 | 0.82 | 0.73 | 0.31 |
| a made-up wrong order | 0.91 | 0.82 | 0.85 | 1.19 |
| cosine after training | 0.91 | 0.79 | 0.56 | 0.10 |

Before training the order is already right, but the gaps are small (0.09 each), so the loss is 0.31. If the supermarket pair scored 0.85, above Flour Milling, the loss would jump to 1.19. After training the gaps are wider and the loss drops to 0.10.

Two things the loss does *not* ask for:

- **Cosines equal to the targets.** After training the supermarket pair is at 0.56, nowhere near its target of 0.10. Only the order and the spacing matter: siblings above cousins above strangers.
- **Anything about pairs it never sees.** It only compares the pairs in the batch. The next part explains why other codes change too.

#### 3. How the model changes

Training never edits the vectors directly. It edits the network that *makes* them. One step goes:

1. Take a **batch** of 32 pairs, which is 64 texts.
2. Run the 64 texts through the model with its current weights, which gives 64 vectors and 32 cosine similarities.
3. Compute the loss for the batch, making all 496 comparisons between two of its pairs (32 × 31 / 2).
4. Work out, for every one of the model's weights, which small change would lower the loss. This is the gradient, and computing it is the **backward pass**.
5. Change every weight a tiny step in that direction. The step size is the learning rate, 0.00002. It ramps up from 0 over the first 10% of steps (`warmup_ratio`) and then falls steadily back to 0 by the last step (the trainer's default schedule).

The **optimizer**, the rule in step 5, is AdamW (Loshchilov and Hutter 2019). It keeps, for every weight, a running average of that weight's recent gradients and of their squares, and scales each step by the ratio, so each weight effectively gets its own step size and noisy gradients don't make it jump. The "W" is weight decay, an optional pull of every weight toward zero like a ridge penalty; the trainer's default sets it to 0 and we leave it there.

That's one step. 10,873 pairs in batches of 32 make 340 steps, and one pass through all the pairs is an epoch. We do one. The pairs were shuffled when they were built, and the trainer shuffles them again before cutting batches, so each batch is a mix: roughly ten cross-sector pairs next to parents, siblings and cousins. Over 340 steps most kinds of pair get compared with most others.

Every text goes through the same weights. So a change that pulls dog food away from supermarkets also changes how the model reads every other text. Over 340 steps it learns a general habit, "things in the same NAICS branch go together", not a list of pairs. That's why the held-out codes, never in any pair, do about as well as the trained ones ("Held-out codes" below).

**What changed, for 311111.** Cosine similarities from `gemma` with path text, before and after fine-tuning (no blending):

| pair with 311111 | before | after |
|---|---|---|
| 31111 parent | 0.95 | 0.95 |
| 311119 sibling | 0.91 | 0.91 |
| 311211 Flour Milling | 0.82 | 0.79 |
| 311812 Commercial Bakeries | 0.76 | 0.70 |
| 445110 Supermarkets | 0.73 | 0.56 |
| 212114 Surface Coal Mining | 0.70 | 0.52 |
| 541511 Custom Computer Programming | 0.64 | 0.45 |

Relatives stay where they were, and unrelated codes move away by about 0.18. The gap between the sibling and the supermarket grew from 0.18 to 0.35. The order among the other-sector codes, supermarket above mining above programming, is unchanged, which is what the meaning part of the target protects.

**Why not build the covariance from the tree directly?** A statistician will ask this, and the answer is that you can. A kernel such as K = σ²₁·(same sector) + σ²₂·(same 3-digit) + … + λ·K_flat, with indicator matrices for each level, is nested random effects plus the flat similarities, and needs no neural network; section 7, "As a covariance matrix", shows how to use any kernel like this, and "Which version" there discusses combining nested effects with `K`. Fine-tuning gives something different, not something proven better. It produces one set of vectors that carries both the tree and the meaning. Because the knowledge lives in the model, it can embed text it has never seen, such as a new code in a future NAICS revision or a free-text business description, and place it near its likely family. And the vectors give principal components to use as predictors (section 7, "As predictors"). Whether the fine-tuned kernel fits your data better than the hand-built one is an empirical question this project hasn't tested.

**Settings** (in `config.py`):
- learning rate 2e-5 (0.00002). That's a small step, so the model adjusts what it knows rather than starting over;
- semantic weight 0.25;
- one epoch;
- texts cut to 512 tokens during training, to fit in GPU memory (`train_max_tokens`; section 8, "GPU memory and training length", explains why). The final vectors are still made from the full text, chunked as in section 2;
- **gradient checkpointing** (Chen et al. 2016) on. Training normally keeps the output of each of the network's internal stages in memory for the backward pass. Checkpointing discards most of them and recomputes them when needed, which costs about 30% more computation but much less memory;
- **bf16 mixed precision** (Micikevicius et al. 2018; Kalamkar et al. 2019). Numbers are stored in 16 bits instead of 32 wherever that's safe. It's faster and uses less memory, and the difference in results is negligible;
- a fixed random seed (`SEED = 2022` in `config.py`) for the held-out codes, the pairs and the trainer's shuffling, so a rerun on the same machine should match. How much the results vary with a different seed, or on a different GPU, hasn't been measured.

On the RTX 4070 the two `gemma` runs that include fine-tuning took 55 and 59 minutes from start to finish (`run_minutes` in `out/gemma/hier_path_tune/manifest.json` and `out/gemma/hier/manifest.json`); `granite` took about 9 and `harrier` about 12. The trained model is saved in `models/`. Training needs much more GPU memory than making vectors, which is why the texts are cut to 512 tokens while training; section 8, "GPU memory and training length", explains and measures this.

#### Held-out codes

A model can score well by memorizing its training examples instead of learning the general rule; this is **overfitting**. To check for it, 10% of the 6-digit codes (101 of 1,012) are **held out**: they appear in no training pair. If they find their families about as well as comparable trained codes do (6-digit codes with siblings, the pool they were drawn from; section 5, "Held-out and trained comparable"), the model learned the rule and not the list.

Held-out codes come only from 5-digit industries with two or more 6-digit codes. When a 5-digit industry has a single 6-digit code, the two have identical text. Holding out that 6-digit code would be pointless, because the model would see the same text through its parent.

The results for `gemma`, from `out/gemma/comparison.md`:

| | `hier_path_tune` trained | `hier_path_tune` held-out | `hier` trained | `hier` held-out |
|---|---|---|---|---|
| R-precision 5-digit | 0.870 | 0.858 | 0.995 | 1.000 |
| R-precision 4-digit | 0.872 | 0.891 | 0.965 | 0.973 |
| R-precision sector | 0.915 | 0.894 | 0.939 | 0.919 |
| parent MRR | 0.996 | 0.990 | 0.999 | 1.000 |

No gap is larger than 0.021, and the held-out codes are ahead about as often as behind. For scale: with 101 codes, the standard error of a share near 0.9 is √(0.9 × 0.1 / 101) ≈ 0.03, so these gaps are within noise.

Be clear about what this shows. Each held-out code's parent, siblings and other ancestors *were* trained on, and its path text names those ancestors. So the test asks whether the model can place new text in a family it already knows, not whether it can handle a family it never saw. In `hier`, blending then adds the trained parent's vector, which helps explain the perfect 5-digit score. Held-out codes are never trained on, in any run, but they are not left out of the results: the final model embeds all 2,125 texts, so they have vectors like every other code, and `holdout.txt` in each fine-tuned output folder lists them.

### Layer 3: blending with ancestors

After the vectors are made, each one is mixed with its parent's vector, starting at the sectors and working down:

```
h(sector) = v(sector)
h(code)   = normalize( v(code) + β · h(parent) )
```

`v` is the vector from layers 1 and 2, and `h` is the blended result. The weight `β` is 0.5 by default and is set with `--alpha` on the command line (the flag keeps its older name). In words: take the code's own vector, add half of its parent's blended vector, and rescale to length 1.

The parent's blended vector already holds some of the grandparent's, which holds some of the great-grandparent's, so each code carries its whole lineage, each level up counting less than the one below. The shares are not exactly halves, because each rescaling to length 1 shrinks everything added so far, by an amount that depends on how alike the vectors are. For 311111, writing h as a weighted sum of the unblended vectors, the weights as shares of their total are:

| | 311111 | 31111 | 3111 | 311 | 31-33 |
|---|---|---|---|---|---|
| share of h(311111) | 0.66 | 0.22 | 0.08 | 0.03 | 0.01 |

So here each level counts about a third as much as the one below, not half.

Two siblings receive the same `β · h(parent)`, which pulls them together. Codes in different sectors share no ancestor, so blending doesn't pull them together directly. Their similarities do rise a little, because the ancestors mixed in are general, and general vectors resemble each other more (two `gemma` sector vectors average 0.66, two 6-digit codes from different sectors 0.47). Cosines with 311111 before blending (`hier_path_tune`) and after (`hier`):

| pair with 311111 | before | after |
|---|---|---|
| 311119 Other Animal Food Manufacturing (sibling) | 0.91 | 0.96 |
| 311211 Flour Milling (same subsector) | 0.79 | 0.83 |
| 445110 Supermarkets (other sector) | 0.56 | 0.57 |
| 541511 Custom Computer Programming (other sector) | 0.45 | 0.48 |

The sibling gains 0.05 and the cross-sector codes 0.01 to 0.04, so the gap between family and strangers still widens. Across all pairs of 6-digit codes from different sectors, the average rises from 0.47 to 0.50.

Blending still leaves one vector per code, so the similarity matrix K = H Hᵀ (H has one blended vector per row) is still a Gram matrix, and so still positive semidefinite: a valid covariance matrix (section 5, "Kernel min eigenvalue and effective rank").

At `β = 0` nothing changes. At `β = 1` a parent counts as much as the code's own text, and siblings start to blur together. Anything from 0.3 to 0.7 is reasonable. Blending is fully transparent: you can compute exactly how much of each vector came from its ancestors, as in the table above. It also makes sure the tree shows up even for codes that fine-tuning barely moved.

### The variants on disk

| folder in `out/gemma/` | path text | fine-tune | blend | command |
|---|---|---|---|---|
| `flat` | – | – | – | `embed_flat.py` |
| `hier_path` | yes | – | – | `embed_hier.py --no-finetune --alpha 0` |
| `hier_path_blend` | yes | – | β = 0.5 | `embed_hier.py --no-finetune` |
| `hier_path_tune` | yes | yes | – | `embed_hier.py --alpha 0` |
| `hier` | yes | yes | β = 0.5 | `embed_hier.py` |

`hier` is the hierarchical version. The other three exist to show what each layer adds.

## 5. Reading `comparison.md`

`src/evaluate.py` scores every **variant** it finds for one preset (model) and writes `out/<preset>/comparison.md`, for example `out/gemma/comparison.md`. A variant is one set of vectors, in its own folder under `out/<preset>/` (section 4, "The variants on disk"): the main versions `flat` and `hier`, and the partial versions `hier_path`, `hier_path_blend` and `hier_path_tune`, which each leave out one or two of the three layers to show what each adds. With `--also`, it puts other presets in the same table (section 6). Most metrics use only the 1,012 six-digit codes, so every variant is judged on the same codes.

The diagnostics answer three questions, one for each way the vectors will be used:
- **Does similarity follow the NAICS tree?** If you use `K` as a covariance, this decides whether siblings borrow strength from each other first: tree agreement, R-precision, parent and group MRR, and the held-out rows.
- **Is the meaning still there?** This decides whether related industries in different branches still borrow a little from each other: semantic retention.
- **Is `K` usable as a covariance?** The two rows starting "kernel". (A **kernel** is a similarity matrix used as a covariance; here it is `K`.)

**At a glance** (each is explained below):

| metric | range | best possible | `gemma`: flat → `hier` | what it tells you |
|---|---|---|---|---|
| tree agreement | −1 to 1 | 0.61 (see below) | 0.45 → 0.61 | similarity falls as codes get further apart in the tree, overall |
| R-precision, 5-digit to sector | 0 to 1 | 1 | sector: 0.60 → 0.93 | a code's nearest neighbours are its own family |
| parent MRR, group MRR | 0 to 1 | 1 | parent: 0.97 → 1.00 | the code one or two levels up is the closest code at that level |
| held-out vs trained comparable | same as above | held-out = trained | about equal | the tree was learned as a rule, not memorized |
| semantic retention | −1 to 1 | 1 (flat, by definition) | 1 → 0.77 | the sense of which industries resemble each other survived |
| kernel min eigenvalue | any | 0 or just below | −1e-5 → −9e-6 | `K` is a valid covariance |
| kernel effective rank | 1 to the vector length (768 for `gemma`) | no target | 10 → 15 | information only |

For every metric except effective rank, higher is better. The first four rows and semantic retention pull against each other (see "The trade-off" below), so no version wins on all of them. To choose between versions or models, use the decision rule at the end of this section. In short: semantic retention of at least 0.70, a gain of at least 0.02 on at least one of 4-digit R-precision, sector R-precision and semantic retention, and a loss of no more than 0.01 on any of the three.

### Three statistical ideas used below

- **Spearman correlation** (Spearman 1904) is an ordinary correlation computed on ranks instead of values. It asks only whether two things rise together, not whether they rise in a straight line, which suits cosine similarities: their ordering matters and their scale doesn't (section 1). It runs from −1 to 1.
- **Mean reciprocal rank (MRR)** (Voorhees 1999). For one question with one right answer, rank all candidates; if the right answer comes first the score is 1, second 1/2, third 1/3, and so on. MRR averages these scores over all questions. An MRR of 0.98 means the right answer is nearly always first. Lower values are harder to read, because the average of 1/rank mixes cases: 0.5 could mean the answer is always second, or first half the time and far down the rest.
- **Eigenvalues.** A covariance matrix can be split into independent directions, each with its own variance; those variances are the eigenvalues. A valid covariance matrix has none below zero, and the number that are clearly above zero says how many independent directions it really has.

### Tree agreement

**What it is.** For every pair of 6-digit codes (511,566 pairs), take two numbers: their cosine similarity, and the depth of their lowest common ancestor (0 for different sectors, 1 for same sector, up to 4 for siblings under one 5-digit parent). Tree agreement is the Spearman correlation between the two. It asks whether similarity rises, overall, as codes get closer in the tree.

**A small example**, with four codes instead of 1,012: 238210 Electrical Contractors, 238220 Plumbing, Heating, and Air-Conditioning Contractors (both in 2382 Building Equipment Contractors), 238160 Roofing Contractors (same subsector 238, different group), and 423610 Electrical Apparatus ... Merchant Wholesalers (sector 42). Four codes make six pairs; the cosines are `gemma`'s.

| pair | LCA depth | flat | `hier` |
|---|---|---|---|
| 238210, 238220 | 3 | 0.86 | 0.87 |
| 238220, 238160 | 2 | 0.80 | 0.79 |
| 238210, 238160 | 2 | 0.79 | 0.78 |
| 238210, 423610 | 0 | 0.80 | 0.70 |
| 238220, 423610 | 0 | 0.75 | 0.64 |
| 238160, 423610 | 0 | 0.67 | 0.53 |

The Spearman correlation between the depth column and the flat column is 0.77; with `hier` it is 0.93. Flat loses points because the electrician and the electrical wholesaler (depth 0, 0.80) look more alike than the electrician and the roofer (depth 2, 0.79). `hier` orders every pair by depth, and still scores only 0.93, not 1: the three depth-0 pairs are tied, and so are the two depth-2 pairs. That is the ceiling problem described next, in miniature.

**Its ceiling is 0.61, not 1.** 86% of pairs are in different sectors and share depth 0, and only 0.1% are siblings, so the depths have huge ties. Spearman gives tied values their average rank, and a variable with this many ties can't correlate perfectly with one that has none. Even a similarity built from the tree alone, ranking every pair exactly by depth, scores only 0.61. `gemma`'s `hier` scores 0.605, essentially the ceiling; flat scores 0.45. Read it as a share of 0.61.

**No p-values.** The 511,566 pairs come from 1,012 codes, and every code appears in 1,011 pairs, so the pairs aren't independent observations. The metrics here describe the vectors; don't attach significance tests to them.

**Why it's not enough on its own.** Because 86% of pairs sit at depth 0, the score is dominated by "are different-sector pairs less similar than same-sector pairs". It says little about the order within a sector, which is why R-precision follows.

### R-precision (5-digit, 4-digit, 3-digit, sector)

**What it is.** A standard measure from information retrieval (Manning, Raghavan and Schütze 2008, chapter 8). It asks, for one family level at a time, whether a code's nearest neighbours are its own family. For one 6-digit code:
1. Count the other 6-digit codes in its family, for example its 4-digit industry group. Call that number R.
2. List the R codes most similar to it.
3. The score is the share of that list that really belongs to the family.

R-precision is the average over all 1,012 codes (codes with no relatives at that level are skipped).

**An example**, with `gemma`'s `hier` vectors. 311111 Dog and Cat Food Manufacturing has one other code in its 4-digit group, 3111 Animal Food: 311119 Other Animal Food Manufacturing. So R = 1, and the score is 1 if 311119 is its single nearest 6-digit code, which it is. At sector level its family is the 345 other 6-digit codes in Manufacturing; of its 345 nearest codes, 332 are in Manufacturing, a score of 0.96.

**A partial score**, with `gemma`'s flat vectors. 311611 Animal (except Poultry) Slaughtering has three relatives in 3116 Animal Slaughtering and Processing (311612, 311613, 311615), so R = 3. Its three nearest 6-digit codes are 311615 Poultry Processing (0.88), 311612 Meat Processed from Carcasses (0.87) and 424470 Meat and Meat Product Merchant Wholesalers (0.83). Two of the three are relatives, a score of 2/3 = 0.67; the fourth nearest, 311613 Rendering (0.81), comes too late to count. Under `hier` the three relatives fill the first three places, a score of 1.

**Why R and not a fixed "top 10".** Families range from 1 relative to several hundred. With a fixed 10, a code with 1 relative could score at most 0.1 and a code with 300 could score 1 by luck. Using R makes 1.0 the perfect score for every code.

**Link to the course.** Lesson 03 of the course uses a simpler measure, "nearest is sibling": the share of codes whose single nearest 6-digit code is a sibling under the same 5-digit parent. It is 5-digit R-precision with only the first neighbour looked at, and for a code with exactly one sibling (R = 1) the two are the same.

**Why it matters for your model.** With `K` as a covariance, a code's largest correlations are with its nearest neighbours, so R-precision checks that those largest correlations are with the code's own family at that level. It doesn't say how much strength a code borrows, or from whom in total. That depends on the whole of `K`: the weights your model's estimates put on other codes come from `K⁻¹` combined with the data, not from single entries of `K`, and every pair shares a floor of similarity, so most of the correlation mass lies outside any one family. (Under `gemma`'s `hier`, the median 6-digit code's own sector accounts for 8% of the sum of its similarities to the other 1,011 codes; its 4-digit group, under 1%.) See section 7, "As a covariance matrix" and "The shared floor". The levels differ in what they reward: 5-digit is easy (the texts of siblings already resemble each other), sector is hard (a sector's codes can describe very different activities).

### Parent MRR and group MRR

**What it is.** For each 6-digit code, rank all 689 five-digit codes by similarity to it, and find where its real parent lands; parent MRR averages 1/rank. Group MRR does the same with the 308 four-digit codes and the code's grandparent. For 311111, its parent 31111 Animal Food Manufacturing ranks first, a score of 1.

**Why it matters.** If your data mix levels (some rows at 5 digits, some at 6), this checks that a code sits close to the code above it. It separates the versions least, because a code's text usually resembles its parent's: even flat scores 0.97.

### Held-out and trained comparable

**What it is.** Fine-tuning shows the model pairs of codes. 101 six-digit codes (10%) are kept out of every training pair: the **held-out** codes. The rows marked `held-out` repeat R-precision and parent MRR for those codes only. The rows marked `trained comparable` do the same for trained codes from the same pool, 6-digit codes that have siblings, so the two rows are a fair comparison. The **held-out gap** is trained comparable minus held-out; positive means the held-out codes do worse.

**How to read it.** If the held-out rows are close to the trained rows, the model learned a general rule (codes with similar paths and descriptions belong together) rather than memorizing which codes it saw. A held-out score far below the trained one would mean memorizing (the report flags gaps above 0.05, a rule of thumb rather than a test), and the vectors for any code not in training (a future NAICS edition, say) couldn't be trusted. `gemma`'s held-out codes do as well as its trained ones.

**Blending flatters the held-out 5-digit score.** In `hier`, the held-out codes score 1.00 on 5-digit R-precision. Part of that is not learned: blending (layer 3) mixes each code's vector with its parent's, and the parent, a 5-digit code, was in training even when the 6-digit code wasn't. Blending is a fixed step after training, so it pulls held-out siblings together whatever the model learned. The fairer test of what fine-tuning learned is `hier_path_tune`, which has no blending: there the held-out codes score 0.86 at 5 digits against 0.87 for trained ones.

### Semantic retention

**What it is.** It asks whether the hierarchical version still knows what industries are like. It uses only pairs of 6-digit codes in different sectors (437,525 pairs), because there the tree says nothing: every such pair has the same tree distance. Rank those pairs by similarity under the flat version, which knows only meaning, and again under the variant. Semantic retention is the Spearman correlation between the two rankings.

**An example.** 311111 Dog and Cat Food Manufacturing against three codes from other sectors:

| code | flat | `hier` |
|---|---|---|
| 424490 Other Grocery and Related Products Merchant Wholesalers | 0.77 | 0.62 |
| 445110 Supermarkets and Other Grocery Retailers | 0.73 | 0.57 |
| 722511 Full-Service Restaurants | 0.64 | 0.50 |

`hier` lowers all three, because it pushes different sectors apart, but keeps their order: the grocery wholesaler is still the closest and the restaurant the furthest. Semantic retention measures how well that order is kept over all 437,525 pairs. 1 means the order is kept exactly; 0 means the two orders are unrelated.

**What one swap costs** (made-up numbers, five pairs A to E):

| pair | A | B | C | D | E |
|---|---|---|---|---|---|
| flat | 0.80 | 0.75 | 0.70 | 0.65 | 0.60 |
| variant | 0.62 | 0.57 | 0.58 | 0.50 | 0.45 |

The variant lowers every similarity, which costs nothing, but swaps B and C. The Spearman correlation is 0.90. With 437,525 pairs a single swap is invisible; a score of 0.77 means a good deal of reordering spread over the whole list.

**Why it matters.** Under `K`, these orderings decide which industries in different branches borrow a little from each other. Retention near 0 would mean the hierarchical version had become nothing more than a lookup of tree distance.

**Its limits.** It's one number over 437,525 pairs, so it can stay high while a few industries' closest cross-sector neighbours change; the nearest-neighbour lists show those. And each model is compared with its own flat version, so retention says how much of *that model's* sense of meaning survived, not how good that sense was. Comparing two models' sense of meaning directly is part 5 of the `explain.py` report (section 8, step 6 of the server walk-through).

### Kernel min eigenvalue and effective rank

**Min eigenvalue.** The smallest eigenvalue of the full 2,125 × 2,125 similarity matrix. In exact arithmetic it is at least 0 (section 1). The vectors are stored as 32-bit numbers, so values around −0.00001 are rounding, not a defect: the largest eigenvalue is about 1,000, so these are a hundred-millionth of it. Anything from −0.00005 up is fine. A clearly negative value, such as −0.01, would mean a bug.

**Effective rank** (Roy and Vetterli 2007). Divide each eigenvalue by their total, call the shares p, and compute exp(−Σ p log p) (the exponential of the entropy of the shares). If k directions shared the variation equally, this would be exactly k, so read it as "about how many directions carry most of the variation".

A small example. A 3 × 3 matrix with eigenvalues 3, 1 and 0 has shares 0.75, 0.25 and 0 (a zero share adds nothing). Then exp(−(0.75 log 0.75 + 0.25 log 0.25)) = 1.75: two directions are in use, but one carries three times as much as the other, so the count is less than 2. With eigenvalues 1, 1, 1 it would be exactly 3.

It can't be larger than the number of directions `K` has at all. `K = V Vᵀ` is built from vectors of 768 numbers (for `gemma`; 640 for `harrier`), so it has at most 768 non-zero eigenvalues however many codes there are, and effective rank runs from 1 to 768. In practice it is far lower (10 for `gemma`'s flat, 15 for its `hier`), because it is dominated by the largest eigenvalue, which carries the similarity every pair of codes shares (section 7, "The shared floor"). So it isn't a measure of quality. For a count of directions that ignores the shared part, see section 7, "How many components".

### How big a difference matters

Two variants, or two models, that differ by 0.01 on a metric are effectively tied. Flat versions involve no training, so building one again on the same machine gives the same vectors up to rounding; a difference between two flat versions is real, though it may be too small to matter. Fine-tuned versions are different: retraining with a different random seed moves the numbers a little. How much hasn't been measured, so 0.02 is a judgement, not a test: treat smaller differences on any of the 0-to-1 metrics as ties. The same threshold is used for choosing models (the decision rule below).

### The trade-off

Tree faithfulness (the first four diagnostics) and semantic retention pull against each other. Vectors built from the tree alone would score perfectly on the first and near zero on the second; flat scores the reverse. The useful versions sit in between. Two settings decide where (section 4): the semantic weight, which mixes meaning into the fine-tuning target, and the blend weight β, which pulls codes toward their parents. Raising the semantic weight moves a version toward meaning; raising β moves it toward the tree.

### Nearest neighbours

The end of `comparison.md` lists the five nearest codes to a few example codes under every variant. It's the quickest way to see what a version does, and the check no number replaces: if the neighbours don't make sense to someone who knows the industries, the metrics don't matter.

### The decision rule

When two versions or two models are compared, this rule decides whether the candidate replaces the baseline. `src/explain.py` applies it for you (section 8, step 6), and you can apply it by hand to any two columns of `comparison.md`. The three **headline metrics** are R-precision at 4 digits, R-precision at sector level, and semantic retention. Switch only if all of these hold:
1. The candidate's **semantic retention** is 0.70 or above. The cut-off is a judgement call, not a derived value: the default runs of the three small models land between 0.75 and 0.81, and the run trained on the tree alone fell to 0.52 and had plainly lost its sense of how sectors relate (section 6), so 0.70 sits between "kept most of it" and "lost it". If retention is far below 0.70, the fine-tune has overridden the model's sense of meaning (section 8, step 8, has the fix).
2. It **gains at least 0.02** on at least one of the three headline metrics.
3. It **loses no more than 0.01** on any of the three. A candidate that gains 0.04 on one and loses 0.04 on another fails here: it is a different trade-off, not an improvement.
4. Its **held-out gap** is 0.05 or less. `explain.py` computes trained comparable minus held-out for R-precision at each of the four levels (5-digit, 4-digit, 3-digit, sector) and checks the largest; `out/CATALOG.md` prints only the 4-digit gap. For `gemma`'s `hier` the largest is 0.020, at sector level (0.939 − 0.919).
5. Its **kernel min eigenvalue** is no lower than −0.00005.
6. And, checked by you: its neighbour lists (section 4 of the `explain.py` report, and the end of `comparison_vs_<baseline>.md`) look at least as sensible as the baseline's.

**What the rule can't tell you.** These metrics measure agreement with the NAICS tree and with the flat model's sense of meaning. They aren't predictive validation on your data, and `hier` was trained on the tree, so the tree metrics flatter it. Before you rely on one version in published work, check it on your own data: fit your model once with each `K` (flat, `hier`, and a plain baseline such as independent industry effects), and compare their out-of-sample prediction error by cross-validation, holding out some industries or some cells in each fold. The version that predicts held-out data best is the one to use, whatever the table above says.


## 6. Results (`gemma` preset, RTX 4070)

**Headline numbers** (6-digit codes; held-out figures in brackets):

| metric | flat | hier_path | hier_path_blend | hier_path_tune | hier |
|---|---|---|---|---|---|
| tree agreement | 0.45 | 0.52 | 0.55 | 0.60 | 0.61 |
| R-precision, 5-digit | 0.48 | 0.66 | 0.98 | 0.87 | 1.00 (1.00) |
| R-precision, 4-digit | 0.50 | 0.65 | 0.84 | 0.87 | 0.95 (0.97) |
| R-precision, 3-digit | 0.49 | 0.64 | 0.73 | 0.85 | 0.91 (0.90) |
| R-precision, sector | 0.60 | 0.72 | 0.77 | 0.90 | 0.93 (0.92) |
| parent MRR | 0.97 | 0.99 | 1.00 | 1.00 | 1.00 (1.00) |
| semantic retention | 1.00 | 0.89 | 0.81 | 0.82 | 0.77 |
| kernel min eigenvalue | −1.2e-5 | −1.1e-5 | −1.1e-5 | −8.2e-6 | −8.6e-6 |

How to read it:
- **Each layer helps.** Path text alone lifts every tree metric. Blending mostly helps the closest relatives, siblings under one 5-digit parent. Fine-tuning mostly helps the wider levels, subsector and sector. Together, `hier` puts a code's family first: its nearest neighbours are almost exactly its 5-digit siblings, and at sector level 93% of them come from its own sector, where flat manages 48% and 60%.
- **Held-out codes do as well as trained ones**, so the fine-tuned model learned the tree rather than memorizing it. The held-out 1.00 at 5 digits is partly blending's doing, not learning (section 5, "Held-out and trained comparable").
- **Most of the meaning is kept.** `hier` keeps a 0.77 rank correlation with flat on cross-sector pairs. It still knows which industries in different sectors are related, a little less sharply than flat.
- **Parent MRR is high everywhere**, even for flat (0.97), because a 6-digit code's description usually resembles its parent's. This metric separates the versions least.
- **All five similarity matrices are valid covariances** up to rounding. The smallest eigenvalues, around −0.00001, come from storing the vectors in 32-bit numbers.

**An example of the difference.** 238210 Electrical Contractors:
- Flat: slightly closer to 423610 Electrical Equipment Merchant Wholesalers (0.80) than to its subsector neighbour 238160 Roofing Contractors (0.79).
- `hier`: roofers 0.78, wholesalers 0.70.

And for 109 six-digit codes, flat's nearest other 6-digit code is in a different sector; under `hier` that happens for none.

**Choosing among the small models.** All three small presets were run with the same settings. For the full `hier` version:

| metric | `gemma` | `granite` | `harrier` |
|---|---|---|---|
| R-precision, 4-digit | **0.95** | 0.93 | 0.92 |
| R-precision, sector | **0.93** | 0.88 | 0.92 |
| semantic retention | 0.77 | **0.81** | 0.75 |
| tree agreement | 0.61 | 0.60 | 0.60 |
| hierarchical run time on the RTX 4070 | 59 min | 9 min | 12 min |

All three clear the semantic-retention bar of 0.70. Between `gemma` and `granite`, the decision rule finds no clear winner. `gemma` is ahead on 4-digit R-precision (by 0.023) and sector R-precision (by 0.042), and `granite` is ahead on semantic retention (by 0.042). Whichever is the candidate, it loses more than 0.01 on at least one headline metric, so the rule says keep the baseline either way: the two make different trade-offs. `granite` also runs about six times faster. `harrier` is behind `gemma` on all three (by 0.035, 0.002 and 0.026), so with `harrier` as the baseline the rule would switch to `gemma`. All three are kept side by side in `out/`, and `gemma` is the default: the small model that `--preset auto` picks on a card like the RTX 4070, and the baseline for `explain.py` comparisons. Semantic retention compares each model with its own flat version, so it says how much meaning survived, not whose meaning was better to start with; `src/explain.py` compares that directly (section 8, step 6 of the server walk-through). To make this table yourself: `uv run python src/evaluate.py --preset gemma --also granite harrier`.

**Choosing the semantic weight.** Fine-tuning `gemma` on the tree score alone (semantic weight 0) gives slightly better tree metrics, but semantic retention falls to 0.52: the model forgets most of what it knew about how sectors relate. Mixing in the meaning score brings that back:

| semantic weight | semantic retention | 4-digit R-precision | sector R-precision |
|---|---|---|---|
| 0 (tree only) | 0.52 | 0.98 | 0.97 |
| 0.25 (default) | 0.77 | 0.95 | 0.93 |
| 0.5 | 0.80 | 0.93 | 0.90 |

At 0.25 most of the lost meaning comes back for a small cost in tree accuracy. Going to 0.5 gains little more meaning and costs more tree accuracy. These test runs aren't kept in `out/`; to repeat one, run `uv run python src/embed_hier.py --preset gemma --semantic-weight 0.5` (it writes to `out/gemma/hier_sw0.5`) and then `evaluate.py`.

### Pictures of the vectors

Numbers say how good a version is; pictures show what it does. `uv run python src/plots.py --preset gemma` draws the figures below into `out/gemma/plots/`, together with a list of suspicious relationships (`odd_relationships.md`). The copies here come from the `gemma` run on the RTX 4070.

All but the last figure have two panels side by side, flat on the left and `hier` on the right. If you can't see the images, the paragraph under each one says what it shows.

**A 2-D map.** Each 6-digit code has 768 numbers, which can't be drawn. **t-SNE** (t-distributed stochastic neighbour embedding) is a method that places every code on a flat map so that codes which are near each other in the 768 dimensions stay near each other on the map. It keeps neighbours, not distances: the size of a cluster and the gaps between clusters mean nothing. (`1_map_pca.png` draws the same codes with **PCA**, principal component analysis, which here means plotting each code's scores on the two directions along which the vectors vary most; section 7 explains it fully. It keeps the overall layout but loses most of the detail.) In both maps every code is a dot; Manufacturing, Wholesale Trade and Retail Trade are coloured and labelled, and all other sectors are grey.

![t-SNE map of the 6-digit codes, flat and hier](docs/figures/2_map_tsne.png)

What to look for: whether each coloured sector is one smooth cloud or many small, tight clumps, and whether the sectors overlap. In flat, Manufacturing is one loose cloud, and Wholesale and Retail Trade sit mixed together between it and the rest: a wholesaler and a retailer of the same goods use the same words. In `hier`, each sector breaks into tight little clusters, its subsectors and groups, and the clusters of one sector sit together. Wholesale and Retail Trade are still neighbours, which is the meaning surviving.

**One subsector up close.** The 43 codes of 311 Food Manufacturing, placed by a PCA of just those codes, each dot labelled with its 4-digit group, and a grey line from each code to the middle of its group:

![Food Manufacturing codes by 4-digit group](docs/figures/3_zoom_311.png)

What to look for: short grey lines that don't cross mean each group's codes sit together. In flat the lines are long and cross: 3112 Grain Milling codes are scattered among 3113 Sugar and 3118 Bakeries. In `hier` each group is a short star of its own. 3119 Other Food Manufacturing stays the most spread out, and in `hier` it overlaps 3113 Sugar and Confectionery: a catch-all group has no single theme to cluster around.

**Similarity by relationship.** Every pair of 6-digit codes, grouped by how closely NAICS relates them. Each panel has five box plots of cosine similarity, left to right: different sector, same sector, same 3-digit subsector, same 4-digit group, and siblings under one 5-digit parent. Each box spans the middle half of its pairs.

![Box plots of similarity by tree relationship](docs/figures/5_by_relationship.png)

What to look for: each box should sit clearly above the one to its left; where boxes overlap, some distant pairs look closer than some close relatives. This is the clearest single picture of what the hierarchical version does. In flat the boxes climb but overlap heavily: plenty of codes in different sectors look more alike than some siblings. In `hier` the boxes are separate steps. The whiskers still overlap a little, which is where meaning overrides the tree.

**The whole similarity matrix.** All 1,012 × 1,012 similarities as a grid: rows and columns are the codes in NAICS order, thin white lines mark the sector borders, and each cell is shaded by percentile within its panel, darker for more similar (so the two panels can be compared even though their ranges differ):

![Heat maps of the similarity matrix, flat and hier](docs/figures/4_heatmap.png)

The dark squares along the diagonal are sectors; smaller dark squares inside them are subsectors. `hier` sharpens both. The dark blocks off the diagonal, strongest between 31-33 Manufacturing, 42 Wholesale and 44-45 Retail, are industries in different sectors that deal in the same goods. They are weaker in `hier` but still there.

**Text length.** The check from section 2, drawn. One panel with three lines: `gemma` flat, `gemma` `hier` and `granite` flat. The pairs from different sectors are split into ten equal-sized bins by the length of the shorter text (horizontal axis, words, log scale), and each line shows the median similarity percentile in each bin (vertical axis). A dashed line marks 50. In brackets after each line's label is the rank correlation between similarity and length.

![Similarity percentile against text length](docs/figures/6_length_bias.png)

What to look for: a flat line at 50 means length tells you nothing about similarity; a line falling to the right means short texts are rated alike, a line rising means long texts are. All three lines rise at the right: pairs where both texts are long (about 150 words or more) are rated more alike than average, by both models. Long texts share more general business vocabulary. The effect is mild (rank correlations 0.13 for `gemma` flat, 0.09 for `gemma` `hier`, 0.17 for `granite` flat) and is smallest in `gemma`'s `hier` version.

**Suspicious relationships** (`odd_relationships.md`). The script lists three kinds; this is what each turned up, and why.

- *Pairs from different sectors that rank among the most similar 1% of all pairs, where both texts are under 60 words* (short texts are where wording could fool a model). In flat these are almost all the same goods at different stages: 424460 Fish and Seafood Merchant Wholesalers and 445250 Fish and Seafood Retailers (0.89), 424810 Beer and Ale Merchant Wholesalers and 445320 Beer, Wine, and Liquor Retailers (0.88), 541110 Offices of Lawyers and 922130 Legal Counsel and Prosecution (0.84). They are real relationships that the tree splits across sectors, not mistakes. Under `hier` only two pairs pass this filter.
- *Siblings that are least alike.* In flat: 115111 Cotton Ginning against 115116 Farm Management Services (0.65), 561491 Repossession Services against 561492 Court Reporting (0.67). NAICS groups these by a broad role (support activities for farming, business support services), not by what the work is, and Cotton Ginning's text has only 7 words. In `hier` the least-alike siblings still score 0.88.
- *Codes whose nearest 6-digit code is in another sector*: 109 in flat, none in `hier`. Most are value chains again (113310 Logging next to 333120 Construction Machinery Manufacturing; 339115 Ophthalmic Goods Manufacturing next to 456130 Optical Goods Retailers). A few are artefacts of very short texts: 311830 Tortilla Manufacturing (9 words) is nearest to 115111 Cotton Ginning (7 words).

That last kind is a weakness to know about with `gemma` in particular. Given two very short texts from unrelated industries, it sometimes rates them as close: 111331 Apple Orchards (7 words) and 512132 Drive-In Motion Picture Theaters sit in its top 1% of cross-sector pairs, where `granite` and `harrier` put them near the bottom. This happens with either instruction (section 2). `hier` softens it, because the tree pulls each short code toward its own family: the four most striking pairs of this kind drop from about the 99th percentile in flat to between the 72nd and 84th in `hier`. The `explain.py` report (section 8, step 6 of the server walk-through) lists the pairs where two models disagree most, so a bigger model can be checked for the same weakness.

### Definition and examples embedded separately

**The option.** `--definition-weight 0.5` on `embed_flat.py` or `embed_hier.py` (or `DEFINITION_WEIGHT` in `config.py`) embeds each code's definition (title and description) and its examples (title and example list) as two separate texts. Then it averages the two vectors, half each, and rescales the result to length 1. Codes without examples (2 of 2,125) keep their definition vector. The runs are saved as `flat_dw0.5` and `hier_dw0.5`, next to the usual versions. For `hier_dw0.5` the model is fine-tuned exactly as for `hier` (on the whole text), and only the final vectors are made the split way. If `hier` was built first, its fine-tuned model is reused. On the work server, `DEFW=0.5 ./run_all.sh …` builds both (section 8).

**Tested with `granite`:**

| version | R-precision 4-digit | R-precision sector | semantic retention | cosine with own definition (example-heavy codes) |
|---|---|---|---|---|
| `flat` | 0.505 | 0.633 | 1.000 | 0.976 |
| `flat_dw0.5` | 0.494 | 0.627 | 0.966 | 0.989 |
| `hier` | 0.927 | 0.883 | 0.814 | 0.942 |
| `hier_dw0.5` | 0.928 | 0.893 | 0.791 | 0.953 |

The last column is the cosine between each code's vector and the vector of its definition alone, averaged over the 10% of 6-digit codes whose text is most example-heavy (examples are 88% or more of their words).

**What it shows.** The split does what it promises, but there was little to fix. The example-heavy codes move a little toward their definitions (0.976 to 0.989), and the scores barely change. The flat versions involve no training, so `flat` against `flat_dw0.5` is a clean comparison: the differences are real but small, 0.011 on 4-digit R-precision and 0.006 on sector, with semantic retention at 0.966 (the split moves the flat similarities a little away from the unsplit ones). `hier_dw0.5` was built before the reuse described above was added, so it was fine-tuned again (its own model sits in `models/hier_dw0.5-granite`), so its differences from `hier` (+0.001, +0.010 and −0.023) mix the effect of the split with the run-to-run variation of fine-tuning, which hasn't been measured. Only the drop in semantic retention is larger than 0.02. The reason so little changes is in the model. For `granite`, a code's definition vector and its examples vector already point almost the same way: their cosine has a median of 0.96, and is above 0.93 for 95% of codes, against about 0.74 for two unrelated definitions. Long example lists name the same activity many times over, so they say the same thing as the definition.

The split isn't simply "more definition" everywhere. In the plain text, the examples are one part of a single passage, so a short list is a small part of what the model reads; after the split they get half the weight, however short they are. Take 541120 Offices of Notaries: its text is 39 words, of which the examples add 4 ("Examples: notary services (Québec)."), about 10%. Split, the vector is half definition and half "Offices of Notaries. Examples: notary services (Québec).", so those four words go from about a tenth of the text to half the vector. For codes with long example lists the split works the other way and gives the definition more weight. For the median 6-digit code the examples are 68% of the words, so for most codes the split shifts weight toward the definition; for codes with short example lists it shifts weight toward the examples.

**Recommendation.** Leave it off (the default). It is there to test with the large models at work, where definition and examples might separate more. Judge it with the decision rule in section 5, against the same model's `hier`.

## 7. Using the vectors in a statistical model

There are two ways in: as a covariance matrix for industry effects (usually the better one), or as predictors.

### Reading the files

The outputs are **Parquet** files, a compact format for tables that R and Python both read. With the `gemma` preset the hierarchical version's files are in `out/gemma/hier/`, and the flat version's in `out/gemma/flat/`; other presets use their own folder name in place of `gemma`.

`similarity.parquet` has one row per code. Its first column is `naics_code`, followed by one column per code, named by the code. It covers all 2,125 codes at every level, so a dataset that mixes levels (some rows at 3 digits, some at 6) can use it as it is. Codes must be written exactly as in NAICS 2022: as text, with sectors written `31-33`, `44-45` and `48-49`. Codes from older NAICS editions need converting with a Census concordance first.

In R (tested with the `arrow` package), run from the project folder:

```r
library(arrow)
K_all <- as.data.frame(read_parquet("out/gemma/hier/similarity.parquet"))
rownames(K_all) <- K_all$naics_code
K_all$naics_code <- NULL
K_all <- as.matrix(K_all)

# the codes in your data:
my_codes <- c("311111", "311119", "445110", "541511", "541512", "23")
K <- K_all[my_codes, my_codes]
K <- (K + t(K)) / 2          # make it exactly symmetric
diag(K) <- diag(K) + 1e-4    # lets software factor K (see below)
chol(K)                      # succeeds
```

In Python: `pd.read_parquet("out/gemma/hier/similarity.parquet").set_index("naics_code")`.

`pca.parquet` holds the first 50 principal components (section 7, "As predictors" explains them) of every code: one row per code, columns `pc01` to `pc50`, and the code in `naics_code`. They were computed once, from all 2,125 codes together, when the vectors were saved. In R, `naics_code` comes back as the last column, so remove it by name:

```r
Z <- as.data.frame(read_parquet("out/gemma/hier/pca.parquet"))
rownames(Z) <- Z$naics_code
Z$naics_code <- NULL
Z <- as.matrix(Z)            # 2,125 x 50; Z["541511", ] is one industry
```

In Python: `Z = pd.read_parquet("out/gemma/hier/pca.parquet")` (the codes are already the index).

### As a covariance matrix

**The idea.** In a model with an effect for each industry, the usual random-effects prior pulls every industry toward the overall mean, which is partial pooling (Gelman and Hill 2007). Using `K` as a covariance pulls each industry toward the industries most similar to it instead. A normal prior with a similarity matrix as its covariance is a Gaussian-process prior, with `K` as the kernel (Rasmussen and Williams 2006).

**Use `K` for the shared part only, and give each industry its own part as well:**

```
u_industry = shared_industry + own_industry
shared ~ MVN(0, tau² · K)          # borrowed from similar industries
own    ~ Normal(0, sigma_own²)     # each industry's quirks, independent of the others
```

- `MVN` is the multivariate normal distribution. The diagonal of `K` is 1, so `tau²` is the variance of the shared part, and `K[i, j]` is the correlation between the shared parts of industries i and j.
- `sigma_own` is estimated from the data. A small value means the embeddings explain the industry effects well; a large one means industries differ in ways their descriptions don't capture.

**Why the own part is needed: `K` is singular by construction.** `K = V Vᵀ`, where `V` has one row per code and 768 columns (the vector length for `gemma`). So `K` has rank at most 768, however many codes it covers, and with more codes than that, some of its eigenvalues are zero. This isn't rounding: for the 1,012 six-digit codes of `gemma` `hier`, the rank is exactly 768, so 244 directions have zero variance. (In the flat version, codes with identical text also have identical vectors: a 5-digit code with a single 6-digit code under it shares that code's text.) A covariance with zero eigenvalues says some combinations of industry effects can't vary at all, so the model would force them, whatever the data say. Software can't factor it either: the file stores numbers in single precision, which turns the zeros into tiny values of either sign (the smallest is about −4e-6), and `chol(K)` fails. The own part solves both problems: each industry gets some freedom of its own, and how much is estimated, not assumed. The `1e-4` added to the diagonal in the loading code above only lets software factor `K` when you use it alone (to simulate, say); it changes each variance by 0.01%. With all 1,012 six-digit codes, `chol()` fails without it and succeeds with it.

**What separates tau, sigma_own and the noise.** If you have one observation per industry, the three variances are told apart only by `K`'s structure (the shared part is correlated across similar industries, the own part and the noise are not) and by knowing the sampling variance of each observation. The own part and the noise look alike to the model, so supply the sampling variance from your survey design or from repeated observations within industries, as the example below does. If you estimate all three freely from one number per industry, only `K`'s structure separates `sigma_own` from the noise, so expect that split to be poorly determined.

#### A worked example in R

This script uses base R and `arrow` only. It simulates industry effects from the model above for the 1,012 six-digit codes, gives each industry a random number of observations (many get none), estimates `tau` and `sigma_own` by maximizing the marginal likelihood, then computes the effects. With a Gaussian outcome, the likelihood is closed form: the industry means are multivariate normal with covariance `tau²·K + sigma_own²·I + diag(sampling variances)`. The estimates of the effects are their posterior means given the estimated variances, the same thing as the BLUP (best linear unbiased predictor) of a mixed model and the Gaussian-process posterior mean. Industries with no data still get an estimate, from their neighbours. Run it from the project folder with `Rscript`; it takes about 20 seconds.

```r
suppressPackageStartupMessages(library(arrow))
set.seed(1)

# 1. Read K and keep the 1,012 six-digit codes
read_K <- function(path) {
  S <- as.data.frame(read_parquet(path))
  codes <- S$naics_code
  K <- as.matrix(S[, codes])            # columns in the same order as the rows
  rownames(K) <- codes
  six <- codes[nchar(codes) == 6]
  K <- K[six, six]
  (K + t(K)) / 2                         # exactly symmetric
}
K <- read_K("out/gemma/hier/similarity.parquet")
n <- nrow(K)
I <- diag(n)

# 2. Simulate: industry effect u = shared + own, then unequal samples per industry
tau <- 0.5; sigma_own <- 0.2; sigma_e <- 1; mu <- 2
shared <- tau * drop(t(chol(K + 1e-4 * I)) %*% rnorm(n))   # 1e-4 jitter: K is singular
u      <- shared + rnorm(n, 0, sigma_own)
m      <- rnbinom(n, size = 1, mu = 3)                       # sample sizes, many 0s
d <- data.frame(code = rep(rownames(K), m), y = mu + rep(u, m) + rnorm(sum(m), 0, sigma_e))

# 3. Industry means and their sampling variances (sigma_e from the pooled within-industry SD)
ybar <- tapply(d$y, factor(d$code, levels = rownames(K)), mean)
seen <- m > 0
s2_e <- sum(tapply(d$y, d$code, function(v) sum((v - mean(v))^2))) / (sum(m) - sum(seen))
v_samp <- s2_e / m[seen]

# 4. Marginal likelihood of the seen means: ybar ~ N(mu, tau^2 K + sigma_own^2 I + diag(v_samp))
#    mu is profiled out by GLS; optim works on the log SDs so they stay positive
Ks <- K[seen, seen]; y <- ybar[seen]; one <- rep(1, sum(seen))
negloglik <- function(p, Ks) {
  V <- exp(2 * p[1]) * Ks + exp(2 * p[2]) * diag(sum(seen)) + diag(v_samp)
  R <- chol(V)
  a <- backsolve(R, cbind(one, y), transpose = TRUE)          # R^-T [1, y]
  mu_hat <- sum(a[, 1] * a[, 2]) / sum(a[, 1]^2)
  r <- a[, 2] - mu_hat * a[, 1]
  sum(log(diag(R))) + sum(r^2) / 2
}
fit <- optim(c(log(0.3), log(0.3)), negloglik, Ks = Ks)
est <- exp(fit$par)
cat(sprintf("estimated tau %.3f (true %.1f), sigma_own %.3f (true %.1f), sigma_e %.3f (true %.0f)\n",
            est[1], tau, est[2], sigma_own, sqrt(s2_e), sigma_e))

# 5. Posterior means (BLUP) of all 1,012 effects, including industries with no data
V  <- est[1]^2 * Ks + est[2]^2 * diag(sum(seen)) + diag(v_samp)
Vi1 <- solve(V, one); mu_hat <- sum(Vi1 * y) / sum(Vi1 * one)
C  <- est[1]^2 * K[, seen] + est[2]^2 * I[, seen]             # Cov(u, ybar_seen)
u_blup <- drop(C %*% solve(V, y - mu_hat))
u_none <- ifelse(seen, ybar - mu_hat, 0)                       # no pooling (0 if no data)
rmse <- function(e, w = TRUE) sqrt(mean((e - u)[w]^2))
cat(sum(!seen), "of", n, "industries have no data\n")
for (nm in c("no pooling", "complete pooling", "kernel BLUP")) {
  e <- switch(nm, "no pooling" = u_none, "complete pooling" = 0 * u, "kernel BLUP" = u_blup)
  cat(sprintf("%-17s RMSE %.3f   no-data industries %.3f\n", nm, rmse(e), rmse(e, !seen)))
}

# 6. Optional: mix hier and flat, K = lambda K_hier + (1 - lambda) K_flat, lambda by likelihood
K_flat <- read_K("out/gemma/flat/similarity.parquet")[rownames(K), rownames(K)]
for (lambda in c(0, 0.25, 0.5, 0.75, 1)) {
  Km <- lambda * Ks + (1 - lambda) * K_flat[seen, seen]
  cat(sprintf("lambda %.2f  -loglik %.1f\n", lambda, optim(fit$par, negloglik, Ks = Km)$value))
}
```

Output (R 4.4.1; `arrow` also prints a warning that it was built under R 4.4.3, which is harmless):

```
estimated tau 0.502 (true 0.5), sigma_own 0.217 (true 0.2), sigma_e 0.995 (true 1)
248 of 1012 industries have no data
no pooling        RMSE 0.627   no-data industries 0.408
complete pooling  RMSE 0.423   no-data industries 0.408
kernel BLUP       RMSE 0.292   no-data industries 0.318
lambda 0.00  -loglik 112.8
lambda 0.25  -loglik 106.6
lambda 0.50  -loglik 102.9
lambda 0.75  -loglik 100.3
lambda 1.00  -loglik 98.4
```

How to read it. `tau` (0.50) is the SD of the part of an industry's effect it shares with similar industries; `sigma_own` (0.22) is the SD of the part that is its own. Here the shared part dominates, so the kernel estimate cuts the error by about a third against complete pooling, and it helps the 248 industries with no data too. "No pooling" uses each industry's own mean, which is noisy with few observations; for industries with no data both it and complete pooling predict the overall mean. In a real analysis you don't know `u`, so compare methods by holding out observations instead. Step 6 is for "Which version" below: the data were simulated from `K_hier`, and the likelihood picks λ = 1 (the smallest negative log-likelihood). For a finer answer, add λ as a third parameter to `negloglik` (on the logit scale) or use a finer grid.

#### Other software

**In brms** (an untested sketch: brms isn't installed on this machine, so this hasn't been run). The own part needs a second copy of the industry column, because brms doesn't allow the same grouping column twice:

```r
d$naics_own <- d$naics_code
fit <- brm(y ~ 1 + (1 | gr(naics_code, cov = K)) + (1 | naics_own),
           data = d, data2 = list(K = K))
```

The first term is the shared part, with `sd(Intercept)` for `naics_code` as `tau`. The second is the own part, with `sd(Intercept)` for `naics_own` as `sigma_own`. Pass the jittered `K` from "Reading the files", and make sure its row and column names are the codes as they appear in `d$naics_code` and that it covers every code in the data; rows of `K` for codes not in the data can stay.

**In Stan**, write the shared part through the Cholesky factor of `K` (`shared = tau * L * z`, `z ~ normal(0, 1)`), and add `own ~ normal(0, sigma_own)`.

Packages built for models with a known relationship matrix, such as those used in animal breeding (MCMCglmm, sommer, INLA), should be able to fit the same model; none of them has been tried with these files.

**Priors.** A common default, not a rule: give `tau` and `sigma_own` half-normal priors with a scale about the size of the between-industry SD of your outcome (for example, the SD of the industry means). That keeps both on the scale of the data without fixing how the variation splits between them.

#### Data that mix levels

`K` has a row for every code, so a dataset with some 6-digit and some coarser codes works as it is. But each code has its own vector and its own effect: the model doesn't make a 4-digit code's effect the average of its 6-digit children's. They are only correlated through `K` (strongly, in `hier`). If a coarse cell aggregates the same establishments as finer cells in your data, the model counts that information twice. In that case, model at one level: aggregate everything to the coarsest level that occurs, or drop the coarse cells when their children are present.

#### Sharper fall-off

If correlations under `K` fall off too slowly (every pair stays at least 0.31 in `hier`), you can use the elementwise square `K∘K` (`K * K` in R) instead. It is still a valid covariance, because the elementwise product of two positive semidefinite matrices is positive semidefinite (the Schur product theorem). For the six-digit codes of `gemma` `hier`, `K∘K` has smallest pairwise value 0.09 and smallest eigenvalue 0.009, so it is even invertible.

### The shared floor

Every pair of NAICS codes has a similarity of at least 0.31 (`hier`) or 0.51 (`flat`), because every text describes economic activity in similar language. Under `MVN(0, tau² K)`, that floor behaves like an effect shared by all industries: the effects are positively correlated overall. If the model also has a global intercept, the two overlap and can trade off against each other. You have three options:
- accept it, keeping the intercept and checking that it's well identified (the R example above does this, and recovers `tau`);
- drop the separate intercept;
- double-centre `K`, which removes the shared part: use `H K H` with `H = I − 11ᵀ/n`, where n is the number of codes in your model (not all 2,125). This changes what `tau` means: the diagonal of `H K H` is no longer 1 (for the six-digit codes of `gemma` `hier` it averages 0.47), so `tau²` is no longer the variance of an industry's shared part. And `H K H` is singular too, so it still needs the own part or the jitter.

### A smaller, faster alternative

The information in `K` fits in far fewer numbers than it has ("How many components" at the end of this section). So instead of `K`, you can use the 50 principal components from `pca.parquet` (the matrix `Z`, one row per industry). Principal components (PCA) are new coordinates for the vectors, ordered so that the first carries the most variation across codes; "As predictors" below says more:

```
shared = Z · b,   b ~ Normal(0, tau²) for each of the 50 columns
```

This is the same model with the kernel `Z Zᵀ` in place of `K`, and it estimates 50 coefficients instead of thousands of correlated effects. Keep the own part as before. Two things to get right:

- **Use the raw scores; don't standardize them here.** The raw scores keep each component's share of the variation, so `Z Zᵀ` approximates `K` after centring (the shared floor taken out, with the intercept taking its place). Standardizing would give the 50th component as much weight as the first. In the R example, replacing `K` by `tcrossprod(Z)` for the six-digit codes gives an RMSE of 0.303 (against 0.292 with `K`) and a negative log-likelihood of 99.3 (against 98.4); with standardized columns the likelihood is worse (106.7).
- **`tau` is on a different scale from `tau` in the `K` model.** The diagonal of `Z Zᵀ` isn't 1: for `gemma` `hier` with 50 components it averages 0.33 over the six-digit codes, because centring removes the floor and 50 components leave some variation out. So an industry's shared variance is about `0.33·tau²` here, against `tau²` in the `K` model. Compare the two models through `tau²` times the average diagonal, not through `tau`.

`pca.parquet` was fitted on all 2,125 codes, so its components describe how all codes differ. If your model uses only some codes (only the six-digit ones, say), you can refit the PCA on those rows of `embeddings.npy`; in Python, `sklearn.decomposition.PCA(50).fit_transform(V[rows])` does it.

### As predictors

768 numbers per industry is far too many predictors. **Principal component analysis (PCA)** (Jolliffe 2002) replaces them with a few new columns that capture most of the variation. Component 1 is the direction along which industries differ most, component 2 the next, and so on, each uncorrelated with the others. `pca.parquet` holds the first 50 for every code (see "Reading the files"), and `pca_variance.csv` gives the share of variation each captures.

Use the first 10–20 components as ordinary covariates. Here, unlike the kernel use above, standardizing each is fine and makes one prior fit all slopes; give the slopes a regularizing prior (a tight normal, or a horseshoe). The components have no meaning a person would recognize.

### Which version

- **`hier`** if pooling should follow the official classification: for example, if estimates are published along NAICS lines, or if siblings should borrow strength from each other first. Its `K` behaves like nested same-parent, same-group and same-sector random effects, softened by meaning.
- **`flat`** if pooling should follow what industries do, across NAICS branches, as with a seasonal pattern shared by food manufacturing and food retail.
- **Both.** `K = λ·K_hier + (1 − λ)·K_flat` is also a valid covariance for any λ between 0 and 1. Estimate λ by likelihood, as in step 6 of the R example (a grid, or a third parameter), or fit each and compare with LOO or WAIC.

**Why not just nested random effects for sector, subsector, group and industry?** Nested effects use only the tree: two industries in different sectors are unrelated, however alike their work. `K` from `hier` mostly reproduces the tree, plus some similarity across sectors from meaning; `K` from `flat` pools by meaning across sectors. They also combine: you can include nested effects and a `K` term in the same model, and let the variances decide which carries the weight.

If you need a default, start with `hier`: it respects the classification your data are published in and still carries most of the meaning.

Keep one preset and one run for a whole analysis. Different models give unrelated numbers. Different GPUs give slightly different numbers for the same model, so results won't reproduce exactly.

### Placing a new description

The fine-tuned model is saved in `models/hier-<preset>/`, so it can embed text that isn't a NAICS code, such as a free-text business description, and find the codes it lands nearest to. No script does this yet; these lines do it in Python, run from the project folder (tested on the CPU with `granite`):
```python
import sys
sys.path[:0] = ["src", "."]          # find config.py and src/common.py
import numpy as np, pandas as pd
import config, common

preset = config.PRESETS["granite"]
model = common.load_model("models/hier-granite", preset)
text = "A business that roasts coffee beans and sells packaged coffee to grocery stores."
v = common.encode(model, [text], preset)[0]

V = np.load("out/granite/hier/embeddings.npy")
meta = pd.read_csv("out/granite/hier/meta.csv", dtype=str)
sims = V @ v
for i in np.argsort(-sims)[:5]:
    print(meta.naics_code[i], meta.title[i], round(float(sims[i]), 3))
```
It prints 311920 Coffee and Tea Manufacturing (0.837) first, then its 5-digit parent, then three specialty food retail codes (0.82 to 0.83). Two cautions. The new vector has had no path text and no blending, unlike the `hier` vectors it is compared with, so read the list as a ranking, not as similarities on the same scale. And use the same preset's model and vectors together.

### How many components: vector length and how much of it is used

**The length is set by the model.** Each model returns vectors of one fixed length: 768 numbers for `gemma` and `granite`, 640 for `harrier`, 4,096 for `nemotron` and 5,376 for `harrier27b`. It isn't a setting, and your hardware doesn't limit it either. Whatever the length, the similarity matrix is 2,125 × 2,125 and `pca.parquet` has 50 columns, so a statistical model sees the same sizes from every preset.

**Most of the length goes unused.** Principal components ("As predictors" above) show how many independent directions the vectors really vary in. For the 1,012 six-digit codes:

| model | vector length | flat: components for 80% / 90% / 95% of the variation | hier: components for 80% / 90% / 95% | hier: share in the first 50 |
|---|---|---|---|---|
| `gemma` | 768 | 131 / 204 / 271 | 79 / 143 / 209 | 71% |
| `granite` | 768 | 114 / 188 / 263 | 64 / 121 / 186 | 76% |
| `harrier` | 640 | 127 / 207 / 283 | 70 / 136 / 209 | 74% |

Three things follow:
- **The three models roughly agree**, to within about 20 components, though they come from different companies and one has a shorter vector. The number of directions is a property of the NAICS texts more than of the model.
- **The hierarchical version is more concentrated.** Fine-tuning and blending push the vectors toward the tree's few main splits, so 90% of the variation fits in about 120–145 components instead of about 190–205.
- **Longer vectors won't add much by themselves.** 768 numbers already leave hundreds of directions nearly empty. What a larger model could improve is *which* industries it places close together, and section 8 explains how to check that.

**The kernel's effective rank** in `comparison.md` is a different count, defined in section 5, "Kernel min eigenvalue and effective rank". It is dominated by the shared floor ("The shared floor" above), so `gemma`'s flat version, with a floor of 0.51, has an effective rank of 10, and the hierarchical version, with a floor of 0.31, has 15. Neither number is good or bad on its own.

**What this means for the models above.** The vector length caps the rank of `K`, which is why the covariance model has an own part. And since the first 50 components already hold about 70% of the hierarchical version's variation, the principal-component model gives up little.

## 8. Running it

### Commands at a glance

Run every command from inside the `naics_vectors` folder. `P` stands for a preset name (`gemma`, `harrier27b`, ...). On a server with several GPUs, put `CUDA_VISIBLE_DEVICES=3` (your GPU's number) in front of the commands that use the GPU; step 5 of the server walk-through explains why.

| command | what it does | what it writes, and where |
|---|---|---|
| `uv sync` | Installs the exact package versions, Python included. Once per machine, and after a `git pull`. | `.venv/` in the project folder |
| `uv run python src/presets.py` | Lists the presets, which fit this GPU, and what `--preset auto` would pick. | nothing (prints only) |
| `uv run python src/embed_flat.py --preset P` | Builds the flat version (section 3). | `out/P/flat/` |
| `... embed_flat.py --preset P --definition-weight 0.5` | Flat, with definition and examples embedded separately (section 6). | `out/P/flat_dw0.5/` |
| `uv run python src/embed_hier.py --preset P` | Builds the hierarchical version with all three layers (section 4). Run `embed_flat.py` first. | `out/P/hier/`, and the fine-tuned model in `models/hier-P/` |
| `... embed_hier.py --preset P --no-finetune`, `--alpha 0`, or both | Partial versions: without fine-tuning (layer 2), without blending (layer 3), or path text only. | `out/P/hier_path_blend/`, `hier_path_tune/`, `hier_path/` |
| `... embed_hier.py --preset P --semantic-weight 0.5` | Changes the share of each training target taken from meaning. | `out/P/hier_sw0.5/` |
| `... embed_hier.py --preset P --lr 1e-5` | Changes the learning rate (`lr`, or `lora_lr` for the large models). | `out/P/hier_lr1e-05/` |
| `... embed_hier.py --preset P --train-max-tokens 2048` | Cuts training texts at 2,048 tokens instead of the preset's setting. | `out/P/hier_tt2048/` |
| `... embed_hier.py --preset P --definition-weight 0.5` | Final vectors made from definition and examples separately; reuses the model from `models/hier-P/` if it's there. | `out/P/hier_dw0.5/` |
| `... embed_hier.py --preset P --name test1` | Saves under a name you choose instead of the automatic one. | `out/P/test1/` |
| `... embed_hier.py --preset P --dry-run` | Builds the training pairs, prints three, and stops: a quick check. | nothing |
| `uv run python src/evaluate.py --preset P` | Scores every version in `out/P/` (section 5). | `out/P/comparison.md` |
| `... evaluate.py --preset P --also gemma` | The same, with another preset's versions as extra columns (several names allowed). | `out/P/comparison_vs_gemma.md` |
| `uv run python src/explain.py P gemma` | Reads the numbers in plain language, with a verdict by the decision rule (section 5). | `out/P/explain_vs_gemma.md` |
| `uv run python src/plots.py --preset P --others gemma` | Draws the maps and charts of section 6. Give `--preset`: without it the script uses `gemma`. | `out/P/plots/` |
| `uv run python src/catalog.py` | Lists every set of embeddings on the machine, how it was made and its scores. | `out/CATALOG.md` |
| `uv run python src/compare_machines.py pack` | Packs every version's vectors and manifest into one file to copy, and rewrites the listing. | `results_<GPU>_<date>-<time>.tar.gz` in the project folder, and `out/CATALOG.md` |
| `uv run python src/compare_machines.py report <file>` | Compares a packed file from another machine with this machine's results (step 7 below). `--baseline granite/hier` changes the baseline. | `received/<name>/` and `received/<name>/vs_this_machine.md` |
| `./run_all.sh P 3 gemma` | Linux only: everything above for one preset on GPU 3, compared with `gemma` (step 5 below). | all of the above, plus a log in `out/logs/` |
| `PARTS=1 ./run_all.sh P 3 gemma` | Also builds the three partial versions. | `hier_path`, `hier_path_blend`, `hier_path_tune` |
| `DEFW=0.5 ./run_all.sh P 3 gemma` | Also builds the definition-and-examples versions. | `flat_dw0.5`, `hier_dw0.5` |

The `embed_hier.py` flags can be combined; the folder name then carries each suffix, for example `hier_sw0.5_tt2048`. A run with the same name as an earlier one overwrites it.

### Larger models for the Blackwell

The three small models fit a 12 GB card. Two larger models are set up for a GPU with much more memory, such as one 96 GB Blackwell card:

| preset | model | maker | size | vector length | reads up to | GPU memory | download |
|---|---|---|---|---|---|---|---|
| `nemotron` | Nemotron-3-Embed-8B | NVIDIA, built on Mistral's Ministral 3 | 8 billion parameters | 4,096 | 32,768 tokens | ~40 GB | 16 GB |
| `harrier27b` | harrier-oss-v1-27b | Microsoft, built on Google's Gemma 3 | 27 billion parameters | 5,376 | 32,768 tokens | ~80 GB | 54 GB |

"GPU memory" is the smallest card the preset's training settings are meant to fit (`min_gpu_gb` in `config.py`, which `presets.py` checks). It is a planning figure, not a measurement: "Training settings for the 96 GB card" below estimates harrier-27b's worst-case training peak at about 78 GB, give or take half, so on the first run it may not fit, and that part says what to change.

Both read every NAICS text whole, so nothing is chunked. harrier-27b ranks first among open models on the multilingual MTEB benchmark (Muennighoff et al. 2023). Nemotron is a third of the size, so it should train roughly three times faster, though that hasn't been measured. Both licences allow work use (MIT for harrier, NVIDIA's OpenMDW for Nemotron).

**Will they do better?** Not necessarily. The public benchmarks measure search, not this task, and the vector length isn't what limits these results (section 7, "How many components"). A large model can only help if it understands industry descriptions better. The decision rule in section 5 says how to judge that from the report.

**What's been tested.** The large models need too much memory for the 12 GB card, so they haven't been run end to end, and their run times are unknown. What has been checked here: both load with the installed library versions, and the code path they use (LoRA fine-tuning with an instruction prompt) was run on the small harrier model, where it learned the tree as well as a full fine-tune did: sector R-precision 0.93 and semantic retention 0.73. Expect to adjust batch sizes on the first real run (the troubleshooting table in step 8 of the server walk-through below).

**Software terms.** **CUDA** is NVIDIA's software that lets programs use the GPU. **PyTorch** is the library the scripts use for the arithmetic, and it has to be built for a CUDA version the card supports. The **driver** lets the operating system talk to the card.

**Things to know:**
- **PyTorch build.** Blackwell cards need PyTorch built for CUDA 12.8 or newer; older builds fail with "no kernel image is available". `pyproject.toml` already asks for the CUDA 12.8 build, so `uv sync` installs one that works on both machines. The driver must be version 570 or newer.
- **Fine-tuning uses LoRA.** Training every weight of a model takes about 16 bytes per weight: the weight, its gradient, and two running averages kept by the **optimizer** (AdamW, the algorithm that applies the steps). For 27 billion weights that is over 400 GB. **LoRA** (Low-Rank Adaptation; Hu et al. 2022) freezes the original weights and trains small add-on tables of a few million numbers that adjust the model's behaviour, which needs a fraction of the memory. The large presets use it automatically, with their own learning rate, `lora_lr` in `config.py`.
- **One GPU.** The scripts use exactly one GPU. On a machine with several, you choose which with `CUDA_VISIBLE_DEVICES` (step 5 of the server walk-through below).

### GPU memory and training length

The model reads up to 8,192 tokens when it makes the final vectors, but only 512 while it trains. The reason is GPU memory, which training needs far more of than encoding does.

**Encoding versus training.** To make a vector, the model passes the text through its internal stages once and keeps only the result; the working numbers of each stage can be thrown away as it goes. Training also has the backward pass (step 4 of the training step in section 4, layer 2, "How the model changes"), which works back through every stage and needs each stage's working numbers for every token. So they all stay in memory until the step is done. The memory a step needs therefore grows with *pairs per batch × tokens per text*. Call one token of one training pair a **pair-token**: a batch of 32 pairs cut at 512 tokens holds 32 × 512 = 16,384 of them.

**Padding.** The texts in a batch are made the same length, padded with filler to the longest one, because the GPU works on rectangular blocks of numbers. The **padded tokens** of a batch are what it occupies after padding, filler included, and they, not the real tokens, set the memory and time. With 32 pairs (64 texts) per batch and a quarter of the texts longer than 512 tokens, nearly every batch contains a long text, so nearly every batch is as long as the cut allows.

**Measured on the RTX 4070.** Peak GPU memory of a training step, with every text in the batch at full length (the worst case):

| model | memory saver | pairs × tokens | peak memory |
|---|---|---|---|
| `granite` | checkpointing | 8 × 512 | 1.6 GB |
| `granite` | checkpointing | 32 × 512 (the setting used) | 3.7 GB |
| `granite` | checkpointing | 32 × 1,024 | 6.5 GB |
| `granite` | checkpointing | 8 × 4,096 | 6.8 GB |
| `granite` | none | 16 × 512 | 10.5 GB |
| `gemma` | checkpointing (text part) | 8 × 512 | 4.4 GB |
| `gemma` | checkpointing (text part) | 32 × 512 (the setting used) | 9.5 GB |
| `gemma` | checkpointing (text part) | 16 × 1,024 | 9.6 GB |
| `harrier` | checkpointing | 32 × 512 (the setting used) | 3.7 GB |
| `harrier` | checkpointing | 8 × 2,048 | 4.8 GB |
| `harrier` | none | 8 × 512 | 11.6 GB |

Three things to read from it:

- **Memory follows pairs × tokens.** 32 × 1,024 and 8 × 4,096 cost about the same for `granite`, and so do 32 × 512 and 16 × 1,024 for `gemma`. Each extra pair-token costs about 0.17 MB for `granite` and 0.42 MB for `gemma`, on top of a fixed part for the model itself (about 1 and 3 GB). `harrier` grows a little faster at long lengths, because part of its attention (the step where each token weighs every other token in the text; Vaswani et al. 2017) grows with the square of the length.
- **Checkpointing is what makes it fit.** Without it, `granite` needs about 7 times as much memory per token, and `harrier` overflows the 12 GB card at only 8 × 512.
- **On the 4070, `gemma` at 32 × 512 already uses about 9.5 of 12 GB**, so a longer cut doesn't fit without a smaller batch.

**Why not a smaller batch instead.** CoSENT compares every two pairs within a batch. 32 pairs give 496 comparisons per step; 4 pairs give 6. A small batch learns the ordering from far fewer, noisier comparisons. So the batch stays at 32 and the text is cut.

**What the cut costs.** With path text and instruction counted, 589 of the 2,125 texts are over 512 tokens, 253 over 1,024, 58 over 2,048 and 3 over 4,096. The cut removes the end of a text, which is mostly the list of examples. The path, the title and the start of the description, which is where the tree information is, come first and are always kept. Across one epoch the model sees about 7.1 million tokens of text at a 512 cut, against 12.0 million with nothing cut, so it trains on about 60% of the words.

**What a longer cut costs.** Time grows with the padded tokens, not the real ones:

| cut | padded tokens per epoch | time compared with 512 |
|---|---|---|
| 512 | 11.1 million | 1× |
| 1,024 | 22.3 million | about 2× |
| 2,048 | 44.0 million | about 4× |
| 4,096 | 59.5 million | about 5× |

**Changing it.** Set `train_max_tokens` in the preset's block in `config.py`, or for one run: `uv run python src/embed_hier.py --preset gemma --train-max-tokens 2048`. That run is saved as `hier_tt2048`, next to the usual `hier`, so the two can be compared in `comparison.md`. Whether a longer cut gives better vectors hasn't been tested. My guess is that it changes little, because the cut texts keep their path and title, but that is a guess. The next part gives the settings that fit the 96 GB Blackwell.

**When the GPU runs out of memory.** On Linux, the run stops with "CUDA out of memory" (step 8 says what to change). On Windows, a training run that doesn't fit in the card's memory usually doesn't stop with an error. Windows quietly moves the overflow into ordinary RAM, and every step becomes many times slower. That happened twice with EmbeddingGemma 2. Training all its weights, image and audio parts included, overflowed by about 20 GB. Once those parts were frozen, training without gradient checkpointing overflowed by even more, because its audio part refuses checkpointing and had switched it off for the whole model. The working settings freeze the image and audio parts (`freeze` in `config.py`) and turn checkpointing on for the text part only (`grad_checkpointing: "text"`). If training is ever unexpectedly slow, run `nvidia-smi`: if the memory in use is close to the card's total, lower `train_batch` for the preset.

#### Training settings for the 96 GB card

The part above explains why training texts are cut, and measures the memory a training step needs on the 12 GB RTX 4070. Memory depends on the model and the settings, not on how fast the card is, so those measurements carry over to the Blackwell: memory ≈ fixed part + cost per pair-token × pairs × tokens. Leaving about 10 GB free for CUDA itself and for safety, about 85 GB is usable. All figures below are the worst case, with every text in a batch at full length; a real run peaks there only when a batch holds a long text, so it may use less.

| preset | setting now | on the 96 GB card | estimated peak | training time compared with now |
|---|---|---|---|---|
| `granite` | 32 × 512 | 32 × 4,096 | about 23 GB | about 5× |
| `gemma` | 32 × 512 | 32 × 4,096 | about 58 GB | about 5× |
| `harrier` | 32 × 512 | 32 × 4,096 | about 45 GB (rough) | about 5× |
| `nemotron` | 16 × 1,024 | 16 × 2,048 | about 55 GB (rough) | about 2× |
| `harrier27b` | 8 × 1,024 | keep 8 × 1,024 | about 78 GB (rough) | 1× |

How to read the table:

- **pairs × tokens** is `train_batch` × `train_max_tokens` in `config.py`.
- **4,096 tokens is nearly the whole text.** Only 3 of the 2,125 texts are longer (see above), so for the three small models the cut stops mattering.
- **Time** grows with the padded tokens per epoch (the table above). A cut at 4,096 means about 5 times the training time of a cut at 512, whatever the card.
- **How sure these are.** The `granite` and `gemma` figures extend a straight line through measured points, so they should be within about 10%. `harrier`'s attention grows faster than a straight line at long lengths, so its figure is rougher. The two large models couldn't be measured on 12 GB. Their figures scale the small `harrier`'s measured cost per token up by model width and depth, so treat them as ±50%. The current large-model settings sit near those estimates' limits, which is why they aren't raised further.
- **If harrier-27b runs out of memory.** With ±50%, its 78 GB could be well over the 85 GB usable. If the first run stops with "CUDA out of memory" during fine-tuning, halve `train_batch` from 8 to 4 in its block of `config.py` (the server walk-through shows how to edit the file) and rerun. If that still fails, also set `train_max_tokens` to 512. Each halving roughly halves the part of memory that grows with pair-tokens; the model's own weights (about 54 GB in 16-bit) stay.
- **Checkpointing off.** On the big card you could turn gradient checkpointing off (`grad_checkpointing: False`) to train faster (checkpointing adds up to about 30% more computation; on the RTX 4070, lesson 4 of the course measured 146 s without it against 154 s with it). Without it, `granite` costs about 7 times as much memory per token: 32 × 512 needs about 20 GB and 32 × 2,048 about 77 GB. Leave it on if you also lengthen the cut. `gemma`'s audio part can't be checkpointed anyway ("When the GPU runs out of memory" above).

**Trying it.** Run the longer cut as an experiment next to the usual result, and compare the two:
```
CUDA_VISIBLE_DEVICES=3 uv run python src/embed_hier.py --preset gemma --train-max-tokens 4096
uv run python src/evaluate.py --preset gemma
```
This writes `out/gemma/hier_tt4096`, and `comparison.md` gets a column for it. Watch `nvidia-smi` in a second terminal during the first minutes. If the memory in use nears the card's total, go back to the window running the command and stop it with `Ctrl-c`, then try 2,048. If the longer cut gives better numbers by the decision rule in section 5, make it the default by changing `train_max_tokens` in `config.py`.

### Step by step on the work server (RHEL, one of its Blackwell GPUs)

This assumes a Linux server (RHEL 9 or 10) with internet access, where you log in and run commands directly. Everything runs on one GPU, which you choose. The commands go into a terminal on the server.

#### Before you start

- **Logging in from Windows.** Windows 10 and 11 include `ssh`, which opens a terminal on another machine. In PowerShell on your PC, type `ssh user@server` (your user name, the server's name or address). The first time, answer `yes` to trusting the server, then give your password. Every command below goes into that window; `exit` logs off.
- **tmux.** A run takes hours, and logging off stops the programs in an ordinary terminal. **tmux** keeps them running. `which tmux` should print a path such as `/usr/bin/tmux`; if it says "no tmux", ask the administrators to install it, or use the `nohup` form in step 5.
- **No Hugging Face token.** None of the five models is gated on Hugging Face, the site they download from, so they download without an account.
- **Editing a file on the server.** Settings are changed in `config.py` with `nano`, a simple editor that runs in the terminal: `nano config.py`. Move with the arrow keys; `Ctrl-w` searches (type `harrier27b`, Enter, to jump to that preset's block). For example, to halve harrier-27b's training batch, change this line in its block:
  ```
          "max_tokens": 16384, "batch": 2, "train_batch": 8, "train_max_tokens": 1024,
  ```
  to this:
  ```
          "max_tokens": 16384, "batch": 2, "train_batch": 4, "train_max_tokens": 1024,
  ```
  Keep the quotes, colons and commas as they are. To save, press `Ctrl-o`, then Enter to accept the file name. Press `Ctrl-x` to leave nano.

**1. Pick a free GPU.**
```
nvidia-smi
```
This lists the GPUs, numbered from 0. Pick one with almost no memory in use and no processes listed, and remember its number; the examples below use `3`. The driver version at the top must be 570 or higher; if it's older, ask the administrators to update it.

**2. Get the code.** Both repos are private: the owner (GitHub user `kerr14333`) has to add your GitHub account as a collaborator first, and GitHub needs to know who you are. The simplest way is the GitHub CLI (`gh auth login`, then follow its prompts). Alternatively, use a personal access token as the password when `git clone` asks. Clone both into the same folder:
```
mkdir -p ~/naics && cd ~/naics
git clone https://github.com/kerr14333/naics_descriptions
git clone https://github.com/kerr14333/naics_vectors
cd naics_vectors
```
The project is now in `~/naics/naics_vectors` (`~` is your home folder). The rest of this walk-through assumes that path. The input data, `naics_2022.csv`, comes with the `naics_descriptions` clone; `config.py` (`DATA`) looks for it in the folder next to `naics_vectors`, which is why both go in the same folder.

**3. Install.**
```
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv sync
echo 'export CUDA_DEVICE_ORDER=PCI_BUS_ID' >> ~/.bashrc
source ~/.bashrc
CUDA_VISIBLE_DEVICES=3 uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
If your home folder is small (check with `df -h ~`), do step 4 first, and also run `echo 'export UV_CACHE_DIR=/path/to/big/disk/uv_cache' >> ~/.bashrc` and `source ~/.bashrc` before `uv sync`: the PyTorch download alone is several GB, and uv keeps a copy in its cache (`~/.cache/uv` by default). The project's `.venv` lives inside the project folder, so on a small home folder clone into the big disk instead of `~/naics`.

The first line installs uv, a Python installer, in your home folder; no administrator rights needed. `uv sync` then installs the exact package versions this project needs into a `.venv` folder inside it, Python included. The `echo` line makes CUDA number the GPUs the way `nvidia-smi` does (step 5 explains). The last line should print `True` and the name of GPU 3.

**4. Put the model downloads on the big disk.** Models download on first use (54 GB for harrier-27b) into `~/.cache/huggingface`, and home folders on servers are often small. Point the download folder at the big disk instead, and make it permanent:
```
echo 'export HF_HOME=/path/to/big/disk/hf_cache' >> ~/.bashrc
source ~/.bashrc
```
Replace `/path/to/big/disk` with a real folder you can write to; `df -h` lists the disks and their free space.

**5. Run it inside tmux.**
```
tmux new -s naics
cd ~/naics/naics_vectors
./run_all.sh harrier27b 3 gemma
```
The first line opens a tmux window named `naics` for the run. The three words after `./run_all.sh` are:

- `harrier27b`, the preset to build (any name from `uv run python src/presets.py`);
- `3`, the number of the GPU to use, from step 1 (0 if you leave it out);
- `gemma`, an optional small preset to compare it with. It is built first, but only if `out/gemma/hier/embeddings.npy` doesn't exist yet, so a later run for Nemotron reuses it (well under an hour on a Blackwell card when it is built).

Then it builds harrier-27b's flat and hierarchical versions, scores them, writes the reports, and packs the results (step 7). Everything it prints also goes to a log in `out/logs/`, named after the preset, GPU and start time, for example `harrier27b-gpu3-20261214-0930.log`.

**Which GPU the scripts see.** `run_all.sh` sets `CUDA_VISIBLE_DEVICES=3`, which hides every other GPU from the scripts. Inside them, the chosen card is therefore the only one, and it is called device 0; that is why the test in step 3 asks for `get_device_name(0)`. Left alone, CUDA numbers the cards fastest first, which can differ from the order `nvidia-smi` shows, so "3" could land on someone else's card. `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes CUDA use `nvidia-smi`'s numbering. `run_all.sh` sets it itself; for commands you type by hand, the line added to `~/.bashrc` in step 3 sets it.

**Leaving and coming back.**

- To leave it running: press `Ctrl-b`, then `d`. You can log off.
- To come back later: `tmux attach -t naics`.
- To stop the run: attach, then press `Ctrl-c`. `Ctrl-c` only reaches the program in the tmux window you are looking at.
- Without tmux: `nohup ./run_all.sh harrier27b 3 gemma > run.log 2>&1 &` starts it in the background, and it keeps going after you log off. To stop it, find the number of its `python` process with `ps -u $USER -f | grep python` and type `kill` followed by that number; `run_all.sh` then stops too.

**Watching progress.** From any terminal on the server (for instance a second `ssh` window), `ls out/logs/` shows the log's name, and `tail -f out/logs/harrier27b-gpu3-20261214-0930.log` shows its last lines and adds new ones as they come. Press `Ctrl-c` to stop watching; that ends only `tail`, not the run. During fine-tuning the log shows a progress bar like this one, from a `gemma` run on the RTX 4070:
```
 55%|#####5    | 188/340 [28:47<24:49,  9.80s/it]
```
It means step 188 of 340, 28:47 so far, about 24:49 to go, 9.8 seconds a step. How long the large models take is unknown, so read the estimate off this bar after a few dozen steps, when the "to go" figure has settled. Fine-tuning has 10,873 pairs, so the bar counts 1,360 steps for `harrier27b` (8 pairs a step) and 680 for `nemotron` (16). Encoding shows a similar bar labelled `Batches:`. A finished run ends with a line like:
```
=== done Mon Dec 14 18:02:11 EST 2026. Read first: out/harrier27b/explain_vs_gemma.md
```
If the log ends anywhere else, the run stopped with an error: the lines just above say what went wrong (step 8).

**Other runs.**

- To try Nemotron afterwards, on the same GPU: `./run_all.sh nemotron 3 gemma`. `gemma` isn't rebuilt.
- To also build the versions with definition and examples embedded separately (section 6), put `DEFW=0.5` in front: `DEFW=0.5 ./run_all.sh harrier27b 3 gemma`. They are saved as `flat_dw0.5` and `hier_dw0.5` and reuse the fine-tuned model, so they add minutes, not hours.
- Running `./run_all.sh` again for the same preset repeats every step from the start, fine-tuning included; finished steps are redone and their results overwritten. Only the downloads and the comparison preset are not repeated.

**Running one step again.** After changing a setting, you often need only the hierarchical step, not the whole script. For harrier-27b on GPU 3:
```
CUDA_VISIBLE_DEVICES=3 uv run python src/embed_hier.py --preset harrier27b
uv run python src/evaluate.py --preset harrier27b
uv run python src/evaluate.py --preset harrier27b --also gemma
uv run python src/explain.py harrier27b gemma
CUDA_VISIBLE_DEVICES=3 uv run python src/compare_machines.py pack
```
The last four lines refresh `comparison.md`, `comparison_vs_gemma.md`, `explain_vs_gemma.md`, `out/CATALOG.md` and the packed file; without them the reports still describe the old run. `pack` rewrites `out/CATALOG.md` itself, so `src/catalog.py` is needed only if you don't pack. Run them inside tmux too: they take minutes, the fine-tuning hours.

**6. Read the report and decide.** Open `out/harrier27b/explain_vs_gemma.md` first (`less out/harrier27b/explain_vs_gemma.md`, `q` to quit, or copy it home). `run_all.sh` writes it with `src/explain.py`, which reads the numbers for you. It has six parts:

1. **Verdict.** The decision rule from section 5, with the large model as the candidate and the small one as the baseline, checked line by line: a yes or no for each check and an overall recommendation.
2. **The numbers, in words.** Each headline metric for both models, with what it means ("of each code's nearest neighbours, 95.6% are in its 4-digit group").
3. **Sector by sector.** Where the large model got better or worse. A model can win overall and lose in the sectors your data are about.
4. **Codes that changed most.** The codes the large model places much better or much worse, with both models' nearest neighbours. Read a few and ask whether the changes make sense to you.
5. **Meaning across sectors.** Pairs of industries from different sectors that one model calls very close and the other doesn't. This is where a model that understands industries better should show it, and the only part where your judgement is the test.
6. **Vector shape and cost.** Vector length, how many directions the vectors use (section 7, "How many components"), and how long each run took.

If any check fails, keep the small model; it's cheaper to rerun and its results are in this guide. The full side-by-side numbers are in `out/harrier27b/comparison_vs_gemma.md`. To make the report again, or for another pair of presets: `uv run python src/explain.py harrier27b gemma`.

**7. Use the results.** For modelling you need, from the version you chose (for example `out/harrier27b/hier/`), `similarity.parquet`, `pca.parquet`, and `manifest.json`, which records the model, settings and machine that made them. Use them on the server, or copy the whole folder to your PC: in PowerShell on the PC, `scp -r user@server:~/naics/naics_vectors/out/harrier27b/hier .` copies it into the folder you are in. The fine-tuned model in `models/` is only needed to embed new text later.

`run_all.sh` also writes two things at the end:

- **`out/CATALOG.md`**, a listing of every set of embeddings on the machine: what each one is, how it was made (model, layers, settings, GPU, date, minutes), its scores, and where its files are. It's written for someone who wasn't there, so it's the thing to send a colleague. To write it again at any time: `uv run python src/catalog.py`.
- **`results_<GPU>_<date>-<time>.tar.gz`** in the project folder: every version's vectors (`embeddings.npy`), manifest, code list and held-out list, plus the listing. It doesn't hold the parquet files; copy those as above if you need them. It takes about 5 MB per version for the small models and 45 MB for harrier-27b. To make it again: `uv run python src/compare_machines.py pack`. Each pack makes a new file stamped with the date and time, so nothing is overwritten.

**Copy it home.** "Home" means the PC where the RTX 4070 results were made, with its own `naics_vectors` folder. In PowerShell on that PC, go to the folder and copy the file from the server:
```
cd path\to\naics_vectors
scp user@server:~/naics/naics_vectors/results_*.tar.gz .
```
The `.` at the end means "here". Then run:
```
uv run python src/compare_machines.py report results_<GPU>_<date>-<time>.tar.gz
```
with the file's real name (`ls results_*` shows it). This unpacks the file into `received/<name>/` and writes `received/<name>/vs_this_machine.md`, with three parts:

1. **Every set of embeddings** from both machines, scored here the same way, in one table.
2. **The same run on both machines.** For each model and version made with the same settings in both places (for example `gemma/hier`), how closely the similarities agree and how far the scores moved. Two GPUs never do the arithmetic in exactly the same order, so even the same run differs slightly. Flat versions should agree almost perfectly. Fine-tuned ones drift more, and score differences under 0.02 are noise.
3. **Each work run against a home baseline**, `gemma/hier` unless you choose another with `--baseline granite/hier`, judged by the decision rule in section 5.

If your PC has no results of its own, parts 2 and 3 are skipped, and part 1 still lists everything in the file. The received files stay out of git (`.gitignore`), and nothing in `out/` is touched.

**8. If something goes wrong:**

| what you see | what to do |
|---|---|
| `uv: command not found` | Run `source ~/.local/bin/env`, or open a new terminal. |
| `git clone` asks for a password and refuses it | GitHub needs a personal access token, not your password, or use `gh auth login` first. |
| `torch.cuda.is_available()` prints `False` | Check the GPU number in step 1, and that `nvidia-smi` works. If it does, the driver may be older than 570. |
| "no kernel image is available for execution on the device" | PyTorch is too old for Blackwell. Run `uv sync` again inside the project folder; don't install torch any other way. |
| "CUDA out of memory" while encoding | In `config.py`, find the preset's block and halve `"batch"`. Run the same command again. |
| "CUDA out of memory" while fine-tuning | Halve `"train_batch"` in the preset's block. If it still fails, also halve `"train_max_tokens"`. Then rerun the hierarchical step and the follow-on commands ("Running one step again" in step 5). |
| Another process appears on your GPU in `nvidia-smi`, or training is much slower than the progress bar first showed | Someone else is using the card. Stop the run (`Ctrl-c` in its tmux window), pick another free GPU, and rerun. |
| "No space left on device" | The model download filled your home folder. Do step 4, then free the space with `rm -rf ~/.cache/huggingface`. This deletes every model downloaded so far, with no undo; they download again into the new folder on the next run. |
| A warning about `apply_yarn_scaling` (Nemotron) | Expected; it doesn't stop the run. |
| Semantic retention far below 0.70 | In `config.py`, raise `"semantic_weight"` to 0.5, or lower `"lora_lr"` to 5e-5, then rerun the hierarchical step and the follow-on commands ("Running one step again" in step 5). |
| The run stopped partway (logged out without tmux, server restarted) | Run the same `./run_all.sh` command again. It starts from the beginning, and results are overwritten cleanly. |

To see the log of an earlier run: `ls out/logs/`, then `less out/logs/<file>` (press `q` to quit).

## 9. How the code works

Here is the code in the order it runs, so you can read it, change it or check it. Every snippet is copied from the code; docstrings and some lines are left out, and a line `...` marks each gap. A comment on the first line names the file and function. The snippets use numpy (arrays), pandas (data frames), PyTorch and the sentence-transformers library (which loads, runs and trains the models). You don't need to know the last two: the text says what each of their calls does.

### The files and how they call each other

| file | what it does | run it? |
|---|---|---|
| `config.py` | every setting: the data path, the model presets, the fine-tuning settings | no, edit it |
| `src/common.py` | the pieces every script shares: the NAICS tree, the text for each code, loading the model, `encode()`, saving the outputs | no |
| `src/embed_flat.py` | version 1: one text per code, one vector per text | yes |
| `src/embed_hier.py` | version 2: path text, then fine-tuning (`src/finetune.py`), then blending | yes |
| `src/finetune.py` | the training pairs, their targets and the training run | no, `embed_hier.py` calls it |
| `src/evaluate.py` | every metric in section 5, for every version on disk | yes |
| `src/explain.py` | reads two models' results and says in words which is better | yes |
| `src/plots.py` | the pictures in section 6 | yes |
| `src/presets.py` | lists the presets and which ones fit your GPU | yes |
| `src/catalog.py` | lists every set of embeddings on disk, how each was made and how it scores (`out/CATALOG.md`) | yes |
| `src/compare_machines.py` | packs one machine's results into a file, and compares a received file with this machine's results | yes |
| `run_all.sh` | runs all of the above in order on the work server | yes |

### Python you will meet in the snippets

Python counts positions from 0, so the first row is row 0 and `tree.index["11"]` is 0. Add 1 when you carry a position into R.

**Watch out for negative positions.** In Python `x[-1]` is the *last* element and `x[-2]` the one before it. In R, `x[-1]` drops the *first* element. So `titles[-1]` in `path_texts` below means "the last title so far".

| Python | meaning | R |
|---|---|---|
| `A @ B` | matrix product | `A %*% B` |
| `x[-1]` | the last element | `x[length(x)]` |
| `x[::-1]` | the list reversed | `rev(x)` |
| `x[:1]`, `x[1:]` | first element; everything after the first | `x[1]`, `x[-1]` |
| `x.pop()` | removes the last element from the list itself | `x <- head(x, -1)` |
| `if parent:` | true unless `parent` is `""`, `0`, `None` or an empty list or dict. Sectors have parent `""`, so this means "if the code has a parent" | `if (nzchar(parent))` (R needs an explicit test) |
| `a or b` | `a` if it counts as true (as above), otherwise `b`. It returns a value, not TRUE/FALSE: `(hi - lo) or 1.0` is 1.0 when `hi == lo` | `if (a != 0) a else b` |
| `a if cond else b` | one value or the other | `if (cond) a else b` |
| `[f(c) for c in codes if ok(c)]` | a list built by a loop, with an optional filter | `lapply(Filter(ok, codes), f)` |
| `sum(s == 0 for s in scores)` | the same loop without brackets (a generator), fed straight to a function: here, count the zeros | `sum(scores == 0)` |
| `"; ".join(x for x in (a, b) if x)` | glue the non-empty strings together with `"; "` between them | `paste(Filter(nzchar, c(a, b)), collapse = "; ")` |
| `zip(a, b)` | walks two lists side by side, one pair at a time, stopping at the shorter | `Map(function(x, y) ..., a, b)` |
| `for a, b in pairs:` | each element is a pair; unpack it into two names | `for (p in pairs) { a <- p[[1]]; b <- p[[2]] }` |
| `for _, row in df.iterrows():` | loop over data-frame rows. Each step gives (row label, row); `_` is the usual name for a part you don't use | `for (i in seq_len(nrow(df))) { row <- df[i, ] }` |
| `f"{title} Examples: {examples}."` | an f-string: text with values pasted in | `paste0(title, " Examples: ", examples, ".")` |
| `f"{dw:g}"`, `f"{x:.2f}"` | `:g` writes a number in its shortest form (0.5 as `0.5`, 0.00001 as `1e-05`); `:.2f` gives two decimals | `format(dw)`, `sprintf("%.2f", x)` |
| `{c: i for i, c in enumerate(codes)}` | a dict (R's named list) from code to position; `enumerate` gives (position, element) | `setNames(seq_along(codes) - 1, codes)` |
| `d[k]`, `d.get(k, default)` | `d[k]` stops with an error if `k` is missing; `d.get(k, default)` returns `default` instead (`None` if not given) | `d[[k]]` (gives `NULL` when missing) |
| `texts[a]` with `a = "311111"` | indexing with a code string means `texts` is a dict keyed by code; with a whole number it would be a list position | `texts[["311111"]]` |
| `w[:, None]` | turns a vector of n numbers into an n × 1 column, so `M * w[:, None]` multiplies row i of `M` by `w[i]` | `M * w` (R recycles down the columns) |
| `key[:, None] == key[None, :]` | compares every element with every other: an n × n TRUE/FALSE table | `outer(key, key, "==")` |
| `S[mask]`, `V[mask]` | the elements, or for a matrix the rows, where the TRUE/FALSE array `mask` is TRUE | `S[mask]`, `V[mask, ]` (note the comma: R's `V[mask]` would not pick rows) |
| `X.sum(axis=1)` | sum along each row: one value per row (`axis=0` is down each column) | `rowSums(X)` |
| `np.where(R > 0)[0]` | positions where a condition holds | `which(R > 0)` (positions from 1) |
| `lambda c: tree.parent[c]` | a small unnamed function | `function(c) tree$parent[[c]]` |
| `x.copy()` | a separate copy, so changing it leaves `x` alone | (R copies automatically) |
| `spearmanr(a, b).statistic` | the correlation from a result object | `cor(a, b, method = "spearman")` |

A "vector of length 1" in this guide means a vector whose norm (its length as an arrow, `sqrt(sum(v^2))`) is 1, not a vector with one element.

Two names are reused for different things. `depth` is a code's level in the tree (`tree.depth`), but in `r_precision` it is the family level being scored and in `lca_matrix` it is the table being built. `weight` is a chunk's token count in `encode`, but the blend weight β in `blend_with_ancestors`.

### The two main scripts

The `main()` of `embed_flat.py` does three things:

```python
# src/embed_flat.py, main()
    # 1. One text per code.
    df, tree = common.load_data(args.data)
    dw = args.definition_weight

    # 2. One vector per text (or per definition and per example list, averaged).
    print(f"loading {model_name}")
    model = common.load_model(model_name, preset, common.pick_dtype(preset["dtype"]))
    if dw is None:
        vecs = common.encode(model, common.flat_texts(df), preset)
    else:
        vecs = common.encode_split(model, common.flat_texts(df, "definition"),
                                   common.flat_texts(df, "examples"), preset, dw)

    # 3. Save vectors, similarity table, PCA and a record of the settings.
    name = "flat" if dw is None else f"flat_dw{dw:g}"
    common.save_outputs(vecs, df, common.out_dir(args.preset, name), {
```

`embed_hier.py` adds the three layers of section 4. Its `main()`, without the argument handling and the branch that reuses an earlier fine-tuned model:

```python
# src/embed_hier.py, main()
    # Layer 1: texts that start with the ancestors' titles.
    df, tree = common.load_data(args.data)
    texts = common.path_texts(df, tree)
    text_of = dict(zip(df["naics_code"], texts))
    ...
    elif tune:
        ...
        model = common.load_model(model_name, preset, dtype)
        flat_vecs = None
        if settings["semantic_weight"]:
            flat_vecs = load_flat_vectors(args.preset, model_name, len(tree.codes))
            if flat_vecs is None:
                print("no matching flat vectors in out/; encoding flat texts with the untrained model")
                flat_vecs = common.encode(model, common.flat_texts(df), preset)
        model, holdout = finetune.finetune(model, tree, text_of, preset, settings,
                                           config.MODELS / f"{name}-{args.preset}", flat_vecs)
    else:
        print(f"loading {model_name}")
        model = common.load_model(model_name, preset, common.pick_dtype(preset["dtype"]))

    if args.definition_weight is None:
        vecs = common.encode(model, texts, preset)
    ...
    # Layer 3: blend each code with its ancestors.
    vecs = common.blend_with_ancestors(vecs, tree, args.alpha)

    folder = common.out_dir(args.preset, name)
    ...
    common.save_outputs(vecs, df, folder, {
```

What goes in and out of each call, for the `gemma` preset (d, the vector length, is 768 for `gemma` and `granite` and 640 for `harrier`):

| call | takes | gives |
|---|---|---|
| `common.load_data(args.data)` | path to `naics_2022.csv` | `df`: data frame of 2,125 rows, every column text; `tree`: the `Tree` |
| `common.path_texts(df, tree)` | `df`, `tree` | `texts`: list of 2,125 strings |
| `dict(zip(df["naics_code"], texts))` | codes, `texts` | `text_of`: dict, code → text (what `finetune` calls `texts`) |
| `load_flat_vectors(...)` | preset name, model id, 2,125 | `flat_vecs`: float32 array 2,125 × d, or `None` |
| `finetune.finetune(...)` | model, `tree`, `text_of`, settings, `flat_vecs` | the trained model and `holdout`, a set of 101 code strings |
| `common.encode(model, texts, preset)` | list of 2,125 strings | `vecs`: float32 array 2,125 × d, each row of length 1 |
| `common.blend_with_ancestors(vecs, tree, args.alpha)` | `vecs`, `tree`, β | float32 array 2,125 × d |
| `common.save_outputs(vecs, df, folder, {...})` | `vecs`, `df`, settings | the files below; inside it, `sim = vecs @ vecs.T` is 2,125 × 2,125 |

**Row order is the same everywhere.** `load_data` keeps the CSV's row order; `tree.codes` is the code column in that order and `tree.index[code]` is the code's row number in it (from 0). `texts`, `vecs`, `embeddings.npy` and `meta.csv` all follow it: row i belongs to `tree.codes[i]`, from `11` (row 0) to `928120` (the last). `blend_with_ancestors` visits the codes in a different order but writes each result back to the code's own row.

**Where `flat_vecs` comes from.** Only when the semantic weight is not 0. `load_flat_vectors` reads `out/<preset>/flat/embeddings.npy`, but only if that folder's `manifest.json` names the same model and the file has 2,125 rows. Otherwise the script encodes the flat texts on the spot with the model before training, which takes a few minutes; that is why you run `embed_flat.py` first.

### Choosing the model: `resolve_preset`

Every script starts by turning `--preset` into a preset name and its settings from `config.py`. With `--preset auto` (the default), it measures the GPU and takes the first preset in `config.AUTO_ORDER` that fits:

```python
# src/common.py, resolve_preset()
    memory = gpu_memory_gb()
    if name == "auto":
        fitting = [p for p in config.AUTO_ORDER if config.PRESETS[p]["min_gpu_gb"] <= memory + 0.5]
        # +0.5 so a card that reports a little under its advertised size still counts
        if not fitting:
            sys.exit(f"no preset fits this GPU ({gpu_name()}, {memory:.0f} GB); "
                     f"pass --preset NAME to try one anyway")
        name = fitting[0]
```

`AUTO_ORDER` lists the biggest models first, so a 96 GB card gets `harrier27b` and a 12 GB card gets `gemma`. A preset is a plain Python dictionary. The one for Gemma:

```python
# config.py, PRESETS
    "gemma": {
        "model": "google/embeddinggemma-2",
        "about": "Google EmbeddingGemma 2, ~270M-parameter text part, 768 numbers, reads 8,192 tokens; Apache-2.0",
        "min_gpu_gb": 12, "download_gb": 1.5,
        "prompt": "document",  # "title: none | text: " (least length bias of its prompts; GUIDE section 2)
        "max_tokens": 8192, "batch": 8, "train_batch": 32, "train_max_tokens": 512,
        "grad_checkpointing": "text",  # text part only: the audio part refuses it
        "lora": False, "dtype": "auto", "save_finetuned": True,
        # Only the text part is trained; the image and audio parts stay frozen, so they need no training memory.
        "freeze": ["vision_tower", "audio_tower", "embed_vision", "embed_audio"],
    },
```

"How to add a model" below explains each key.

### The NAICS tree: `load_data` and `Tree`

`load_data` reads `naics_2022.csv` with every column as text (so `"311111"` stays a string and empty cells become `""`) and builds a `Tree` from the `parent_code` column. The tree stores each code's parent, children, title and depth (sector 1, 3-digit 2, 4-digit 3, 5-digit 4, 6-digit 5). Everything else is computed from those. The two methods used most:

```python
# src/common.py, class Tree
    def ancestors(self, code: str) -> list[str]:
        """The codes above this one, sector first. 311111 -> [31-33, 311, 3111, 31111]."""
        out = []
        parent = self.parent[code]
        while parent:
            out.append(parent)
            parent = self.parent[parent]
        return out[::-1]

    def lineage(self, code: str) -> list[str]:
        """Ancestors plus the code itself, sector first."""
        return self.ancestors(code) + [code]

    def lca_depth(self, a: str, b: str) -> int:
        """Depth of the lowest common ancestor: how far down the two lineages agree.
        Two 6-digit siblings -> 4 (their 5-digit parent); different sectors -> 0."""
        n = 0
        for x, y in zip(self.lineage(a), self.lineage(b)):
            if x != y:
                break
            n += 1
        return n
```

`lca_depth` walks down both lineages from the sector and counts the levels where they agree. For 311111 (Dog and Cat Food) and 311119 (Other Animal Food) it returns 4: same sector, same 311, same 3111, same 31111. For 311111 and 445110 (Supermarkets) it returns 0. Sectors are compared by code, not by their first two digits, because a sector such as 31-33 covers three 2-digit prefixes.

### The text for each code: `strip_template`, `body_text`, `path_texts`

Section 2 explains why the standard opening of each description is cut. The code is one regular expression (a pattern that matches text) and one function:

```python
# src/common.py
TEMPLATE_OPENING = re.compile(
    r"^(?:This|The)\s+(?:U\.S\.\s+industry|industry\s+group|industry|subsector|[\w ,'&()-]+?\s+sector)"
    r"\s+comprises:?\s+"                                    # "This industry comprises "
    r"(?:establishments\s+(?:primarily\s+)?engaged\s+in\s+)?"   # "establishments primarily engaged in "
    r"(?:one\s+or\s+more\s+of\s+the\s+following:\s*)?"        # "one or more of the following: "
)


def strip_template(description: str) -> str:
    """The description without its standard opening, starting with a capital letter.
    "This industry comprises establishments primarily engaged in manufacturing mattresses."
    becomes "Manufacturing mattresses." Descriptions that don't start that way are unchanged."""
    rest = TEMPLATE_OPENING.sub("", description, count=1)
    return rest[:1].upper() + rest[1:] if rest else description
```

In the pattern, `\s+` means one or more spaces, `(?:...)` groups alternatives separated by `|`, a `?` after a group makes it optional, and `[\w ,'&()-]+?` means any run of letters, spaces and that punctuation (the sector's name). Read the pattern line by line. The first line matches "This U.S. industry", "This industry group", "The Manufacturing sector" and the like; the second matches "comprises"; the third and fourth are optional (the `?` after each group) and match "establishments primarily engaged in" and "one or more of the following:". `^` means the match must start at the first character, so nothing in the middle of a description is touched.

`body_text` then builds the flat text from the title, the cleaned description and the examples:

```python
# src/common.py
def body_text(row, part: str = "all") -> str:
    title = f"{row['title']}."
    definition = f"{title} {strip_template(row['description'])}"
    examples = "; ".join(x for x in (row["index_entries"], row["canada_examples"]) if x)
    if part == "definition":
        return definition
    if part == "examples":
        return f"{title} Examples: {examples}." if examples else ""
    return f"{definition} Examples: {examples}." if examples else definition
```

Normally `part` is `"all"` and the function returns the whole text. The other two parts are for embedding the definition and the examples separately (section 6, `--definition-weight`).

For 311111 the description starts "This U.S. industry comprises establishments primarily engaged in manufacturing dog and cat food from ingredients, such as grains, ...", and the text the model reads starts:

```text
Dog and Cat Food Manufacturing. Manufacturing dog and cat food from ingredients, such as grains, oilseed mill products, and meat products. Examples: Animal feed mills, dog and cat, manufacturing; ...
```

`flat_texts` calls `body_text` for every row, and `path_texts` (layer 1 of the hierarchical version) calls it too and puts the ancestors' titles in front. Both pass `part` on:

```python
# src/common.py
def flat_texts(df: pd.DataFrame, part: str = "all") -> list[str]:
    """Texts for the flat version: each code's own words, nothing about the tree.
    `part` as in body_text."""
    return [body_text(row, part) for _, row in df.iterrows()]
```

```python
# src/common.py, path_texts()
    out = []
    for _, row in df.iterrows():
        body = body_text(row, part)
        if not body:
            out.append("")
            continue
        titles = []
        for ancestor in tree.ancestors(row["naics_code"]):
            title = tree.title[ancestor]
            # NAICS often gives a level the same title as its parent (3111 and 31111 are
            # both "Animal Food Manufacturing"); write each title only once.
            if not titles or titles[-1] != title:
                titles.append(title)
        # The code's own title starts body_text, so don't repeat it at the end of the path.
        if titles and titles[-1] == row["title"]:
            titles.pop()
        path = " > ".join(titles)
        out.append(f"{path} > {body}" if path else body)
    return out
```

(`if not body:` catches the empty examples text of a code without examples, which stays empty rather than becoming a bare path.) For 311111 that gives:

```text
Manufacturing > Food Manufacturing > Animal Food Manufacturing > Dog and Cat Food Manufacturing. Manufacturing dog and cat food from ...
```

**To change the text the model reads**, edit `body_text`: both versions build on it. To change only the hierarchical version's path, edit `path_texts`. Rerun both `embed_flat.py` and `embed_hier.py` afterwards.

### From texts to vectors: `encode`

`encode` is where the model runs. Most of the function handles texts longer than the model's window (section 2 has a worked example). First it works out how many tokens of text fit, after the start and end markers (special tokens) and the instruction:

```python
# src/common.py, encode()
    prompt_name = preset.get("prompt")
    prompt = model.prompts[prompt_name] if prompt_name else ""
    window = preset["max_tokens"] - 2 - len(tokenizer.encode(prompt, add_special_tokens=False))
    step = window - config.CHUNK_OVERLAP  # each chunk starts this many tokens after the last
```

Then it makes one list of everything to encode. A short text goes in whole. A long one is cut into pieces of `window` tokens, each starting `step` tokens after the previous one, so neighbouring pieces share `CHUNK_OVERLAP` tokens (64, set in `config.py`). For every piece it records which text it came from (`owner`) and how many tokens it holds (`weight`):

```python
        if len(token_ids) <= window:  # short text: one chunk, the text itself
            chunks.append(text)
            owner.append(i)
            weight.append(max(len(token_ids), 1))
            continue
        n_split += 1
        for start in range(0, len(token_ids), step):
            piece = token_ids[start:start + window]
            chunks.append(tokenizer.decode(piece))  # back to text for model.encode
            owner.append(i)
            weight.append(len(piece))
            if start + window >= len(token_ids):  # this chunk reached the end of the text
                break
```

(`max(..., 1)` gives an empty text a weight of 1 rather than 0, so it still gets a vector.)

**Worked example.** Take a window of 500 tokens of text, so `step` = 500 − 64 = 436, and a text of 1,200 tokens. `range(0, 1200, 436)` offers starts 0, 436, 872. The loop makes three pieces:

| start | tokens (Python, from 0) | same in R (from 1) | `weight` |
|---|---|---|---|
| 0 | 0 to 499 | 1 to 500 | 500 |
| 436 | 436 to 935 | 437 to 936 | 500 |
| 872 | 872 to 1,199 | 873 to 1,200 | 328 |

After the third piece, 872 + 500 ≥ 1,200, so the loop stops. Each pair of neighbours shares 64 tokens (436 to 499, and 872 to 935).

One call to the model turns every piece into a vector of length 1. The pieces of each text are then added up, each times its weight, and the sum is rescaled to length 1:

```python
    chunk_vecs = model.encode(chunks, prompt_name=prompt_name, batch_size=preset["batch"],
                              normalize_embeddings=True, show_progress_bar=True,
                              convert_to_numpy=True).astype(np.float32)

    out = np.zeros((len(texts), chunk_vecs.shape[1]), dtype=np.float32)
    weights = np.array(weight, dtype=np.float32)[:, None]  # column, so it scales whole rows
    np.add.at(out, np.array(owner), chunk_vecs * weights)
    return normalize_rows(out)
```

`np.add.at(out, owner, x)` adds row k of `x` to row `owner[k]` of `out`; it is the one-line form of a loop over the pieces. A toy case with three texts and four pieces of 2 numbers each, where text 1 was cut in two:

| piece k | `owner[k]` | `weight[k]` | chunk vector |
|---|---|---|---|
| 0 | 0 | 5 | (1, 0) |
| 1 | 1 | 3 | (0, 1) |
| 2 | 1 | 1 | (0.6, 0.8) |
| 3 | 2 | 4 | (1, 0) |

`out` becomes row 0 = (5, 0), row 1 = 3·(0, 1) + 1·(0.6, 0.8) = (0.6, 3.8), row 2 = (4, 0), and `normalize_rows` turns these into (1, 0), (0.156, 0.988) and (1, 0). In R the same sum is `rowsum(chunk_vecs * weight, owner)`. Dividing by the total weight would give a weighted average, but the last line rescales to length 1 anyway, and that gives the same direction.

With an 8,192-token window (`gemma` and `granite`) only two NAICS texts need cutting; the script prints this as `tokens per text: median 259, max 13113; 2 of 2125 texts split into chunks (2127 chunks in all)` for `gemma` flat. The code matters more for models whose window is 512 tokens.

### Fine-tuning: `src/finetune.py`

`finetune()` runs four steps; the module's docstring lists them. **Held-out codes.** `choose_holdout` sets aside 10% of the 6-digit codes (101 of 1,012), drawn with a fixed seed from codes that have siblings. **Pairs.** `build_pairs` pairs every code that isn't held out with its parent, two siblings, a cousin, a code from another subsector of the same sector and two random codes, never repeating a pair:

```python
# src/finetune.py, build_pairs()
    for code in train:
        parent = tree.parent[code]  # "" for sectors
        if parent and want["parent"]:
            add(code, parent)
        if parent:
            siblings = [s for s in tree.children[parent] if s != code]
            for s in pick(siblings, want["sibling"]):
                add(code, s)
```

(The cousin, same-sector and random pairs follow the same pattern; `want` holds the counts from `config.FINETUNE["pairs"]`.)

**Targets.** Each pair gets the similarity the model should learn: three parts tree (Wu-Palmer, section 4) to one part meaning (`semantic_weight` 0.25 in `config.FINETUNE`) (the flat version's cosine similarity, rescaled so the least similar pair is 0 and the most similar is 1):

```python
# src/finetune.py, target_scores()
    tree_sim = [tree.wu_palmer(a, b) for a, b in pairs]
    s = settings["semantic_weight"]
    if not s or flat_vecs is None:
        return tree_sim
    cos = [float(flat_vecs[tree.index[a]] @ flat_vecs[tree.index[b]]) for a, b in pairs]
    lo, hi = min(cos), max(cos)
    span = (hi - lo) or 1.0  # guard against dividing by zero if every pair scores the same
    meaning = [(c - lo) / span for c in cos]  # rescaled: least similar pair 0, most similar 1
    return [(1 - s) * t + s * m for t, m in zip(tree_sim, meaning)]
```

`Tree.wu_palmer` is `2 * lca_depth(a, b) / (depth[a] + depth[b])`: 0.8 for two 6-digit siblings, 0 for codes in different sectors. `flat_vecs[tree.index[a]]` finds code `a`'s row, which works because of the shared row order described above.

**Training.** Before training, the parts of the model that are not trained are frozen, so the GPU keeps no training state for them. For Gemma that is everything but the text part:

```python
# src/finetune.py, finetune()
    frozen = preset.get("freeze", [])
    if frozen:
        for name, param in model.named_parameters():
            if any(f".{part}." in f".{name}." for part in frozen):
                param.requires_grad = False
```

Every weight in the model has a name such as `model.audio_tower.layers.3.weight`; a weight is frozen when one of the `freeze` entries appears in its name as a whole part (the dots on both sides stop `audio_tower` from also matching, say, `audio_tower2`). The pairs and targets made above (`code_pairs` and `scores` inside `finetune()`; `pairs` is the same list under its name inside `target_scores`) then become a table with the texts, and the sentence-transformers library's trainer does the rest. Here `texts` is the dict `text_of` from `embed_hier.py`, so `texts[a]` looks up code `a`'s path text:

```python
    dataset = Dataset.from_dict({
        "sentence1": [texts[a] for a, _ in code_pairs],
        "sentence2": [texts[b] for _, b in code_pairs],
        "score": scores,
    })
    ...
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=dataset,
                                         loss=losses.CoSENTLoss(model))
    trainer.train()
```

`args` (left out above) holds the settings from `config.FINETUNE` and the preset: learning rate, batch size (`train_batch`), one pass through the pairs, 16-bit arithmetic, the seed. `CoSENTLoss` is the scoring rule from section 4: it penalizes the model whenever a pair with a higher target gets a lower cosine similarity than a pair with a lower target.

### Blending: `blend_with_ancestors`

```python
# src/common.py, blend_with_ancestors()
    if weight == 0:
        return vecs.copy()
    blended = np.zeros_like(vecs)
    # Sorting by depth guarantees every parent is blended before its children need it.
    for code in sorted(tree.codes, key=lambda c: tree.depth[c]):
        i = tree.index[code]
        v = vecs[i].copy()
        parent = tree.parent[code]
        if parent:  # sectors have no parent and keep their own vector
            v += weight * blended[tree.index[parent]]
        blended[i] = v / np.linalg.norm(v)
    return blended
```

Sectors come first, then 3-digit codes, and so on down, so when a 6-digit code is reached its parent already carries the grandparent, which carries the great-grandparent. `weight` here is the blend weight β: `BLEND_WEIGHT` in `config.py` (0.5), or `--alpha` on the command line. Because of the rescaling to length 1 at each level, the shares are not exact halves: for 311111 the code itself carries about 0.66 of the result, the parent 0.22 and the grandparent 0.08 (section 4, layer 3).

### Saving: `save_outputs`

Both scripts end here. The similarity table is one matrix product, because the vectors have length 1:

```python
# src/common.py, save_outputs()
    sim = vecs @ vecs.T
    ...
    eigenvalues = np.linalg.eigvalsh(sim.astype(np.float64))
    ...
    pca = PCA(n_components=k, random_state=config.SEED)
    components = pca.fit_transform(vecs)
```

The smallest eigenvalue goes into `manifest.json` as the check from section 1 that the matrix is a valid covariance matrix. The PCA components are the predictors of section 7.

### The output files and how to read them in R

Each run writes one folder, `out/<preset>/<version>/`, such as `out/gemma/hier/` (README.md, "Where the outputs go", has the same list). All rows are in the shared order above. Tested in R 4.4.1:

| file | holds | read in R |
|---|---|---|
| `embeddings.npy` | the vectors, float32, 2,125 × d | `reticulate::import("numpy")$load(path)` gives a 2,125 × 768 numeric matrix; point `reticulate::use_python()` at the project's `.venv` Python first |
| `meta.csv` | code, title, level and parent code, one row per vector | `read.csv(path, colClasses = "character")`, so codes stay text and a sector's parent is `""` |
| `similarity.parquet` | the 2,125 × 2,125 cosine similarities, plus a `naics_code` column (the last column when read in R) | `arrow::read_parquet(path)`; section 7, "Reading the files", turns it into a matrix |
| `pca.parquet` | the first 50 principal components, `pc01` to `pc50`, plus `naics_code` | `arrow::read_parquet(path)` |
| `pca_variance.csv` | the share of variance each component explains | `read.csv(path)` |
| `manifest.json` | how the folder was made (below) | `jsonlite::fromJSON(path)` |
| `holdout.txt` | fine-tuned versions only: the 101 held-out codes, one per line | `readLines(path)` |

`manifest.json` records the settings passed in by the script and details of the machine. In `out/gemma/hier/manifest.json`: `version` (`"hier"`), `preset`, `model` (the Hugging Face id), `data` (the CSV path), `layers` (path text, fine-tune, blend weight), `finetune` (the whole `config.FINETUNE` block as used), `max_tokens`, `chunk_overlap`, `run_minutes` (58.9), `created`, `rows` (2125), `dim` (768), `data_sha256_16` (a fingerprint of the CSV, so you can tell whether two runs used the same data), `gpu`, `torch`, `python`, `similarity_min_eigenvalue` (−8.6e−06, rounding error around 0) and `pca_variance_top10` (0.416, the share of variance in the first 10 components). Runs made with the current code also record `definition_weight`, and for hierarchical versions `lora` and `train_max_tokens`.

### Measuring: `src/evaluate.py`

`evaluate.py` loads every folder under `out/<preset>/` that holds `embeddings.npy` and computes the section 5 metrics on the 1,012 six-digit codes. It first builds a 1,012 × 1,012 table of common-ancestor depths, comparing code prefixes instead of calling `Tree.lca_depth` half a million times:

```python
# src/evaluate.py, lca_matrix()
    keys = [np.array([tree.sector(c) for c in codes])]
    keys += [np.array([c[:n] for c in codes]) for n in (3, 4, 5, 6)]
    depth = np.zeros((len(codes), len(codes)), dtype=np.int8)
    for key in keys:
        depth += key[:, None] == key[None, :]  # True where row code and column code agree
    return depth
```

`key[:, None] == key[None, :]` compares every code with every other code at once and gives a True/False table; adding five of them (sector, 3, 4, 5 and 6 digits) counts the levels at which each pair agrees. For the codes 311111, 311119 and 445110 the result is:

| | 311111 | 311119 | 445110 |
|---|---|---|---|
| 311111 | 5 | 4 | 0 |
| 311119 | 4 | 5 | 0 |
| 445110 | 0 | 0 | 5 |

The two pet-food codes agree on sector, 311, 3111 and 31111 (4); the supermarket shares nothing with them (0); each code agrees with itself on all five levels, a diagonal the metrics ignore. Every metric is then a short function of the similarity table `S` and this depth table. R-precision, for example:

```python
# src/evaluate.py, r_precision()
    related = lca >= depth            # related[i, j]: do codes i and j share that ancestor?
    np.fill_diagonal(related, False)  # a code is not its own relative
    S = S.copy()
    np.fill_diagonal(S, -np.inf)      # and not its own neighbour
    nearest_first = np.argsort(-S, axis=1)  # each row: other codes, most similar first
    R = related.sum(axis=1)           # number of relatives of each code
    result = np.full(len(S), np.nan)
    for i in np.where(R > 0)[0]:
        top_R = nearest_first[i, :R[i]]       # the code's R nearest neighbours
        result[i] = related[i, top_R].mean()  # share of them that are relatives
    return result
```

Here `depth` is the family level being scored (4 = same 5-digit parent, 1 = same sector), not a code's own depth. A toy run with four codes and a made-up similarity table:

| | 311111 | 311119 | 311211 | 445110 |
|---|---|---|---|---|
| 311111 | 1 | 0.9 | 0.5 | 0.6 |
| 311119 | 0.9 | 1 | 0.4 | 0.3 |
| 311211 | 0.5 | 0.4 | 1 | 0.7 |
| 445110 | 0.6 | 0.3 | 0.7 | 1 |

311211 is Flour Milling, in 311 but not in 3111. At depth 2 (family: the same 3-digit subsector, 311), 311111 has R = 2 relatives (311119 and 311211); its 2 nearest codes are 311119 (0.9) and 445110 (0.6), so it scores 1/2 = 0.5. 311119's two nearest are 311111 and 311211, a score of 1. 311211's nearest are 445110 and 311111, 0.5. 445110 has no relatives in 311, so it gets NaN. `r_precision(S, lca, 2)` returns `[0.5, 1.0, 0.5, nan]`, and the report shows the mean without the NaN, 0.667. At depth 4 it returns `[1.0, 1.0, nan, nan]`: the pet-food codes are each other's nearest, and the other two codes have no 5-digit siblings in this toy set.

And semantic retention:

```python
# src/evaluate.py, semantic_retention()
    upper = np.triu_indices(len(S), 1)
    cross_sector = lca[upper] == 0
    return spearmanr(S[upper][cross_sector], S_flat[upper][cross_sector]).statistic
```

`np.triu_indices(n, 1)` picks each pair once (the upper triangle of the table, without the diagonal), so `lca[upper]` is a long vector with one depth per pair; `lca[upper] == 0` keeps the pairs from different sectors.

### Reading the results for you: `src/explain.py` and `src/plots.py`

`explain.py` imports `evaluate.py` and runs the same metric functions on two presets, so its numbers always match `comparison.md`. Its verdict is the decision rule of section 5, written as constants at the top of the file:

```python
# src/explain.py
MIN_RETENTION = 0.70  # semantic retention below this means meaning was lost: never switch
MIN_GAIN = 0.02       # a gain smaller than this is within run-to-run noise
MAX_LOSS = 0.01       # a drop bigger than this on a headline metric counts as losing
MAX_HELDOUT_GAP = 0.05  # held-out codes may score at most this much below trained ones
HEADLINE = ["R-precision 4-digit", "R-precision sector", "semantic retention"]
```

`HEADLINE` names the metrics the gains and losses are measured on. Change any of them there if you settle on a different rule. `plots.py` also reuses `evaluate.lca_matrix`, and uses scikit-learn's `PCA` and `TSNE` for the maps. Neither script changes any file in `out/<preset>/<version>/`; they only read them.

### How to add a model

A new model needs only a new entry in `config.PRESETS`; every script takes its `--preset` choices from that dictionary. Copy the preset closest in size and change what differs. The keys, as the comments at the top of `config.py` define them:

| key | meaning |
|---|---|
| `model` | the Hugging Face model id, or a local folder (for offline machines) |
| `about` | one line shown by `src/presets.py` |
| `min_gpu_gb` | GPU memory needed to fine-tune it with these settings; `auto` uses it to decide what fits |
| `download_gb` | size of the download, for information |
| `prompt` | the name of the instruction put in front of every text, from the model's own list, or `None` |
| `max_tokens` | the most tokens read at once; longer texts are chunked. May be set below the model's own limit (`harrier` reads 32,768 but is set to 16,384) |
| `batch` | texts encoded at once; lower it if encoding runs out of GPU memory |
| `train_batch` | training pairs per step; lower it if fine-tuning runs out of memory |
| `train_max_tokens` | texts are cut to this length during training only |
| `grad_checkpointing` | `True` saves training memory at about 30% more time; `"text"` applies it to the text part only, and is written for EmbeddingGemma 2's layout, so use `True` or `False` for other models |
| `lora` | `True` trains small add-on tables instead of every weight (the large models) |
| `freeze` | optional list of model parts left out of training, such as image and audio parts |
| `save_finetuned` | keep the fine-tuned model in `models/` (needed only to embed new text later) |
| `dtype` | number format for the weights: `"auto"` (bf16 if the GPU supports it, else fp16, or fp32 on CPU), or `"bf16"`, `"fp16"`, `"fp32"` |

**Choosing `prompt`.** List the instructions the model offers (this downloads the model the first time):

```text
uv run python -c "from sentence_transformers import SentenceTransformer; print(SentenceTransformer('MODEL_ID', device='cpu').prompts)"
```

EmbeddingGemma 2 lists 20, such as `query` and `document` (`document` is `title: none | text: `). `granite` lists `query` and `document`, both empty strings, so its preset says `None`. Pick the instruction meant for comparing texts by meaning or for documents, as the model card advises; section 2 shows how the choice was tested for Gemma.

**`AUTO_ORDER`.** If `--preset auto` should be able to pick the new model, add its name to `config.AUTO_ORDER`, which runs from the largest model to the smallest; `auto` takes the first one that fits. A preset left out of the list can still be run with `--preset NAME`.

**Test it in this order:**

1. `uv run python src/presets.py`: the new preset is listed, with "fits" yes or no for this GPU.
2. `uv run python src/embed_flat.py --preset NEW`: read the `tokens per text: ...` line. If many texts are split into chunks, the window is short. Then check that `out/NEW/flat/manifest.json` shows a `similarity_min_eigenvalue` near 0 and the `dim` you expect.
3. `uv run python src/embed_hier.py --preset NEW --dry-run`: builds the training pairs, prints a line such as `fine-tune: 10873 pairs, 101 held-out 6-digit codes; ...` and three example pairs with their texts, and stops before loading the model.
4. The full `embed_hier.py --preset NEW`, then `evaluate.py --preset NEW --also gemma` to compare it with `gemma` (section 5).

**Changing the training pairs or the hold-out share.** These live in `config.FINETUNE`: `pairs` sets how many pairs of each kind each code gets (parent, sibling, cousin, same sector, random), `holdout` the share of 6-digit codes kept out (0.10), and `epochs`, `lr` and `semantic_weight` the training run. Only `--lr`, `--semantic-weight`, `--train-max-tokens` and `--definition-weight` add a suffix to the output folder's name, so a run with changed `pairs` or `holdout` overwrites `out/<preset>/hier/` unless you pass `--name`. Run with `--dry-run` first to see the new pair count. With `holdout` set to 0 nothing is held out and `comparison.md` has no held-out rows.

### Running everything: `run_all.sh`

On the work server `run_all.sh` calls the scripts above in this order: `presets.py` (to show which presets fit), then, if you named a preset to compare with and it hasn't been built, `embed_flat.py` and `embed_hier.py` for that one; then `embed_flat.py` and `embed_hier.py` for your preset, `evaluate.py`, `plots.py`, and, with a comparison preset, `evaluate.py --also` (which adds that preset's results as extra columns of the same table) and `explain.py`; last, `compare_machines.py pack`, which writes `out/CATALOG.md` and the `results_*.tar.gz` file to copy home. Everything the scripts print goes to one log file per run in `out/logs/`. Section 8 shows how to start it.

## 10. Glossary

| term | meaning |
|---|---|
| ablation | Switching off one part of a method to see what that part contributes. |
| AdamW | The optimizer used here: it sizes each weight's step from running averages of its recent gradients and shrinks the weights slightly each step (Loshchilov and Hutter 2019). |
| attention | The step inside a model where each token's numbers are updated from every other token's; its cost can grow with the square of the text length (Vaswani et al. 2017). |
| batch | A group handled at once: `batch` texts per call when encoding (8 for `gemma`), `train_batch` pairs per training step (32 for `gemma`). |
| BERT | An influential 2018 text model from Google whose 512-token window became a common limit for later models (section 2). |
| bf16, fp16, fp32 | Ways of storing numbers in 16 or 32 bits. 16-bit is faster and uses half the memory, with enough precision for this work. |
| blend weight β | How much of the parent's blended vector is added to each code's vector in layer 3: 0.5 (`BLEND_WEIGHT`, or `--alpha`; `weight` inside `blend_with_ancestors`). |
| BLUP | Best linear unbiased predictor: a mixed model's estimate of each random effect, shrunk toward the mean, or with `K` as the covariance toward similar industries. |
| chunk | A piece of a long text, short enough for the model's context window (section 2). |
| context window | The most tokens a model reads at once: 8,192 for EmbeddingGemma 2. |
| CoSENT | The loss used for fine-tuning. It penalizes the model when a pair with a higher target gets a lower cosine similarity than a pair with a lower target. |
| cosine similarity | How closely two vectors point the same way, from -1 to 1. Read it as a ranking. |
| cousin | A code whose parent is a sibling of this code's parent: same grandparent, different parent. |
| covariance kernel | A similarity matrix used as the covariance of effects in a statistical model. |
| CUDA | NVIDIA's software that lets programs run arithmetic on the GPU. |
| `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER` | Settings that pick which GPUs a program sees, and make CUDA number them as `nvidia-smi` does (section 8). |
| depth | A code's level in the tree: root 0, sector 1, 3-digit 2, 4-digit 3, 5-digit 4, 6-digit 5. |
| dot product | Multiply two vectors element by element and add (`sum(a * b)` in R); for vectors of length 1 it equals cosine similarity. |
| double-centring | Subtracting row and column means from a similarity matrix (and adding back the overall mean) so it describes differences between the codes in your model (section 7). |
| driver | The program that lets the operating system use the GPU. |
| dtype | The number format of an array or of the model's weights: the saved vectors are float32; a preset's `dtype` picks bf16, fp16 or fp32 for the model. |
| effective rank | exp of the entropy of the eigenvalues' shares of their total: roughly how many directions the similarity matrix uses (section 5; Roy and Vetterli 2007). |
| eigenvalue | The variance along one independent direction of a covariance matrix. A valid one has none below zero. |
| embedding | The vector a model produces for a text; also the act of producing it. |
| epoch | One pass through all the training pairs; fine-tuning here does one. |
| fine-tuning | Training an already-trained model a little more, on a specific task. |
| frozen weights | Weights that training leaves unchanged, so they need no gradient or optimizer memory: for `gemma`, the image and audio parts. |
| Gaussian process | A prior under which any set of effects is jointly normal, with a kernel such as `K` as the covariance (section 7; Rasmussen and Williams 2006). |
| GPU | Graphics card. It does the heavy arithmetic. |
| gradient checkpointing | Saving memory during training by recomputing intermediate results instead of storing them. |
| gradient descent | Fitting by repeated small steps in the direction that lowers the loss fastest; fine-tuning uses a variant of it (section 4). |
| gradient | For each weight, the direction of change that would reduce the loss. |
| Gram matrix | The matrix of dot products between every pair of a set of vectors. Always positive semidefinite. |
| headline metrics | The three numbers the decision rule looks at: R-precision at 4 digits, R-precision at sector level, and semantic retention (section 5). |
| held-out codes | The 101 six-digit codes (10% of 1,012, all with siblings) kept out of every training pair, to test whether fine-tuning learned a general rule; listed in `holdout.txt`. |
| held-out gap | Trained comparable minus held-out R-precision; a large gap means fine-tuning memorized the training codes (section 5). |
| Hugging Face | A public online library of models, from which models download. |
| instruction, prompt | A short text the model puts in front of every text to say what the vector is for (`title: none \| text: ` for `gemma`); named by the preset's `prompt`, from the model's list `model.prompts` (section 2). |
| jitter | A tiny number added to a matrix's diagonal so a singular (or rounding-damaged) similarity matrix becomes invertible (section 7). |
| L2-normalize | Rescale a vector to length 1, keeping its direction. |
| learning rate | The size of each training step: 0.00002 when every weight is trained, 0.0001 with LoRA (`config.FINETUNE`, or `--lr`). |
| LoRA | Low-Rank Adaptation: fine-tuning small add-on tables instead of every weight, to save memory. |
| loss | A single number measuring how wrong the model is. Training makes it smaller. |
| lowest common ancestor | The deepest code on both codes' lineages: the 5-digit parent for two 6-digit siblings, the root for codes in different sectors. Its depth is what `lca_depth` returns. |
| marginal likelihood | The likelihood of the data with the random effects integrated out; maximizing it estimates τ and σ in the R example (section 7). |
| MRR | Mean reciprocal rank: the average of 1/rank of the right answer. 1.0 means always first. |
| nano | A simple text editor in the terminal: Ctrl-o saves, Ctrl-x quits (section 8). |
| nearest neighbour | The other code with the highest cosine similarity to a given code; its R nearest neighbours are the R highest. |
| neural network, model | A long chain of arithmetic with millions of adjustable weights that turns text into a vector. |
| open model | A model whose weights anyone can download and run on their own machine, under the licence on its model card. |
| optimizer | The algorithm that turns gradients into weight changes (AdamW here). |
| overfitting | Memorizing the training examples instead of learning the general pattern. |
| padded tokens | The tokens a batch holds after every text in it is padded to the length of the longest; training time grows with these, not with the real count (section 8). |
| pair-token | One token of one training pair; fine-tuning memory grows with pairs per step × tokens per text (section 8). |
| Parquet | A compact file format for tables, readable from R (`arrow`) and Python (`pandas`). |
| PCA | Principal component analysis: a few uncorrelated columns that capture most of the variation in many columns. The first 50 are saved in `pca.parquet`. |
| positive semidefinite (PSD) | The property a covariance matrix must have. Gram matrices always have it. |
| preset | A named bundle of settings in `config.py`, one per model: `gemma`, `granite`, `harrier`, `nemotron`, `harrier27b`, or `auto` to pick one that fits the GPU. |
| PyTorch | The library that does the arithmetic on the GPU. |
| R-precision | For one code and one family level (the other 6-digit codes sharing its 5-digit, 4-digit, 3-digit or sector ancestor), R is the size of that family, and the score is the share of the code's R nearest 6-digit neighbours that belong to it (section 5). |
| root | An imaginary code at depth 0 above all the sectors; the lowest common ancestor of codes in different sectors. |
| Schur product | Element-by-element product of two matrices (`K * K` in R); the product of two PSD matrices is PSD (section 7). |
| semantic retention | How well a variant keeps the flat version's ordering of pairs from different sectors. |
| semantic weight | The share of each pair's fine-tuning target taken from the flat version's similarity rather than the tree: 0.25 (`semantic_weight`, or `--semantic-weight`). |
| sentence-transformers | The Python library that loads embedding models, turns texts into vectors (`model.encode`) and trains them (`SentenceTransformerTrainer`) (Reimers and Gurevych 2019). |
| shared floor | The similarity every pair of codes has at least (0.31 in `hier`, 0.51 in `flat`), because all the texts describe economic activity in similar language (section 7). |
| sibling | A code with the same parent as this one. |
| Spearman correlation | A correlation computed on ranks. |
| special tokens | Markers the model adds to every input, such as start and end; they take 2 tokens of the window in `encode`. |
| ssh, scp | Log in to a server from your PC (`ssh`), and copy files between them (`scp`); both come with Windows 10 and 11 (section 8). |
| t-SNE | A method that places high-dimensional points on a 2-D map so that near neighbours stay near; distances between far-apart groups mean little (section 6; van der Maaten and Hinton 2008). |
| tmux | A terminal program that keeps a job running on the server after you disconnect (section 8). |
| token | The unit a model reads: a word or part of a word, about three-quarters of a word on average. |
| tokenizer | The part of a model that splits text into tokens. |
| tree agreement | The Spearman correlation, over all pairs of 6-digit codes, between cosine similarity and the depth of the pair's lowest common ancestor (section 5). |
| variant, version | One set of vectors for a preset, in its own folder `out/<preset>/<version>/`: `flat`, `hier`, or a partial version (`hier_path`, `hier_path_blend`, `hier_path_tune`) with some layers of section 4 switched off. |
| vector | A list of numbers: 768 per NAICS code with `gemma`; the length depends on the model. |
| VRAM | The GPU's own memory. |
| warmup | Ramping the learning rate up from 0 over the first steps of training: the first 10% here (`warmup_ratio`). |
| weight decay | A small pull of every weight toward 0 at each step, like a ridge penalty; AdamW supports it, and this project leaves it at its default of 0. |
| weights, parameters | The adjustable numbers inside a model. |
| Wu-Palmer similarity | Tree closeness: 2 × depth of the lowest common ancestor ÷ (depth of a + depth of b). |

## 11. References

Citations in the text give the author and year; the full entries are below.

- Chen, T., Xu, B., Zhang, C. and Guestrin, C. (2016). Training deep nets with sublinear memory cost. arXiv:1604.06174. *(Gradient checkpointing.)*
- Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*, 4171–4186.
- Gelman, A. and Hill, J. (2007). *Data Analysis Using Regression and Multilevel/Hierarchical Models*. Cambridge University Press. *(Partial pooling.)*
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L. and Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *International Conference on Learning Representations (ICLR)*.
- Jolliffe, I. T. (2002). *Principal Component Analysis*, 2nd ed. Springer.
- Kalamkar, D. et al. (2019). A study of BFLOAT16 for deep learning training. arXiv:1905.12322.
- Loshchilov, I. and Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations (ICLR)*. *(AdamW.)*
- Manning, C. D., Raghavan, P. and Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. Chapter 8 covers R-precision and other ranking measures.
- Micikevicius, P. et al. (2018). Mixed precision training. *International Conference on Learning Representations (ICLR)*.
- Muennighoff, N., Tazi, N., Magne, L. and Reimers, N. (2023). MTEB: Massive text embedding benchmark. *Proceedings of EACL 2023*, 2014–2037.
- Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. *(Kernels as covariance matrices.)*
- Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of EMNLP-IJCNLP 2019*, 3982–3992. *(The sentence-transformers library.)*
- Roy, O. and Vetterli, M. (2007). The effective rank: A measure of effective dimensionality. *Proceedings of the 15th European Signal Processing Conference (EUSIPCO)*, 606–610.
- Sentence Transformers (n.d.). Losses: CoSENTLoss. Documentation, https://sbert.net/docs/package_reference/sentence_transformer/losses.html
- Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology*, 15(1), 72–101.
- U.S. Census Bureau (2022). North American Industry Classification System, 2022. https://www.census.gov/naics/ *(The codes, descriptions and index entries; prepared as `naics_2022.csv` in the `naics_descriptions` repository.)*
- van der Maaten, L. and Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.
- Vaswani, A. et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*.
- Voorhees, E. M. (1999). The TREC-8 question answering track report. *Proceedings of the Eighth Text REtrieval Conference (TREC-8)*. *(Mean reciprocal rank.)*
- Wu, Z. and Palmer, M. (1994). Verb semantics and lexical selection. *Proceedings of the 32nd Annual Meeting of the Association for Computational Linguistics*, 133–138.

**The models**, from their Hugging Face model cards, which give each one's maker, size, licence and training details:

- `granite`: https://huggingface.co/ibm-granite/granite-embedding-english-r2
- `harrier`: https://huggingface.co/microsoft/harrier-oss-v1-270m
- `gemma`: https://huggingface.co/google/embeddinggemma-2
- `nemotron`: https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16
- `harrier27b`: https://huggingface.co/microsoft/harrier-oss-v1-27b
