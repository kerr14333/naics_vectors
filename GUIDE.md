# Guide: embedding NAICS codes, flat and hierarchical

What the two scripts in this repo do, how to tell whether their output is any good, and how to use it in a statistical model. You need some statistics; you don't need any machine learning. Technical terms are explained where they first come up, and all of them are collected in the glossary at the end (section 10). Section 9 walks through the code itself.

**Summary.** There are two ways here of turning the 2,125 codes of NAICS 2022 into vectors for statistical models. The flat version embeds each code's description with an open embedding model (Google's EmbeddingGemma 2 by default). The hierarchical version adds the titles of a code's ancestors to its text, fine-tunes the model on pairs of codes so that similarity follows the NAICS tree, and blends each vector with its parent's. Among the 1,012 six-digit codes, a code's nearest neighbours under the hierarchical version are its siblings (codes with the same 5-digit parent) 99.6% of the time, against 48% for flat. Its similarities for codes in different sectors keep a rank correlation of 0.77 with flat's, so most of the meaning survives. Both versions give a similarity matrix that is a valid covariance matrix and can be used directly as the prior covariance of industry effects.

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
- three small ones that fit a 12 GB card: `gemma` (Google's EmbeddingGemma 2), `granite` (IBM) and `harrier` (Microsoft's 270-million-parameter model). All three were run here, and `gemma` did best (section 5a), so the results in this guide are `gemma`'s unless a section says otherwise;
- two large ones, `nemotron` (NVIDIA) and `harrier27b` (Microsoft), which need a big card such as the Blackwell (sections 7 and 8).

Unless told otherwise, the scripts pick a preset that fits the GPU they find, trying the large ones first; on the 4070 that is `gemma`. `uv run python src/presets.py` lists the presets and shows which one would be picked.

## 1. What an embedding is

**A list of numbers.** An embedding model reads a text and returns a list of numbers of fixed length, called a **vector**. EmbeddingGemma 2 returns 768 numbers for any text, whether it's two words or two pages. Other models return other lengths (section 5b).

**A location.** A point on a map has 2 coordinates. An embedding is a point with 768 coordinates. Nobody can picture that, but the arithmetic is the same as on a map. The model was trained on hundreds of millions of pairs of related texts (a question and its answer, a title and its article) until texts meaning similar things landed at nearby points. "Custom computer programming services" and "software development for clients" end up close together though they share almost no words. A single coordinate means nothing on its own; coordinate 517 isn't "computer-ness". Only positions relative to each other matter.

**Cosine similarity.** Draw an arrow from the origin to each point. Arrows pointing nearly the same way mean similar texts. The **cosine** of the angle between two arrows measures this: 1 is the same direction, 0 is a right angle, -1 is opposite. For NAICS codes, no pair scores below 0.51 in the flat version, and none below 0.31 in the hierarchical one. So read cosines as a ranking (0.85 is more alike than 0.75), not as "0 means unrelated". They aren't probabilities, and values from different models can't be compared.

**Normalizing.** Every vector is rescaled to length 1 (**L2-normalized**). That keeps the arrow's direction, which carries the meaning, and drops its length. It also makes cosine similarity easy to compute: for length-1 vectors it equals the **dot product**, which is to multiply the two lists number by number and add up.

**The similarity matrix.** Stack the 2,125 vectors as the rows of a table `V` (2,125 rows, 768 columns). Then `K = V Vᵀ` is a 2,125 × 2,125 table whose entry (i, j) is the cosine similarity of industries i and j. Its diagonal is 1, because every vector has length 1. A table built this way is a **Gram matrix**, and Gram matrices are always **positive semidefinite** (PSD), the property any covariance matrix must have. So `K` is a valid covariance matrix in exact arithmetic. Computer rounding can leave it a hair short, which is fixed by a one-line step in section 6.

## 2. The input text

The text for each code comes from `naics_2022.csv`, built by the companion repo `naics_descriptions`:

```
{title}. {description} Examples: {index_entries}; {canada_examples}.
```

- `description` is the official Census definition, cleaned up, with its standard opening removed (see "The template wording" below).
- `index_entries` are short phrases from the Census NAICS index that name activities belonging to the code, such as "Web page design services, custom".
- `canada_examples` are similar example activities from Statistics Canada. Canada uses the same codes down to 5 digits, so its examples add more everyday vocabulary for the same industries.

The examples matter because they hold the words people actually use for an activity. That helps the model place a code near related ones.

### Long texts and the context window

**Tokens.** A model doesn't read words; it reads **tokens**. Common words are one token, and rarer words are split into pieces ("photofinishing" might become "photo", "fin", "ishing"). A token averages about three-quarters of an English word. The part of a model that does the splitting is its **tokenizer**.

**The context window.** Every model has a **context window**, the most tokens it can read at once. For EmbeddingGemma 2 it is 8,192 tokens. Two of those are markers the model adds at the start and end, and 7 more go to the instruction described next, which leaves 8,183 for text.

**The instruction.** Some models were trained to read a short instruction in front of each text, saying what the vector is for, because a vector made for search differs a little from one made for comparing meanings. EmbeddingGemma 2 offers twenty, such as `task: sentence similarity | query: ` and `task: clustering | query: `. The scripts give it `title: none | text: `, the instruction it was trained to put in front of documents, because that one gave the least distorted similarities (see "The template wording" below). Each preset's instruction is set by `prompt` in `config.py`, and `granite` uses none.

**How many texts are too long.** Counted with EmbeddingGemma 2's tokenizer:

| level | codes | median tokens | over 510 tokens | over 8,183 tokens | longest |
|---|---|---|---|---|---|
| Sector | 20 | 1,709 | 19 | 0 | 3,202 |
| Subsector | 96 | 1,283 | 72 | 0 | 2,952 |
| Industry group | 308 | 558 | 163 | 0 | 3,382 |
| NAICS industry (5-digit) | 689 | 266 | 176 | 1 | 13,113 |
| National industry (6-digit) | 1,012 | 188 | 140 | 1 | 13,113 |

Only two texts are too long for EmbeddingGemma 2: 31525 and 315250, both Cut and Sew Apparel Manufacturing (except Contractors), which share one text of 13,113 tokens because they carry hundreds of example garments. The "over 510" column shows why the window matters: many embedding models read only 512 tokens, and with those a quarter of the texts (570 of 2,125) would be too long.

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
- *Weight of the definition.* A code with hundreds of examples gets most of its text from the examples, so the official definition counts for less, chunked or not. If that matters to you, embed the description and the examples separately and average them 50/50. That's a small change to `body_text()` and `encode()` in `src/common.py`.

**Other options, and why they weren't used.**
- Cutting texts at the window throws text away silently.
- Embedding only the descriptions throws away the examples, which carry the most everyday vocabulary.
- Having a language model summarize long texts first adds a model that can invent things, and makes results harder to reproduce.
- A model with a longer window is the clean fix, which is why all five presets read at least 8,192 tokens. The large presets read every NAICS text whole (section 7).

### The template wording

Nearly every NAICS description opens with the same words: "This U.S. industry comprises establishments primarily engaged in ...", or "This industry group comprises ...", or "The Manufacturing sector comprises ...". In a long text those words are a small share of the whole. In a short text they can be a third of it, and a model may then rate two short texts as alike because they share the opening, whatever industries they describe.

**How we noticed.** For every pair of 6-digit codes from different sectors, take the cosine similarity and the word count of the shorter of the two texts. Across all such pairs, the Spearman correlation between the two should be near 0: how alike two industries are has nothing to do with how long their descriptions are. With the full template wording, EmbeddingGemma 2 gave −0.31: pairs of short texts looked more alike than pairs of long ones. `plots.py` draws this check (figure 6, section 5c).

**The fix.** `strip_template()` in `src/common.py` removes the opening before the text goes to the model, so "This U.S. industry comprises establishments primarily engaged in manufacturing dog and cat food from ..." becomes "Manufacturing dog and cat food from ...". It changes 2,011 of the 2,125 descriptions; the rest open differently ("Industries in the Crop Production subsector ...") and are left as they are. Section 9 shows the code. This moved the correlation from −0.31 to −0.19.

**The instruction.** The rest came from the instruction in front of each text. We encoded every text under each of EmbeddingGemma 2's instructions and measured the same correlation, along with how well the result agreed (Spearman, on the same cross-sector pairs) with `granite`, a different model that has no instruction:

| instruction | length correlation | agreement with `granite` | lowest similarity |
|---|---|---|---|
| `task: sentence similarity \| query: ` | −0.19 | 0.52 | 0.63 |
| `task: clustering \| query: ` | −0.05 | 0.49 | 0.66 |
| `title: none \| text: ` (used) | +0.13 | 0.56 | 0.51 |
| none | +0.19 | 0.55 | 0.54 |
| `task: search result \| query: ` | +0.32 | 0.53 | 0.44 |

The sign flips with the instruction, so the instruction itself pulls short or long texts together. None of them removes the effect entirely while keeping the agreement. `title: none | text: ` is the one EmbeddingGemma 2 was trained to put in front of documents; it has the highest agreement, a correlation smaller than the old instruction's, and spreads the similarities over a wider range (lowest 0.51 instead of 0.63), so it is the one the scripts use. A correlation of 0.13 is small: text length accounts for under 2% of the variation in ranks.

## 3. Version 1: flat (`src/embed_flat.py`)

Each code's text is embedded on its own, with no information about the tree.

**What it captures.** It captures meaning in the words. Industries that do similar things land close together, whether or not NAICS puts them in the same branch. From the flat vectors:

- Outside manufacturing, the subsector closest to 311 Food Manufacturing is 111 Crop Production (cosine 0.84). Next come 722 Food Services and Drinking Places and 445 Food and Beverage Retailers (0.82 each), then 112 Animal Production (0.81).
- 5415 Computer Systems Design sits nearest to 5182 Computing Infrastructure Providers (0.81) and 5132 Software Publishers (0.80), both in other subsectors.

**What it misses.** Anything the text doesn't say. The model has never seen the NAICS tree, so two codes under the same parent are close only if their descriptions sound alike, and shared vocabulary can pull a code toward another branch:

- 238210 Electrical Contractors is a little closer to 423610 Electrical Equipment Merchant Wholesalers, a wholesaler in another sector (0.80), than to 238160 Roofing Contractors, which sits in its own subsector, 238 Specialty Trade Contractors (0.79).
- For 109 of the 1,012 six-digit codes, the nearest other 6-digit code is in a different sector. Most of these make sense (311811 Retail Bakeries is nearest to 445291 Baked Goods Retailers), but some are artefacts of very short texts: 311830 Tortilla Manufacturing (9 words) is nearest to 115111 Cotton Ginning (7 words), at 0.82. Section 5c lists more.

## 4. Version 2: hierarchical (`src/embed_hier.py`)

We want vectors where codes sharing a parent are closer than codes sharing only a sector, and those are closer than codes in different sectors, without throwing away the meaning that the flat version captures.

The script adds three **layers** on top of the flat method. Each can be switched off, so its effect can be measured on its own; testing one part at a time like this is called an **ablation**.

### Layer 1: path in the text

Each text starts with the titles of its ancestors:

```
Manufacturing > Food Manufacturing > Animal Food Manufacturing > Dog and Cat Food Manufacturing. Manufacturing dog and cat food from ...
```

When a level has the same title as its parent, which NAICS does often (3111 and 31111 are both "Animal Food Manufacturing"), the repeat is left out.

Codes that share ancestors now share the start of their text, so the model reads some of the same words for both. This needs no training. Its weakness is that the model treats the path as just more words. A shared "Manufacturing >" counts for little next to several hundred words of description, so the effect is real but small.

### Layer 2: fine-tuning (`src/finetune.py`)

This layer changes the model itself.

**What training is.** A neural network is a long chain of arithmetic controlled by adjustable numbers called **weights** (or **parameters**); EmbeddingGemma 2's text part has about 270 million of them. (The model also has parts for reading images and audio. We only give it text, so those parts are left as they are: **frozen**.) Training means nudging the weights over and over so the output moves toward what we want. The model came already trained on general text. **Fine-tuning** means training it a little more on our own task, so it adapts without losing what it knew.

**The training data.** The script builds **pairs** of codes, each with a **target**: a number saying how similar the pair should be. For each code it takes:

- its parent;
- two siblings;
- a cousin;
- a code from the same sector but another subsector;
- two codes at random, mostly from other sectors.

That gives about 10,900 pairs.

**The tree part of the target.** This is the **Wu-Palmer similarity**, a standard measure of closeness in a tree:

```
tree score(a, b) = 2 × depth(lowest common ancestor) / (depth(a) + depth(b))
```

| pair | lowest common ancestor | tree score |
|---|---|---|
| 6-digit code and its own 5-digit parent | the parent (depth 4) | 8/9 = 0.89 |
| two 6-digit siblings | their 5-digit parent (depth 4) | 8/10 = 0.80 |
| two 6-digit codes in the same subsector only | the subsector (depth 2) | 4/10 = 0.40 |
| codes in different sectors | the root (depth 0) | 0 |

**The meaning part of the target.** With the tree score alone, every pair from different sectors gets the same target, 0. The model is never told that food manufacturing and food retail are more related than food manufacturing and mining, and during training it forgets. Trained on the tree score alone, `gemma` keeps only 0.52 of its cross-sector meaning (section 5a). So the target mixes in some meaning:

```
target(a, b) = (1 − s) × tree score(a, b) + s × meaning score(a, b)
```

- The **meaning score** is the flat version's cosine similarity for the pair, rescaled so the least similar training pair gets 0 and the most similar gets 1.
- `s`, the **semantic weight**, is 0.25 by default. Set it with `semantic_weight` in `config.py` or `--semantic-weight` on the command line.

At 0.25 the tree still dominates: siblings score far above strangers. But pairs from different sectors now get different targets, in order of meaning, and the model keeps that order.

**The loss.** A **loss function** turns "how wrong is the model right now" into a single number, and training works to make it smaller. We use **CoSENT** from the sentence-transformers library. It compares every two pairs in a batch. If pair A has a higher target than pair B but the model gives A a lower cosine similarity, the loss goes up, and by more the bigger the mistake. So the model learns the *order* of the targets, not their exact values. That's what we want: siblings above cousins above strangers, whether siblings land at 0.90 or 0.95.

**One training step.**
1. Take a **batch** of 32 pairs.
2. Work out, for every weight, which direction of change would reduce the loss. That direction is the **gradient**, and computing it is the **backward pass**.
3. Move every weight a small step in that direction. The **learning rate** sets the step size.

One pass through all 10,900 pairs is an **epoch**. We do one, which is 340 steps.

**Settings** (in `config.py`):
- learning rate 2e-5 (0.00002). That's a small step, so the model adjusts what it knows rather than starting over;
- semantic weight 0.25;
- one epoch;
- texts cut to 512 tokens during training, to fit in GPU memory. The path, the title and the start of the description fall in the first 512 tokens, and that's where the tree information is. The final vectors are still made from the full text, chunked as in section 2;
- **gradient checkpointing** on. Training normally keeps many intermediate results in memory for the backward pass. Checkpointing discards most of them and recomputes them when needed, which costs about 30% more computation but much less memory;
- **bf16 mixed precision.** Numbers are stored in 16 bits instead of 32 wherever that's safe. It's faster and uses less memory, and the difference in results is negligible.

**When the GPU runs out of memory.** On Windows, a training run that doesn't fit in the card's memory usually doesn't stop with an error. Windows quietly moves the overflow into ordinary RAM, and every step becomes many times slower. That happened twice with EmbeddingGemma 2. Training all its weights, image and audio parts included, overflowed by about 20 GB. Once those parts were frozen, training without gradient checkpointing overflowed by even more, because its audio part refuses checkpointing and had switched it off for the whole model. The working settings freeze the image and audio parts (`freeze` in `config.py`) and turn checkpointing on for the text part only (`grad_checkpointing: "text"`). If training is ever unexpectedly slow, run `nvidia-smi`: if the memory in use is close to the card's total, lower `train_batch` for the preset.

On the RTX 4070 the `gemma` fine-tune takes 40 to 90 minutes, depending on what else is using the card; `granite` and `harrier` take about 10. The trained model is saved in `models/`.

**Held-out codes.** A model can score well by memorizing its training examples instead of learning the general rule; this is **overfitting**. To check for it, 10% of the 6-digit codes (101 of them) are **held out**: they appear in no training pair. If they find their families about as well as the trained codes do, the model learned the rule and not the list.

Held-out codes come only from 5-digit industries with two or more 6-digit codes. When a 5-digit industry has a single 6-digit code, the two have identical text. Holding out that 6-digit code would be pointless, because the model would see the same text through its parent.

### Layer 3: blending with ancestors

After the vectors are made, each one is mixed with its parent's vector, starting at the sectors and working down:

```
h(sector) = v(sector)
h(code)   = normalize( v(code) + β · h(parent) )
```

`v` is the vector from layers 1 and 2, and `h` is the blended result. The weight `β` is 0.5 by default and is set with `--alpha` on the command line (the flag keeps its older name). In words: take the code's own vector, add half of its parent's blended vector, and rescale to length 1.

The parent's blended vector already holds half of the grandparent's, which holds half of the great-grandparent's. So each code carries its whole lineage, with each level up counting half as much as the one below. Two siblings receive the same `β · h(parent)`, which pulls them together. Codes in different sectors share no ancestor, so blending doesn't pull them together.

At `β = 0` nothing changes. At `β = 1` a parent counts as much as the code's own text, and siblings start to blur together. Anything from 0.3 to 0.7 is reasonable. Blending is fully transparent: you can say exactly how much of each vector came from its ancestors. It also makes sure the tree shows up even for codes that fine-tuning barely moved.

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

`src/evaluate.py` scores every **variant** it finds for one preset (model) and writes `out/<preset>/comparison.md`, for example `out/gemma/comparison.md`. The variants are the versions on disk listed at the end of section 4: `flat`, `hier`, and the partial ones. With `--also`, it puts other presets in the same table (section 5a). Most metrics use only the 1,012 six-digit codes, so every variant is judged on the same codes.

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
| kernel effective rank | 1 to 2,125 | no target | 10 → 15 | information only |

For every metric except effective rank, higher is better. The first four rows and semantic retention pull against each other (see "The trade-off" below), so no version wins on all of them. To choose between versions or models, use the rule in section 8, step 6: semantic retention of at least 0.70, and a gain of at least 0.02 on 4-digit R-precision, sector R-precision or semantic retention without losing more than 0.01 on the others.

### Three statistical ideas used below

- **Spearman correlation** is an ordinary correlation computed on ranks instead of values. It asks only whether two things rise together, not whether they rise in a straight line, which suits cosine similarities: their ordering matters and their scale doesn't (section 1). It runs from −1 to 1.
- **Mean reciprocal rank (MRR).** For one question with one right answer, rank all candidates; if the right answer comes first the score is 1, second 1/2, third 1/3, and so on. MRR averages these scores over all questions. An MRR of 0.98 means the right answer is nearly always first. Lower values are harder to read, because the average of 1/rank mixes cases: 0.5 could mean the answer is always second, or first half the time and far down the rest.
- **Eigenvalues.** A covariance matrix can be split into independent directions, each with its own variance; those variances are the eigenvalues. A valid covariance matrix has none below zero, and the number that are clearly above zero says how many independent directions it really has.

### Tree agreement

**What it is.** For every pair of 6-digit codes (511,566 pairs), take two numbers: their cosine similarity, and the depth of their lowest common ancestor (0 for different sectors, 1 for same sector, up to 4 for siblings under one 5-digit parent). Tree agreement is the Spearman correlation between the two. It asks whether similarity rises, overall, as codes get closer in the tree.

**Its ceiling is 0.61, not 1.** 86% of pairs are in different sectors and share depth 0, and only 0.1% are siblings, so the depths have huge ties. Spearman gives tied values their average rank, and a variable with this many ties can't correlate perfectly with one that has none. Even a similarity built from the tree alone, ranking every pair exactly by depth, scores only 0.61. `gemma`'s `hier` scores 0.605, essentially the ceiling; flat scores 0.45. Read it as a share of 0.61.

**No p-values.** The 511,566 pairs come from 1,012 codes, and every code appears in 1,011 pairs, so the pairs aren't independent observations. The metrics here describe the vectors; don't attach significance tests to them.

**Why it's not enough on its own.** Because 86% of pairs sit at depth 0, the score is dominated by "are different-sector pairs less similar than same-sector pairs". It says little about the order within a sector, which is why R-precision follows.

### R-precision (5-digit, 4-digit, 3-digit, sector)

**What it is.** It asks, for one family level at a time, whether a code's nearest neighbours are its own family. For one 6-digit code:
1. Count the other 6-digit codes in its family, for example its 4-digit industry group. Call that number R.
2. List the R codes most similar to it.
3. The score is the share of that list that really belongs to the family.

R-precision is the average over all 1,012 codes (codes with no relatives at that level are skipped).

**An example**, with `gemma`'s `hier` vectors. 311111 Dog and Cat Food Manufacturing has one other code in its 4-digit group, 3111 Animal Food: 311119 Other Animal Food Manufacturing. So R = 1, and the score is 1 if 311119 is its single nearest 6-digit code, which it is. At sector level its family is the 345 other 6-digit codes in Manufacturing; of its 345 nearest codes, 332 are in Manufacturing, a score of 0.96.

**Why R and not a fixed "top 10".** Families range from 1 relative to several hundred. With a fixed 10, a code with 1 relative could score at most 0.1 and a code with 300 could score 1 by luck. Using R makes 1.0 the perfect score for every code.

**Why it matters for your model.** With `K` as a covariance, a code's largest correlations are with its nearest neighbours. R-precision at a level is roughly the share of that borrowing that goes to the right family at that level. The levels differ in what they reward: 5-digit is easy (the texts of siblings already resemble each other), sector is hard (a sector's codes can describe very different activities).

### Parent MRR and group MRR

**What it is.** For each 6-digit code, rank all 689 five-digit codes by similarity to it, and find where its real parent lands; parent MRR averages 1/rank. Group MRR does the same with the 308 four-digit codes and the code's grandparent. For 311111, its parent 31111 Animal Food Manufacturing ranks first, a score of 1.

**Why it matters.** If your data mix levels (some rows at 5 digits, some at 6), this checks that a code sits close to the code above it. It separates the versions least, because a code's text usually resembles its parent's: even flat scores 0.97.

### Held-out and trained comparable

**What it is.** Fine-tuning shows the model pairs of codes. 101 six-digit codes (10%) are kept out of every training pair: the **held-out** codes. The rows marked `held-out` repeat R-precision and parent MRR for those codes only. The rows marked `trained comparable` do the same for trained codes from the same pool, 6-digit codes that have siblings, so the two rows are a fair comparison.

**How to read it.** If the held-out rows are close to the trained rows, the model learned a general rule (codes with similar paths and descriptions belong together) rather than memorizing which codes it saw. A held-out score far below the trained one would mean memorizing (the report flags gaps above 0.05, a rule of thumb rather than a test), and the vectors for any code not in training (a future NAICS edition, say) couldn't be trusted. `gemma`'s held-out codes do as well as its trained ones.

### Semantic retention

**What it is.** It asks whether the hierarchical version still knows what industries are like. It uses only pairs of 6-digit codes in different sectors (437,525 pairs), because there the tree says nothing: every such pair has the same tree distance. Rank those pairs by similarity under the flat version, which knows only meaning, and again under the variant. Semantic retention is the Spearman correlation between the two rankings.

**An example.** 311111 Dog and Cat Food Manufacturing against three codes from other sectors:

| code | flat | `hier` |
|---|---|---|
| 424490 Other Grocery and Related Products Merchant Wholesalers | 0.77 | 0.62 |
| 445110 Supermarkets and Other Grocery Retailers | 0.73 | 0.57 |
| 722511 Full-Service Restaurants | 0.64 | 0.50 |

`hier` lowers all three, because it pushes different sectors apart, but keeps their order: the grocery wholesaler is still the closest and the restaurant the furthest. Semantic retention measures how well that order is kept over all 437,525 pairs. 1 means the order is kept exactly; 0 means the two orders are unrelated.

**Why it matters.** Under `K`, these orderings decide which industries in different branches borrow a little from each other. Retention near 0 would mean the hierarchical version had become nothing more than a lookup of tree distance.

**Its limits.** It's one number over 437,525 pairs, so it can stay high while a few industries' closest cross-sector neighbours change; the nearest-neighbour lists show those. And each model is compared with its own flat version, so retention says how much of *that model's* sense of meaning survived, not how good that sense was. Comparing two models' sense of meaning directly is part 5 of the `explain.py` report (section 8, step 6).

### Kernel min eigenvalue and effective rank

**Min eigenvalue.** The smallest eigenvalue of the full 2,125 × 2,125 similarity matrix. In exact arithmetic it is at least 0 (section 1). The vectors are stored as 32-bit numbers, so values around −0.00001 are rounding, not a defect: the largest eigenvalue is about 1,000, so these are a hundred-millionth of it. Anything from −0.00005 up is fine. A clearly negative value, such as −0.01, would mean a bug.

**Effective rank.** Divide each eigenvalue by their total, call the shares p, and compute exp(−Σ p log p). If k directions shared the variation equally, this would be exactly k, so read it as "about how many directions carry most of the variation". It's dominated by the largest eigenvalue, which carries the similarity every pair of codes shares (section 6), so it isn't a measure of quality. Section 5b explains it with an example and gives a better count of directions.

### How big a difference matters

Two variants, or two models, that differ by 0.01 on a metric are effectively tied. Retraining with a different random seed moves the numbers a little. How much hasn't been measured, so 0.02 is a judgement, not a test: treat smaller differences on any of the 0-to-1 metrics as ties. The same threshold is used for choosing models (sections 5a and 8).

### The trade-off

Tree faithfulness (the first four diagnostics) and semantic retention pull against each other. Vectors built from the tree alone would score perfectly on the first and near zero on the second; flat scores the reverse. The useful versions sit in between. Two settings decide where (section 4): the semantic weight, which mixes meaning into the fine-tuning target, and the blend weight β, which pulls codes toward their parents. Raising the semantic weight moves a version toward meaning; raising β moves it toward the tree.

### Nearest neighbours

The end of `comparison.md` lists the five nearest codes to a few example codes under every variant. It's the quickest way to see what a version does, and the check no number replaces: if the neighbours don't make sense to someone who knows the industries, the metrics don't matter.

## 5a. Results (`gemma` preset, RTX 4070)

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
- **Held-out codes do as well as trained ones**, so the fine-tuned model learned the tree rather than memorizing it.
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

`gemma` follows the tree best, at 4 digits and at sector level. `granite` keeps more of its own flat version's meaning and runs six times faster. All three clear the semantic-retention bar of 0.70. Semantic retention compares each model with its own flat version, so it says how much meaning survived, not whose meaning was better to start with; `src/explain.py` compares that directly (section 8, step 6). To make this table yourself: `uv run python src/evaluate.py --preset gemma --also granite harrier`.

**Choosing the semantic weight.** Fine-tuning `gemma` on the tree score alone (semantic weight 0) gives slightly better tree metrics, but semantic retention falls to 0.52: the model forgets most of what it knew about how sectors relate. Mixing in the meaning score brings that back:

| semantic weight | semantic retention | 4-digit R-precision | sector R-precision |
|---|---|---|---|
| 0 (tree only) | 0.52 | 0.98 | 0.97 |
| 0.25 (default) | 0.77 | 0.95 | 0.93 |
| 0.5 | 0.80 | 0.93 | 0.90 |

At 0.25 most of the lost meaning comes back for a small cost in tree accuracy. Going to 0.5 gains little more meaning and costs more tree accuracy. These test runs aren't kept in `out/`; to repeat one, run `uv run python src/embed_hier.py --preset gemma --semantic-weight 0.5` (it writes to `out/gemma/hier_sw0.5`) and then `evaluate.py`.

## 5b. Vector length, and how much of it is used

**The length is set by the model.** Each model returns vectors of one fixed length: 768 numbers for `gemma` and `granite`, 640 for `harrier`, 4,096 for `nemotron` and 5,376 for `harrier27b`. It isn't a setting, and your hardware doesn't limit it either. Whatever the length, the similarity matrix is 2,125 × 2,125 and `pca.parquet` has 50 columns, so a statistical model sees the same sizes from every preset.

**Most of the length goes unused.** Principal components (section 6) show how many independent directions the vectors really vary in. For the 1,012 six-digit codes:

| model | vector length | flat: components for 80% / 90% / 95% of the variation | hier: components for 80% / 90% / 95% | hier: share in the first 50 |
|---|---|---|---|---|
| `gemma` | 768 | 131 / 204 / 271 | 79 / 143 / 209 | 71% |
| `granite` | 768 | 114 / 188 / 263 | 64 / 121 / 186 | 76% |
| `harrier` | 640 | 127 / 207 / 283 | 70 / 136 / 209 | 74% |

Three things follow:
- **The three models roughly agree**, to within about 20 components, though they come from different companies and one has a shorter vector. The number of directions is a property of the NAICS texts more than of the model.
- **The hierarchical version is more concentrated.** Fine-tuning and blending push the vectors toward the tree's few main splits, so 90% of the variation fits in about 120–145 components instead of about 190–205.
- **Longer vectors won't add much by themselves.** 768 numbers already leave hundreds of directions nearly empty. What a larger model could improve is *which* industries it places close together, and section 8 explains how to check that.

**The kernel's effective rank**, in `comparison.md`, is a different count. It is dominated by the largest eigenvalue, which carries the shared floor described in section 6 (every pair of codes is somewhat similar). `gemma`'s flat version has a floor of 0.51, so one direction dominates and its effective rank is low (10). The hierarchical version's floor is 0.31, and its effective rank is 15. Neither number is good or bad on its own.

**What this means for section 6.** A vector of 768 numbers can't produce a similarity matrix with more than 768 independent directions. With 1,012 six-digit codes, or 2,125 codes of all levels, `K` is therefore singular, which is why section 6 adds an industry-specific effect. And since the first 50 components already hold about 70% of the hierarchical version's variation, the smaller principal-component model in section 6 gives up little.

## 5c. Pictures of the vectors

Numbers say how good a version is; pictures show what it does. `uv run python src/plots.py --preset gemma` draws the figures below into `out/gemma/plots/`, together with a list of suspicious relationships (`odd_relationships.md`). The copies here come from the `gemma` run on the RTX 4070.

**A 2-D map.** Each 6-digit code has 768 numbers, which can't be drawn. **t-SNE** is a method that places every code on a flat map so that codes which are near each other in the 768 dimensions stay near each other on the map. It keeps neighbours, not distances: the size of a cluster and the gaps between clusters mean nothing. (`1_map_pca.png` draws the same codes with PCA, which keeps the overall layout but loses most of the detail.)

![t-SNE map of the 6-digit codes, flat and hier](docs/figures/2_map_tsne.png)

In flat, Manufacturing is one loose cloud, and Wholesale and Retail Trade sit mixed together between it and the rest: a wholesaler and a retailer of the same goods use the same words. In `hier`, each sector breaks into tight little clusters, its subsectors and groups, and the clusters of one sector sit together. Wholesale and Retail Trade are still neighbours, which is the meaning surviving.

**One subsector up close.** The 43 codes of 311 Food Manufacturing, each labelled with its 4-digit group, and a grey line from each code to the middle of its group:

![Food Manufacturing codes by 4-digit group](docs/figures/3_zoom_311.png)

In flat the lines are long and cross: 3112 Grain Milling codes are scattered among 3113 Sugar and 3118 Bakeries. In `hier` each group is a short star of its own. 3119 Other Food Manufacturing stays the most spread out, and in `hier` it overlaps 3113 Sugar and Confectionery: a catch-all group has no single theme to cluster around.

**Similarity by relationship.** Every pair of 6-digit codes, grouped by how closely NAICS relates them:

![Box plots of similarity by tree relationship](docs/figures/5_by_relationship.png)

This is the clearest single picture of what the hierarchical version does. In flat the boxes climb but overlap heavily: plenty of codes in different sectors look more alike than some siblings. In `hier` the boxes are separate steps. The whiskers still overlap a little, which is where meaning overrides the tree.

**The whole similarity matrix.** All 1,012 × 1,012 similarities in NAICS order, coloured by percentile within each panel (so the two panels can be compared even though their ranges differ):

![Heat maps of the similarity matrix, flat and hier](docs/figures/4_heatmap.png)

The dark squares along the diagonal are sectors; smaller dark squares inside them are subsectors. `hier` sharpens both. The dark blocks off the diagonal, strongest between 31-33 Manufacturing, 42 Wholesale and 44-45 Retail, are industries in different sectors that deal in the same goods. They are weaker in `hier` but still there.

**Text length.** The check from section 2, drawn: for pairs from different sectors, how similar they are (as a percentile) against the length of the shorter text. In brackets is the rank correlation.

![Similarity percentile against text length](docs/figures/6_length_bias.png)

All three lines rise at the right: pairs where both texts are long (about 150 words or more) are rated more alike than average, by both models. Long texts share more general business vocabulary. The effect is mild (correlations 0.09 to 0.17) and is smallest in `gemma`'s `hier` version.

**Suspicious relationships** (`odd_relationships.md`). The script lists three kinds; this is what each turned up, and why.

- *Pairs from different sectors that rank among the most similar 1% of all pairs, where both texts are under 60 words* (short texts are where wording could fool a model). In flat these are almost all the same goods at different stages: 424460 Fish and Seafood Merchant Wholesalers and 445250 Fish and Seafood Retailers (0.89), 424810 Beer and Ale Merchant Wholesalers and 445320 Beer, Wine, and Liquor Retailers (0.88), 541110 Offices of Lawyers and 922130 Legal Counsel and Prosecution (0.84). They are real relationships that the tree splits across sectors, not mistakes. Under `hier` only two pairs pass this filter.
- *Siblings that are least alike.* In flat: 115111 Cotton Ginning against 115116 Farm Management Services (0.65), 561491 Repossession Services against 561492 Court Reporting (0.67). NAICS groups these by a broad role (support activities for farming, business support services), not by what the work is, and Cotton Ginning's text has only 7 words. In `hier` the least-alike siblings still score 0.88.
- *Codes whose nearest 6-digit code is in another sector*: 109 in flat, none in `hier`. Most are value chains again (113310 Logging next to 333120 Construction Machinery Manufacturing; 339115 Ophthalmic Goods Manufacturing next to 456130 Optical Goods Retailers). A few are artefacts of very short texts: 311830 Tortilla Manufacturing (9 words) is nearest to 115111 Cotton Ginning (7 words).

That last kind is a weakness to know about with `gemma` in particular. Given two very short texts from unrelated industries, it sometimes rates them as close: 111331 Apple Orchards (7 words) and 512132 Drive-In Motion Picture Theaters sit in its top 1% of cross-sector pairs, where `granite` and `harrier` put them near the bottom. This happens with either instruction (section 2). `hier` softens it, because the tree pulls each short code toward its own family: the four most striking pairs of this kind drop from about the 99th percentile in flat to between the 72nd and 84th in `hier`. The `explain.py` report (section 8, step 6) lists the pairs where two models disagree most, so a bigger model can be checked for the same weakness.

## 6. Using the vectors in a statistical model

There are two ways in: as a covariance matrix for industry effects (usually the better one), or as predictors.

### Reading the files

The outputs are **Parquet** files, a compact format for tables that R and Python both read. With the `gemma` preset the hierarchical version's files are in `out/gemma/hier/`, and the flat version's in `out/gemma/flat/`; other presets use their own folder name in place of `gemma`.

`similarity.parquet` has one row per code. Its first column is `naics_code`, followed by one column per code, named by the code. It covers all 2,125 codes at every level, so a dataset that mixes levels (some rows at 3 digits, some at 6) can use it as it is. Codes must be written exactly as in NAICS 2022: as text, with sectors written `31-33`, `44-45` and `48-49`. Codes from older NAICS editions need converting with a Census concordance first.

### As a covariance matrix

**The idea.** In a model with an effect for each industry, the usual random-effects prior pulls every industry toward the overall mean. Using `K` as a covariance pulls each industry toward the industries most similar to it instead.

**Use `K` for the shared part only, and give each industry its own part as well:**

```
u_industry = shared_industry + own_industry
shared ~ MVN(0, tau² · K)          # borrowed from similar industries
own    ~ Normal(0, sigma_own²)     # each industry's quirks, independent of the others
```

- `MVN` is the multivariate normal distribution. The diagonal of `K` is 1, so `tau²` is the variance of the shared part, and `K[i, j]` is the correlation between the shared parts of industries i and j.
- `sigma_own` is estimated from the data. A small value means the embeddings explain the industry effects well; a large one means industries differ in ways their descriptions don't capture.

**Why the own part is needed.** `K` describes 2,125 industries with far fewer independent directions. The vectors have only 768 numbers each, so `K` can have at most 768 non-zero eigenvalues, however many industries it covers; in the flat version, codes with identical text also have identical vectors (a 5-digit code with a single 6-digit code under it shares that code's text). So `K` is **singular**: some of its eigenvalues are exactly zero. Among the 1,012 six-digit codes, only 726 of them are non-zero in `hier` (762 in `flat`). A covariance with zero eigenvalues says some combinations of industry effects have no variance at all, so the model would force them exactly. Two industries with identical vectors would be forced to have identical effects, whatever the data say. Software can't work with such a matrix either: `chol(K)` fails. The own part removes both problems, because each industry gets some freedom of its own, and how much is estimated rather than assumed.

**Loading it in R** (tested with the `arrow` package):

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

The `1e-4` on the diagonal is there only so the software can factor `K`; it changes each variance by 0.01%. The industries' real independent variation comes from `sigma_own`, which the model estimates. With all 1,012 six-digit codes, `chol()` fails without it and succeeds with it.

**In brms** (syntax only; brms isn't installed on this machine, so this hasn't been run). The own part needs a second copy of the industry column, because brms doesn't allow the same grouping column twice:

```r
d$naics_own <- d$naics_code
fit <- brm(y ~ 1 + (1 | gr(naics_code, cov = K)) + (1 | naics_own),
           data = d, data2 = list(K = K))
```

The first term is the shared part, with `sd(Intercept)` for `naics_code` as `tau`. The second is the own part, with `sd(Intercept)` for `naics_own` as `sigma_own`.

**In Stan**, write the shared part through the Cholesky factor of `K` (`shared = tau * L * z`, `z ~ normal(0, 1)`), and add `own ~ normal(0, sigma_own)`.

**A smaller, faster alternative.** The information in `K` fits in far fewer numbers than it has (section 5b). So instead of `K`, you can use the first 50 principal components from `pca.parquet` (a table `Z`, one row per industry):

```
shared = Z · b,   b ~ Normal(0, tau²) for each of the 50 columns
```

This estimates 50 coefficients instead of thousands of correlated effects, and has no factoring problems. Keep the own part as before. Principal components are measured from the average industry, so this version leaves out the shared floor described below; the model's intercept takes its place.

**Python:** `pd.read_parquet("out/gemma/hier/similarity.parquet").set_index("naics_code")`.

**The shared floor.** Every pair of NAICS codes has a similarity of at least 0.31 (`hier`) or 0.51 (`flat`), because every text describes economic activity in similar language. Under `MVN(0, tau² K)`, that floor behaves like an effect shared by all industries: the effects are positively correlated overall. If the model also has a global intercept, the two overlap and can trade off against each other. You have three options:
- accept it, keeping the intercept and checking that it's well identified;
- drop the separate intercept;
- **double-centre** `K`, which removes the shared part. With `H = I − 11ᵀ/n`, use `H K H`; it stays positive semidefinite.

### As predictors

768 numbers per industry is far too many predictors. **Principal component analysis (PCA)** replaces them with a few new columns that capture most of the variation. Component 1 is the direction along which industries differ most, component 2 the next, and so on, each uncorrelated with the others. `pca.parquet` holds the first 50 for every code, and `pca_variance.csv` gives the share of variation each captures.

Use the first 10–20 components. Standardize each, and give their slopes a regularizing prior (a tight normal, or a horseshoe). The components have no meaning a person would recognize.

### Which version

- **`hier`** if pooling should follow the official classification: for example, if estimates are published along NAICS lines, or if siblings should borrow strength from each other first. Its `K` behaves like nested same-parent, same-group and same-sector random effects, softened by meaning.
- **`flat`** if pooling should follow what industries do, across NAICS branches, as with a seasonal pattern shared by food manufacturing and food retail.
- **Both.** `K = λ·K_hier + (1 − λ)·K_flat` is also a valid covariance for any λ between 0 and 1, and λ can be estimated. Or fit each and compare with LOO or WAIC.

If you need a default, start with `hier`: it respects the classification your data are published in and still carries most of the meaning.

Keep one preset and one run for a whole analysis. Different models give unrelated numbers. Different GPUs give slightly different numbers for the same model, so results won't reproduce exactly.

## 7. Larger models for the Blackwell

The three small models fit a 12 GB card. Two larger models are set up for a GPU with much more memory, such as one 96 GB Blackwell card:

| preset | model | maker | size | vector length | reads up to | GPU memory | download |
|---|---|---|---|---|---|---|---|
| `nemotron` | Nemotron-3-Embed-8B | NVIDIA, built on Mistral's Ministral 3 | 8 billion parameters | 4,096 | 32,768 tokens | ~40 GB | 16 GB |
| `harrier27b` | harrier-oss-v1-27b | Microsoft, built on Google's Gemma 3 | 27 billion parameters | 5,376 | 32,768 tokens | ~80 GB | 54 GB |

Both read every NAICS text whole, so nothing is chunked. harrier-27b ranks first among open models on the multilingual MTEB benchmark. Nemotron is a third of the size, so it trains about three times faster. Both licences allow work use (MIT for harrier, NVIDIA's OpenMDW for Nemotron).

**Will they do better?** Not necessarily. The public benchmarks measure search, not this task, and the vector length isn't what limits these results (section 5b). A large model can only help if it understands industry descriptions better. Section 8, step 6 says how to judge that from the report.

**What's been tested.** The large models need too much memory for the 12 GB card, so they haven't been run end to end. What has been checked here: both load with the installed library versions, and the code path they use (LoRA fine-tuning with an instruction prompt) was run on the small harrier model, where it learned the tree as well as a full fine-tune did: sector R-precision 0.93 and semantic retention 0.73. Expect to adjust batch sizes on the first real run (section 8, step 8).

**Software terms.** **CUDA** is NVIDIA's software that lets programs use the GPU. **PyTorch** is the library the scripts use for the arithmetic, and it has to be built for a CUDA version the card supports. The **driver** lets the operating system talk to the card.

**Things to know:**
- **PyTorch build.** Blackwell cards need PyTorch built for CUDA 12.8 or newer; older builds fail with "no kernel image is available". `pyproject.toml` already asks for the CUDA 12.8 build, so `uv sync` installs one that works on both machines. The driver must be version 570 or newer.
- **Fine-tuning uses LoRA.** Training every weight of a model takes about 16 bytes per weight: the weight, its gradient, and two running averages kept by the **optimizer** (AdamW, the algorithm that applies the steps). For 27 billion weights that is over 400 GB. **LoRA** (Low-Rank Adaptation) freezes the original weights and trains small add-on tables of a few million numbers that adjust the model's behaviour, which needs a fraction of the memory. The large presets use it automatically, with their own learning rate, `lora_lr` in `config.py`.
- **One GPU.** The scripts use exactly one GPU. On a machine with several, they use GPU 0 unless you choose another with `CUDA_VISIBLE_DEVICES` (section 8 shows how).

## 8. Step by step on the work server (RHEL, one Blackwell GPU)

This assumes a Linux server (RHEL 9 or 10) with internet access, where you log in and run commands directly. Everything runs on one GPU, which you choose. The commands go into a terminal on the server.

**1. Pick a free GPU.**
```
nvidia-smi
```
This lists the GPUs, numbered from 0. Pick one with almost no memory in use and no processes listed, and remember its number; the examples below use `3`. The driver version at the top must be 570 or higher; if it's older, ask the administrators to update it.

**2. Get the code.** Both repos are private, so GitHub needs to know who you are. The simplest way is the GitHub CLI (`gh auth login`, then follow its prompts). Alternatively, use a personal access token as the password when `git clone` asks. Clone both into the same folder:
```
mkdir -p ~/naics && cd ~/naics
git clone https://github.com/kerr14333/naics_descriptions
git clone https://github.com/kerr14333/naics_vectors
cd naics_vectors
```

**3. Install.**
```
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv sync
CUDA_VISIBLE_DEVICES=3 uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
The first line installs uv, a Python installer, in your home folder; no administrator rights needed. `uv sync` then installs the exact package versions this project needs into a `.venv` folder inside it, Python included. The last line should print `True` and the card's name.

**4. Put the model downloads on the big disk.** Models download on first use (54 GB for harrier-27b) into `~/.cache/huggingface`, and home folders on servers are often small. Point the download folder at the big disk instead, and make it permanent:
```
echo 'export HF_HOME=/path/to/big/disk/hf_cache' >> ~/.bashrc
source ~/.bashrc
```
Replace `/path/to/big/disk` with a real folder you can write to; `df -h` lists the disks and their free space.

**5. Run it inside tmux.** A run takes hours, so run it inside **tmux**, a program that keeps it going when you log off.
```
tmux new -s naics
./run_all.sh harrier27b 3 gemma
```
`run_all.sh` builds the comparison model `gemma` (well under an hour on a Blackwell card), then harrier-27b's flat and hierarchical versions, then the reports. It writes everything it prints to a log in `out/logs/`.

- To leave it running: press `Ctrl-b`, then `d`. You can log off.
- To come back later: `tmux attach -t naics`.
- To try Nemotron afterwards, on the same GPU: `./run_all.sh nemotron 3 gemma`.

To see what each model needs before running, use `uv run python src/presets.py`.

**6. Read the report and decide.** Open `out/harrier27b/explain_vs_gemma.md` first. `run_all.sh` writes it with `src/explain.py`, which reads the numbers for you. It has six parts:

1. **Verdict.** The rule below, checked line by line, with a yes or no for each check and an overall recommendation.
2. **The numbers, in words.** Each headline metric for both models, with what it means ("of each code's nearest neighbours, 95.6% are in its 4-digit group").
3. **Sector by sector.** Where the large model got better or worse. A model can win overall and lose in the sectors your data are about.
4. **Codes that changed most.** The codes the large model places much better or much worse, with both models' nearest neighbours. Read a few and ask whether the changes make sense to you.
5. **Meaning across sectors.** Pairs of industries from different sectors that one model calls very close and the other doesn't. This is where a model that understands industries better should show it, and the only part where your judgement is the test.
6. **Vector shape and cost.** Vector length, how many directions the vectors use (section 5b), and how long each run took.

The rule, which the verdict applies:
- **Semantic retention** of 0.70 or above. If it's much lower, the fine-tune has overridden the model's sense of meaning (step 8 has the fix).
- A gain of at least **0.02** on R-precision at 4 digits, R-precision at sector level, or semantic retention, and no loss of more than 0.01 on any of them. Smaller differences are within what a rerun can change.
- **Held-out codes** within 0.05 of the trained codes. A bigger gap means the model memorized its training codes.
- **Kernel min eigenvalue** no lower than about −0.00005.
- And, checked by you: its neighbour lists (part 4, and the end of `comparison_vs_gemma.md`) look at least as sensible as the small model's.

If any check fails, keep the small model; it's cheaper to rerun and its results are in this guide. The full side-by-side numbers are in `out/harrier27b/comparison_vs_gemma.md`. To make the report again, or for another pair of presets: `uv run python src/explain.py harrier27b gemma`.

**7. Use the results.** For modelling you need, from the version you chose (for example `out/harrier27b/hier/`), `similarity.parquet`, `pca.parquet`, and `manifest.json`, which records the model, settings and machine that made them. Use them on the server, or copy them to your PC with `scp`. The fine-tuned model in `models/` is only needed to embed new text later.

**8. If something goes wrong:**

| what you see | what to do |
|---|---|
| `uv: command not found` | Run `source ~/.local/bin/env`, or open a new terminal. |
| `git clone` asks for a password and refuses it | GitHub needs a personal access token, not your password, or use `gh auth login` first. |
| `torch.cuda.is_available()` prints `False` | Check the GPU number in step 1, and that `nvidia-smi` works. If it does, the driver may be older than 570. |
| "no kernel image is available for execution on the device" | PyTorch is too old for Blackwell. Run `uv sync` again inside the project folder; don't install torch any other way. |
| "CUDA out of memory" while encoding | In `config.py`, find the preset's block and halve `"batch"`. Run the same command again. |
| "CUDA out of memory" while fine-tuning | Halve `"train_batch"` in the preset's block. If it still fails, also halve `"train_max_tokens"`. |
| Another process appears on your GPU in `nvidia-smi`, or training is much slower than the progress bar first showed | Someone else is using the card. Stop with `Ctrl-c`, pick another free GPU, and rerun. |
| "No space left on device" | The model download filled your home folder: do step 4, then delete `~/.cache/huggingface`. |
| A warning about `apply_yarn_scaling` (Nemotron) | Expected; it doesn't stop the run. |
| Semantic retention far below 0.70 | In `config.py`, raise `"semantic_weight"` to 0.5, or lower `"lora_lr"` to 5e-5, then rerun the hierarchical step: `CUDA_VISIBLE_DEVICES=3 uv run python src/embed_hier.py --preset harrier27b`. |
| The run stopped partway (logged out without tmux, server restarted) | Run the same `./run_all.sh` command again. Finished steps are redone, and results are overwritten cleanly. |

To see the log of an earlier run: `ls out/logs/`, then `less out/logs/<file>` (press `q` to quit).

## 9. How the code works

Here is the code in the order it runs, so you can read it, change it or check it. Every snippet is copied from the code (docstrings and a few lines marked `...` are left out); a comment on the first line names the file and function. You need to read a little Python, but nothing about machine-learning libraries.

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
| `src/plots.py` | the pictures in section 5c | yes |
| `src/presets.py` | lists the presets and which ones fit your GPU | yes |
| `run_all.sh` | runs all of the above in order on the work server | yes |

**Python you will meet in the snippets**, with the nearest R:

| Python | meaning | R |
|---|---|---|
| `A @ B` | matrix product | `A %*% B` |
| `x[::-1]` | the list reversed | `rev(x)` |
| `x[:1]`, `x[1:]` | first element; everything after the first (counting starts at 0) | `x[1]`, `x[-1]` |
| `[f(c) for c in codes if ok(c)]` | a list built by a loop, with an optional filter | `lapply(Filter(ok, codes), f)` |
| `a if cond else b` | one value or the other | `if (cond) a else b` |
| `lambda c: tree.parent[c]` | a small unnamed function | `function(c) tree$parent[[c]]` |
| `np.where(R > 0)[0]` | positions where a condition holds | `which(R > 0)` |
| `x.copy()` | a separate copy, so changing it leaves `x` alone | (R copies automatically) |
| `spearmanr(a, b).statistic` | the correlation from a result object | `cor(a, b, method = "spearman")` |

A "vector of length 1" in this guide means a vector whose norm (its length as an arrow, `sqrt(sum(v^2))`) is 1, not a vector with one element.

The `main()` of `embed_flat.py` does three things:

```python
# src/embed_flat.py, main()
    # 1. One text per code.
    df, tree = common.load_data(args.data)
    texts = common.flat_texts(df)

    # 2. One vector per text.
    print(f"loading {model_name}")
    model = common.load_model(model_name, preset, common.pick_dtype(preset["dtype"]))
    vecs = common.encode(model, texts, preset)

    # 3. Save vectors, similarity table, PCA and a record of the settings.
    common.save_outputs(vecs, df, common.out_dir(args.preset, "flat"), {
```

`embed_hier.py` follows the same pattern with the three layers of section 4 added in between. The rest of this section follows those calls one by one.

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

The comments at the top of `config.py` explain each key.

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
def body_text(row) -> str:
    text = f"{row['title']}. {strip_template(row['description'])}"
    examples = "; ".join(x for x in (row["index_entries"], row["canada_examples"]) if x)
    if examples:
        text += f" Examples: {examples}."
    return text
```

For 311111 the description starts "This U.S. industry comprises establishments primarily engaged in manufacturing dog and cat food from ingredients, such as grains, ...", and the text the model reads starts:

```text
Dog and Cat Food Manufacturing. Manufacturing dog and cat food from ingredients, such as grains, oilseed mill products, and meat products. Examples: Animal feed mills, dog and cat, manufacturing; ...
```

`flat_texts` calls `body_text` for every row, and `path_texts` (layer 1 of the hierarchical version) calls it too and puts the ancestors' titles in front:

```python
# src/common.py
def flat_texts(df: pd.DataFrame) -> list[str]:
    """Texts for the flat version: each code's own words, nothing about the tree."""
    return [body_text(row) for _, row in df.iterrows()]
```

```python
# src/common.py, path_texts()
    out = []
    for _, row in df.iterrows():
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
        out.append(f"{path} > {body_text(row)}" if path else body_text(row))
    return out
```

For 311111 that gives:

```text
Manufacturing > Food Manufacturing > Animal Food Manufacturing > Dog and Cat Food Manufacturing. Manufacturing dog and cat food from ...
```

**To change the text the model reads**, edit `body_text`: both versions build on it. To change only the hierarchical version's path, edit `path_texts`. Rerun both `embed_flat.py` and `embed_hier.py` afterwards.

### From texts to vectors: `encode`

`encode` is where the model runs. Most of the function handles texts longer than the model's window (section 2 has a worked example). First it works out how many tokens of text fit, after the start and end markers and the instruction:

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

`np.add.at(out, owner, x)` adds row k of `x` to row `owner[k]` of `out`; it is the one-line form of a loop over the pieces. Dividing by the total weight would give a weighted average, but the last line rescales to length 1 anyway, and that gives the same direction.

With Gemma's 8,192-token window almost no NAICS text needs cutting; the code matters for models with short windows such as `granite` (512).

### Layer 2: fine-tuning (`src/finetune.py`)

`finetune()` runs four steps; the module's docstring lists them. **Held-out codes.** `choose_holdout` sets aside 10% of the 6-digit codes, drawn with a fixed seed from codes that have siblings. **Pairs.** `build_pairs` pairs every code that isn't held out with its parent, two siblings, a cousin, a code from another subsector of the same sector and two random codes, never repeating a pair:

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

`Tree.wu_palmer` is `2 * lca_depth(a, b) / (depth[a] + depth[b])`: 0.8 for two 6-digit siblings, 0 for codes in different sectors.

**Training.** Before training, the parts of the model that are not trained are frozen, so the GPU keeps no training state for them. For Gemma that is everything but the text part:

```python
# src/finetune.py, finetune()
    frozen = preset.get("freeze", [])
    if frozen:
        for name, param in model.named_parameters():
            if any(f".{part}." in f".{name}." for part in frozen):
                param.requires_grad = False
```

Every weight in the model has a name such as `model.audio_tower.layers.3.weight`; a weight is frozen when one of the `freeze` entries appears in its name as a whole part (the dots on both sides stop `audio_tower` from also matching, say, `audio_tower2`). The pairs and targets made above (`code_pairs` and `scores` inside `finetune()`; `pairs` is the same list under its name inside `target_scores`) then become a table with the texts, and the sentence-transformers library's trainer does the rest:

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

`args` (left out above) holds the settings from `config.FINETUNE` and the preset: learning rate, batch size, one pass through the pairs, 16-bit arithmetic, the seed. `CoSENTLoss` is the scoring rule from section 4: it penalizes the model whenever a pair with a higher target gets a lower cosine similarity than a pair with a lower target.

### Layer 3: blending with ancestors

```python
# src/common.py, blend_with_ancestors()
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

Sectors come first, then 3-digit codes, and so on down, so when a 6-digit code is reached its parent already carries the grandparent, which carries the great-grandparent. `weight` is `BLEND_WEIGHT` in `config.py` (0.5), or `--alpha` on the command line. With 0.5 the parent counts about half as much as the code's own vector, the grandparent about a quarter, and so on; the rescaling at each level makes these approximate.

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

The smallest eigenvalue goes into `manifest.json` as the check from section 1 that the matrix is a valid covariance matrix. The PCA components are the predictors of section 6. The manifest also records the model, the settings, the GPU, a fingerprint of the input CSV and how many minutes the run took.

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

`key[:, None] == key[None, :]` compares every code with every other code at once and gives a True/False table; adding five of them (sector, 3, 4, 5 and 6 digits) counts the levels at which each pair agrees. Every metric is then a short function of the similarity table `S` and this depth table. R-precision, for example:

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

and semantic retention:

```python
# src/evaluate.py, semantic_retention()
    upper = np.triu_indices(len(S), 1)
    cross_sector = lca[upper] == 0
    return spearmanr(S[upper][cross_sector], S_flat[upper][cross_sector]).statistic
```

`np.triu_indices(n, 1)` picks each pair once (the upper triangle of the table, without the diagonal); `lca == 0` keeps the pairs from different sectors.

### Reading the results for you: `src/explain.py` and `src/plots.py`

`explain.py` imports `evaluate.py` and runs the same metric functions on two presets, so its numbers always match `comparison.md`. Its verdict is the decision rule of section 8, step 6, written as constants at the top of the file:

```python
# src/explain.py
MIN_RETENTION = 0.70  # semantic retention below this means meaning was lost: never switch
MIN_GAIN = 0.02       # a gain smaller than this is within run-to-run noise
MAX_LOSS = 0.01       # a drop bigger than this on a headline metric counts as losing
MAX_HELDOUT_GAP = 0.05  # held-out codes may score at most this much below trained ones
HEADLINE = ["R-precision 4-digit", "R-precision sector", "semantic retention"]
```

`HEADLINE` names the metrics the gains and losses are measured on. Change any of them there if you settle on a different rule. `plots.py` also reuses `evaluate.lca_matrix`, and uses scikit-learn's `PCA` and `TSNE` for the maps. Neither script changes any file in `out/<preset>/<version>/`; they only read them.

### Running everything: `run_all.sh`

On the work server `run_all.sh` calls the scripts above in this order: `presets.py` (to show which presets fit), then, if you named a preset to compare with and it hasn't been built, `embed_flat.py` and `embed_hier.py` for that one; then `embed_flat.py` and `embed_hier.py` for your preset, `evaluate.py`, `plots.py`, and, with a comparison preset, `evaluate.py --also` (which adds that preset's results as extra columns of the same table) and `explain.py`. Everything the scripts print goes to one log file per run in `out/logs/`. Section 8 shows how to start it.

## 10. Glossary

| term | meaning |
|---|---|
| ablation | Switching off one part of a method to see what that part contributes. |
| batch | The group of examples used in one training step: 32 pairs here. |
| bf16, fp16, fp32 | Ways of storing numbers in 16 or 32 bits. 16-bit is faster and uses half the memory, with enough precision for this work. |
| chunk | A piece of a long text, short enough for the model's context window (section 2). |
| context window | The most tokens a model reads at once: 8,192 for EmbeddingGemma 2. |
| CoSENT | The loss used for fine-tuning. It penalizes the model when a pair with a higher target gets a lower cosine similarity than a pair with a lower target. |
| cosine similarity | How closely two vectors point the same way, from -1 to 1. Read it as a ranking. |
| covariance kernel | A similarity matrix used as the covariance of effects in a statistical model. |
| CUDA | NVIDIA's software that lets programs run arithmetic on the GPU. |
| driver | The program that lets the operating system use the GPU. |
| eigenvalue | The variance along one independent direction of a covariance matrix. A valid one has none below zero. |
| embedding | The vector a model produces for a text; also the act of producing it. |
| epoch | One pass through all the training pairs. |
| fine-tuning | Training an already-trained model a little more, on a specific task. |
| GPU | Graphics card. It does the heavy arithmetic. |
| gradient | For each weight, the direction of change that would reduce the loss. |
| gradient checkpointing | Saving memory during training by recomputing intermediate results instead of storing them. |
| Gram matrix | The matrix of dot products between every pair of a set of vectors. Always positive semidefinite. |
| held-out | Data kept out of training, to test whether the model learned a general rule. |
| Hugging Face | A public online library of models, from which models download. |
| jitter | A tiny number added to a matrix's diagonal so rounding errors don't stop it being a valid covariance. |
| L2-normalize | Rescale a vector to length 1, keeping its direction. |
| learning rate | The size of each training step. |
| LoRA | Low-Rank Adaptation: fine-tuning small add-on tables instead of every weight, to save memory. |
| loss | A single number measuring how wrong the model is. Training makes it smaller. |
| lowest common ancestor | The deepest code above both of two codes in the NAICS tree. |
| MRR | Mean reciprocal rank: the average of 1/rank of the right answer. 1.0 means always first. |
| neural network, model | A long chain of arithmetic with millions of adjustable weights that turns text into a vector. |
| optimizer | The algorithm that turns gradients into weight changes (AdamW here). |
| overfitting | Memorizing the training examples instead of learning the general pattern. |
| Parquet | A compact file format for tables, readable from R (`arrow`) and Python (`pandas`). |
| PCA | Principal component analysis: a few uncorrelated columns that capture most of the variation in many columns. |
| positive semidefinite (PSD) | The property a covariance matrix must have. Gram matrices always have it. |
| preset | A named bundle of settings in `config.py`, one per model: `gemma`, `granite`, `harrier`, `nemotron`, `harrier27b`, or `auto` to pick one that fits the GPU. |
| PyTorch | The library that does the arithmetic on the GPU. |
| R-precision | The share of a code's R nearest neighbours that belong to its family of R codes. |
| semantic retention | How well a variant keeps the flat version's ordering of pairs from different sectors. |
| semantic weight | The share of the fine-tuning target taken from meaning rather than the tree (0.25). |
| Spearman correlation | A correlation computed on ranks. |
| token | The unit a model reads: a word or part of a word, about three-quarters of a word on average. |
| tokenizer | The part of a model that splits text into tokens. |
| vector | A list of numbers: 768 per NAICS code with `gemma`; the length depends on the model. |
| VRAM | The GPU's own memory. |
| weights, parameters | The adjustable numbers inside a model. |
| Wu-Palmer similarity | Tree closeness: 2 × depth of the lowest common ancestor ÷ (depth of a + depth of b). |
