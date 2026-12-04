# Sentence-BERT (SBERT) Research

## What is SBERT?

Sentence-BERT (SBERT) is a machine learning approach that helps computers compare the meaning of text instead of only looking for matching words. It builds on BERT and is designed to make sentence comparisons more efficient.

For example, "fixing computer problems" and "IT troubleshooting" use different words but describe similar activities. This is useful for our project because resumes and job descriptions may describe the same skills differently.

## How does SBERT work?

1. Break the input text into tokens.
2. Use a transformer encoder to understand the tokens in context.
3. Combine the token representations into a sentence embedding (a vector of numbers).
4. Compare the embeddings using cosine similarity.

We can start with the free pretrained `all-MiniLM-L6-v2` sentence transformer. It produces

### Example embeddings

| Text               | Simplified embedding |
| ------------------ | -------------------- |
| Python programming | [0.8, 0.6, 0.2]      |
| Python development | [0.7, 0.5, 0.3]      |
| Graphic design     | [0.1, 0.2, 0.9]      |

These are made-up three-dimensional vectors for explanation, not actual model outputs.

## Cosine similarity

Cosine similarity measures how closely two vectors point in the same direction.

$$
\text{similarity}(A,B)=\frac{A\cdot B}{\|A\|\|B\|}
$$

For Python programming and Python development:

- A = [0.8, 0.6, 0.2]
- B = [0.7, 0.5, 0.3]
- Dot product = (0.8 x 0.7) + (0.6 x 0.5) + (0.2 x 0.3) = 0.92
- Length of A = sqrt(1.04) = approximately 1.020
- Length of B = sqrt(0.83) = approximately 0.911
- Cosine similarity = 0.92 / sqrt(1.04 x 0.83) = approximately 0.990

The score ranges from -1 to 1. A higher score generally indicates stronger semantic similarity, but it is not a probability or proof of skill equivalence.

### Example similarity matrix

| Job requirement         | Python |  SQL |   ML | Azure |
| ----------------------- | -----: | ---: | ---: | ----: |
| Python development      |   0.96 | 0.24 | 0.35 |  0.12 |
| Database administration |   0.25 | 0.89 | 0.18 |  0.22 |
| ML algorithms           |   0.42 | 0.15 | 0.92 |  0.19 |
| AWS                     |   0.18 | 0.21 | 0.16 |  0.65 |
| Docker                  |   0.12 | 0.10 | 0.08 |  0.18 |

We select the highest score for each job requirement. As an initial experiment, we can try these thresholds:

- 0.80 or higher: candidate match
- 0.50 to below 0.80: candidate partial match
- Below 0.50: potential missing evidence

| Requirement             | Closest resume skill    | Example score | Example status                    |
| ----------------------- | ----------------------- | ------------: | --------------------------------- |
| Python development      | Python programming      |          0.96 | Matched                           |
| Database administration | SQL database management |          0.89 | Matched                           |
| ML algorithms           | Machine learning        |          0.92 | Matched                           |
| AWS                     | Microsoft Azure         |          0.65 | Partial (related experience only) |
| Docker                  | Microsoft Azure         |          0.18 | Missing evidence                  |

All scores in this matrix are hypothetical. We need to tune thresholds on validation data and check skill equivalence separately. Azure experience does not establish AWS experience.

## Python code example

Install the library in a Python virtual environment:

```bash
pip install sentence-transformers
```

```python
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

resume = [
    "Python programming",
    "SQL database management",
    "Machine learning",
    "Microsoft Azure",
]

job_description = [
    "Python development",
    "Database administration",
    "ML algorithms",
    "AWS cloud computing",
    "Docker",
]

# Convert text into embeddings
resume_embeddings = model.encode(resume)
job_embeddings = model.encode(job_description)

# Compare each requirement against all resume skills
similarities = util.cos_sim(job_embeddings, resume_embeddings)

for i, requirement in enumerate(job_description):
    best_index = similarities[i].argmax().item()
    score = similarities[i][best_index].item()

    if score >= 0.8:
        status = "Candidate match"
    elif score >= 0.5:
        status = "Candidate partial match"
    else:
        status = "Potential missing evidence"

    print(f"Requirement: {requirement}")
    print(f"Closest resume skill: {resume[best_index]}")
    print(f"Similarity: {score:.2f}")
    print(f"Status: {status}\n")
```

## Overall skill score

Required skills should count more than preferred skills. One possible approach is to give required skills a weight of 2 and preferred skills a weight of 1. Matched skills earn full credit, partial skills earn half credit, and missing evidence earns zero credit.

| Skill            | Priority  | Example status | Points |
| ---------------- | --------- | -------------- | -----: |
| Python           | Required  | Matched        |      2 |
| SQL              | Required  | Matched        |      2 |
| Machine learning | Preferred | Matched        |      1 |
| AWS              | Required  | Partial        |      1 |
| Docker           | Preferred | Missing        |      0 |

Example weighted coverage = 6 / 8 x 100 = 75%.

This is a proposed scoring method, not a validated measure of job fit or hiring probability.

combining their scores.

## Limitations

- Related skills are not always equivalent, such as Java and JavaScript or Azure and AWS.
- SBERT may overlook negation, such as "no Python experience."
- Long documents may exceed the model's input limit.
- Fine-tuning requires labeled data and may reflect biases in those labels.
  .

## References

- Devlin et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805).
- Reimers and Gurevych (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084).
- [Sentence Transformers documentation](https://www.sbert.net/).
- [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- [Scikit-learn cosine similarity documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).
