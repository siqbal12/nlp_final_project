# M3 Topic Models: Methods, Results, and Discussion

*Note: The explanations, code debugging, and md file written are assisted by AI, but the analysis pipeline is designed by ourselves.* 

## Methods

The project asks whether headline topics add information about next-week stock-return direction alongside sentiment and historical Fama–French factors. A headline about an earnings surprise and one about a product launch can convey similar sentiment through different events. A topic representation keeps some of that distinction for the supervised comparison.

The document was one original headline per source article ID. Multiple links to the same article did not multiply its influence during fitting. Each valid company link was retained when creating weekly features. The initial training period (January 2021 to December 2023) contained 86,912 headlines, of which 86,911 had at least one retained term. Lowercasing, unigram tokenization, stop-word removal, limited wrapper cleanup, and a minimum training document frequency of five produced a vocabulary of 10,039 terms. We fit NMF and spherical K-means on L2-normalized TF-IDF and LDA on word counts. We froze the vocabulary, IDF, and fitted profiles before applying them to 2025–2026 Q3.

We compared 5, 8, 12, and 16 topics on 2024 validation headlines. The primary coherence measure was mean pairwise NPMI for the top ten terms per topic. Its common reference contained 22,556 distinct 2024 token strings after excluding exact token matches to training headlines. We screened out fits with unused leading topics or a single topic leading over 75% of scored validation headlines where feasible. Among fits within 0.02 of the best eligible NPMI in each family, we chose the most diverse top terms and used smaller K to break ties. We checked c_v on the same reference, following the indirect coherence approach from Lecture 5 and HW3. We measured seed sensitivity by matching each repeated fit's topic profiles to the primary fit by cosine similarity.

Weekly factors average normalized article weights for NMF and inferred topic proportions for LDA. For spherical K-means, each factor is the share of linked articles assigned to one cluster. The denominator is M1's total linked headline count for the week. The feature tables retain no-news weeks with zeros. M4 uses the same company-week keys and M1's quarterly splits when comparing these factors with the other feature blocks.

## Results

| Representation | K | NPMI | c_v | Top-word diversity | Largest leading-topic share |
|---|---:|---:|---:|---:|---:|
| NMF | 16 | −0.170 | 0.471 | 0.800 | 33.3% |
| LDA | 16 | −0.108 | 0.430 | 0.863 | 12.7% |
| Spherical K-means | 5 | −0.065 | 0.435 | 0.960 | 47.2% |

The topic counts stayed the same when ranked by c_v within each family. Direct NPMI favored spherical K-means across the three candidates, while c_v favored NMF. LDA's best direct NPMI was at K=5 (−0.094). K=16 was within 0.02 of that score, had higher diversity, and gave the best c_v among the LDA fits. All three candidates scored all 29,746 validation articles. Their tables retain all 2,600 validation company-weeks, including 58 without news.

Analyst price-target revisions appear in each representation (NMF topic 1, LDA topic 13, and spherical cluster 2). The 2024 examples include Citigroup maintaining its buy rating on AT&T and raising its target (article 36898133) and Morgan Stanley raising its target on Union Pacific (38465814). NMF also separates reported EPS and sales versus estimates (topic 9, NPMI 0.399, c_v 0.855) from earnings previews (topic 15). LDA recovers a wider earnings and guidance topic (topic 3) and a clinical and regulatory news topic (topic 4). The five spherical clusters compress those distinctions. Its largest cluster combines company announcements, earnings, and other news (47.2% of validation headlines).

Seed repeats gave average matched-topic cosines of 0.958 for NMF, 0.600 for LDA, and 0.886 for spherical K-means. The weakest NMF match was 0.002, so at least one topic could not be recovered under one seed despite a high average. LDA had the lowest average matched cosine and a mean top-word Jaccard overlap of 0.294. Its topic names are best read as descriptions of this fitted run.

## Discussion

The most useful distinctions for interpretation were analyst revisions, earnings reports versus previews, and drug trial or regulatory news. Some topics reflect how the publisher writes headlines. NMF's general price-target topic and its Morgan Stanley topic share five of their top ten terms. Its “whale alerts” and “unusual options” topics separate different headline formats around related trading activity. The Tesla and Musk topic led 33.3% of NMF assignments, so the weights can partly reflect the identity and coverage of prominent issuers.

Direct coherence was negative on average. The share of top-term pairs never observed together in the 2024 reference was 32.1% for NMF, 22.5% for LDA, and 21.3% for spherical K-means. These pairs score −1 in the direct measure. Short headlines and alternative phrases can make pairwise evidence sparse, while examples such as earnings surprises still have strong individual-topic coherence. The c_v comparison and the actual headlines give complementary checks on interpretation.

The narrow wrapper cleanup at NMF K=8 moved the dominant share from 69.5% to 74.6%, and c_v changed from 0.436 to 0.433. This single comparison gives little reason to remove more terms or change the current preprocessing across the grid. A follow-up could give identical normalized training headlines equal total weight when fitting NMF. After base tokenization, 86,912 training articles yielded 69,850 distinct nonempty token strings. Such weighting would test sensitivity to repeated phrasing while preserving the frequency of published articles when forming weekly factors.

For the downstream comparison, NMF provides the clearest interpretation of individual events, and spherical K-means is a useful lower-dimensional alternative. LDA tests a different soft representation, with greater sensitivity to initialization. Whether any of these features help predict returns is a separate question for M4's matched chronological comparisons.

## Handoff and citations

Use the three `weekly_topics_*.csv` tables with their associated topic IDs in [topic_interpretations_reviewed.csv](topic_interpretations_reviewed.csv). The [coherence sensitivity table](validation_coherence_sensitivity.csv) and [original quality figure](topic_quality.png) show the tested topic counts. The figure shows direct NPMI and top-term diversity across K. Stars mark the three exported configurations. If the report is tight on space, use the comparison table or the figure.

For an unpenalized coefficient analysis, in 2024 the topic columns in each table sum to M1's `has_news` indicator because every linked article was scored. With that indicator retained, use a reference topic or another identifiable parameterization for coefficient interpretation.

Sources: M1's weekly data release and `Shared_Utilities_Usage_Example.ipynb` for the corpus and cutoff. Ron Yurko, 46-924 Fall 2026, [Lecture 3](../../nlp-lec3-fall26-annotated.pdf) for NMF and spherical K-means, [Lecture 4](../../nlp-lec4-fall26-annotated.pdf) for LDA, and [Lecture 5](../../nlp-lec5-fall26-annotated.pdf), pp. 10–15, for direct and indirect coherence. The [HW3 notebook](../../hw3_assignment.ipynb) motivated checking coherence with a second measure. The representative headlines above are identified by M1's source article IDs.

