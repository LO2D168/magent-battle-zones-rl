# Open questions for the course staff

| Topic | Evidence | Working decision |
|---|---|---|
| Baselines during training | PDF §4 mentions a base policy in a broad list and explicitly forbids training with provided baselines | Treat all provided baselines as evaluation-only. Use Random, team-developed opponents and permitted self-play. Do not tune with official outcomes. |
| Subtask A Easy base | PDF §4 requires a base for every matrix row but announces a Hard base only | Ask which file is authorized for Easy and whether the Hard base has been released. Preserve both entries in the validation matrix. |
| Updated course links and dates | PDF §§3–5 says Kaggle instructions will be updated and 25 Nov is planned | Verify on the course page. Keep dated evidence of any official changes. |
| Course material distribution | PDF forbids inter-team code or policy sharing and gives a course dataset/repository installation path | Use the instructor's authorized attachment. Keep the PDF, ZIP, source, original notebook and staff weights outside the team repository until permission is established. |
| B delivery format and score | Table 1, §5 and starter cell 22 describe evaluation delivery at different levels of detail. §5 labels scoring provisional. | Freeze B code plus A notebooks, prepare executed B and full analysis source, confirm format and formula before freeze. |
| Results JSON schema | PDF requires filenames and metrics with no supplied schema | Project schema is provisional. Adopt instructor format if issued before freeze. |
| Seed details | Starter cell 10 fixes map seeds, cell 20 uses Random seed 7, stochastic Torch policy samples actions | Use the exact evaluator with seed 20261216, Random seed 7, and seed the Torch stream once per opponent pairing. Log any official additional seed requirements. |
