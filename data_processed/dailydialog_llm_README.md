# DailyDialog-LLM: virtual multi-annotator soft labels for DailyDialog

Ekman-7 soft emotion labels for all 102,979 utterances of DailyDialog, produced
by sampling a large language model five times per utterance and keeping the
vote distribution rather than a single label.

These are the annotations used as the `DailyDialog-LLM` source in:

> Keito Inoshita and Takato Ueno. "Bayesian Spectral Emotion Transition Discovery
> from Multi-Annotator Disagreement." *2026 IEEE International Conference on Data
> Mining (ICDM)*, Shenyang, China, 2026. To appear.

## Files

| File | What it is |
|---|---|
| `data_processed/dailydialog_llm_softlabels.csv.gz` | the annotations, 102,979 rows, keyed by `(dialog_id, turn_id)` |
| `bsetd/join_dailydialog_llm_text.py` | attaches the utterance text from your own copy of DailyDialog |
| `data_processed/dailydialog_llm_README.md` | this file |

The utterance text is **not** included. DailyDialog is distributed by Li et al.
(2017) under CC BY-NC-SA 4.0, so rather than redistribute it we key the
annotations to the official release and give you the join. The join is exact:
the script refuses to write anything unless all 102,979 rows match.

Note that the rest of this repository is MIT-licensed, but this one data file
is not; see **Terms** at the bottom.

## How the labels were produced

Each utterance was presented to `gpt-5.4-mini` five times as five independent
annotators, with the three preceding utterances as context.

- model: `gpt-5.4-mini` (OpenAI Batch API)
- samples per utterance: 5, each a separate request
- temperature: 1.0
- `max_completion_tokens`: 10
- label set: `neutral, joy, sadness, fear, anger, surprise, disgust`
- context: the three preceding utterances of the same dialogue, if any
- generated: May 2026

System prompt, verbatim:

```
You are one of five independent annotators labeling the emotion of single
utterances drawn from natural English dialogues. Choose exactly one Ekman
emotion category from this set: neutral, joy, sadness, fear, anger, surprise,
disgust. Your judgment is your own and may differ from other annotators.
Respond with the single category word and nothing else.
```

User prompt template:

```
Recent dialog context:
- {utterance t-3}
- {utterance t-2}
- {utterance t-1}

Target utterance: {utterance t}

Your single-word emotion label:
```

The five returned words are counted into `votes_*` and normalised into `p_*`.
The design follows the AnnoLLM framing of an LLM as a virtual annotator.

## Schema

| Column | Type | Meaning |
|---|---|---|
| `dialog_id` | str | `dd_00000` .. `dd_13117`, see below |
| `turn_id` | int | 0-based position of the utterance in its dialogue |
| `split` | str | `train` / `validation` / `test`, implied by `dialog_id` |
| `speaker_id` | str | `{dialog_id}_spk_{turn_id % 2}`; DailyDialog dialogues strictly alternate |
| `dd_hard_label` | str | DailyDialog's own gold label, mapped to the Ekman-7 names |
| `n_raters` | int | always 5 |
| `votes_{emotion}` | int | how many of the 5 samples chose that category; the seven sum to 5 |
| `p_{emotion}` | float | `votes / 5`; the seven sum to 1 |
| `llm_modal_label` | str | the category with the most votes (ties broken by the canonical order) |
| `has_disagreement` | bool | the 5 samples were not unanimous |

Canonical category order throughout: `neutral, joy, sadness, fear, anger,
surprise, disgust`.

### How `dialog_id` maps to DailyDialog

The dialogues of the official release are numbered consecutively, train first:

| Range | Split | Count |
|---|---|---|
| `dd_00000` – `dd_11117` | train | 11,118 |
| `dd_11118` – `dd_12117` | validation | 1,000 |
| `dd_12118` – `dd_13117` | test | 1,000 |

Within a dialogue, `turn_id` is the 0-based index after splitting the line on
`__eou__` and discarding empty fragments. `join_with_dailydialog.py` implements
exactly this and verifies the row count, so you do not need to re-derive it.

## Joining the text back on

```bash
# from the official release (a directory with train/, validation/, test/)
python -m bsetd.join_dailydialog_llm_text --dailydialog-dir /path/to/dailydialog

# or from the HuggingFace mirror
python -m bsetd.join_dailydialog_llm_text --source hf
```

Requires `pandas` (and `datasets` for `--source hf`). Writes
`dailydialog_llm_softlabels_with_text.parquet`.

## What the labels look like

| | |
|---|---|
| utterances | 102,979 |
| dialogues | 13,118 |
| samples per utterance | 5 |
| not unanimous | 12.47% |
| no majority (top category ≤ 2 of 5) | 0.42% |
| modal label equals DailyDialog's gold label | 78.32% |

Marginal distribution of the modal label, against DailyDialog's own labels:

| | neutral | joy | sadness | fear | anger | surprise | disgust |
|---|---|---|---|---|---|---|---|
| LLM modal | 76.44% | 11.51% | 2.42% | 2.07% | 3.23% | 3.68% | 0.66% |
| DailyDialog gold | 83.10% | 12.51% | 1.12% | 0.17% | 0.99% | 1.77% | 0.34% |

The LLM assigns non-neutral categories somewhat more readily than the original
annotation, most visibly for `fear`.

## Please read this before building on the data

These are **not** a substitute for human multi-annotator labels, and our own
paper says so. Two findings bear directly on how far they can be pushed.

1. **The transition structure survives.** Running our pipeline on these labels
   and on human labels for the same utterances gives a Pearson correlation of
   **0.979** over the 42 off-diagonal cells of the 7x7 transition matrix. For
   recovering *which* emotion transitions exist, the source of the soft labels
   turned out not to matter.

2. **The uncertainty does not.** Only **12.5%** of utterances draw any
   disagreement among the five samples here, against **72.6%** among five human
   raters in EmotionLines, an order of magnitude lower. The model reproduces the
   modal label structure while strongly compressing the shape of human
   uncertainty. This is consistent with what the AnnoLLM-style literature
   reports.

So: usable as a large-scale, structurally faithful stand-in for *modal* label
patterns; not usable as evidence about human annotator disagreement itself.

Three further caveats. The labels inherit whatever biases `gpt-5.4-mini` carries.
Each utterance was labelled with only three turns of preceding context, so
long-range context is not reflected. And the five samples are five draws from
one model, not five annotators with different backgrounds, so their spread is
sampling variance and not perspectival disagreement.

## Terms

The annotations in `dailydialog_llm_softlabels.csv.gz` are released under
**CC BY-NC-SA 4.0**, matching the licence of the corpus they annotate. Please
cite both the DailyDialog paper and ours.

DailyDialog itself is **not** included here and remains under its own licence:

> Yanran Li, Hui Su, Xiaoyu Shen, Wenjie Li, Ziqiang Cao, and Shuzi Niu.
> "DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset."
> *Proceedings of the Eighth International Joint Conference on Natural Language
> Processing (IJCNLP 2017)*, Taipei, Taiwan, pp. 986-995. ACL Anthology I17-1099.

The labels were generated through the OpenAI API; your own use of them is
subject to whatever terms apply to you as an OpenAI customer, which we cannot
grant on your behalf.

## Contact

Questions about the annotations, the prompt, or the pipeline are welcome. Please
open an issue on this repository.
