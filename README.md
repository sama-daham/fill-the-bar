# Fill the Bar

Type a lyric line with a blank, pick an artist, and a language model fills it in the way that artist might.

```
.venv/bin/python src/fill.py "All I've got ___"
```

A few hand-picked fills:

```
21 Savage        All I've got is smoke, smoke
Travis Scott     All I've got is these racks
Kendrick Lamar   All I've got time for is real life
The Weeknd       All I've got is love
```

It covers seven artists: Don Toliver, Drake, 21 Savage, Kendrick Lamar, SZA, Travis Scott and The Weeknd. I built it with Claude Code as a way to learn PyTorch.

## How it works

Each training example is a real line with one to five neighboring words hidden. The answer moves to the end, so a model that only reads left to right can still use the words on both sides of the blank:

```
<drake> I left my<blank> inside the car<fill> keys<end>
```

One model covers all seven artists. The tag at the front is the only thing that changes between them.

I trained two kinds of model:

- **From scratch:** a 5.2M-parameter GPT with its own tokenizer (4 blocks, 4 attention heads, 8,000 tokens).
- **Fine-tuned:** DistilGPT-2, with special tokens for the artists and the blank. The final version can also read up to two previous lines.

When you ask for a fill, the model writes 20 candidates. A plain DistilGPT-2 then checks how naturally the rest of the line follows each one, and the worse half is dropped.

## Results

These are from 5,750 lines in songs the models never trained on. Loss measures how surprised the model was by the real missing words, so lower is better.

| Model | Loss per line |
|---|---|
| From scratch | 14.83 |
| DistilGPT-2, no previous lines | 12.92 |
| DistilGPT-2, two previous lines | **12.47** |

**Did it learn style, or just general lyrics?** To check, I score the real missing words under all seven artist tags and count how often the correct tag makes them most likely. Without previous lines, the fine-tuned model picks the right artist **26.3%** of the time, compared with 14.3% by chance. Each artist counts equally, so artists with more songs don't dominate.

| 21 Savage | SZA | Kendrick Lamar | Don Toliver | The Weeknd | Drake | Travis Scott |
|---|---|---|---|---|---|---|
| 36% | 32% | 28% | 25% | 25% | 22% | 17% |

What I learned:

- **Style is real but modest.** The artist tag nudges the model's choices, but common English does most of the work. Given "I left ___ at home," five of the seven artists offered "her."
- **Previous lines help mainly through repetition.** On validation songs, about 90% of the gain came from words that had already appeared in those lines.

## Limitations

- Rhyme is weak.
- Some fills are ungrammatical, or trail off when the blank ends the line. The quality check only looks at the words after the blank, so it can't help there.
- Fills can include explicit language and slurs, because the lyrics do.
- The model can only reflect the songs in its dataset, which may miss recent albums.

## Run it yourself

The lyrics and trained models aren't included, because the lyrics belong to their rights holders. The scripts rebuild both. I trained on a 16 GB Mac, and the two training runs took about 1 hour 40 minutes in total.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p data

.venv/bin/python src/load_data.py      # download the seven artists' songs
.venv/bin/python src/prepare_data.py   # clean them and split by song
.venv/bin/python src/dataset.py        # build the tokenizer

.venv/bin/python src/train.py --base distilgpt2 --lr 5e-5 --tag-lr 2e-3 \
    --batch-size 64 --epochs 10 --patience 2 --name distil-tags
.venv/bin/python src/train.py --base distilgpt2 --init distil-tags --context 2 \
    --lr 5e-5 --tag-lr 2e-3 --batch-size 64 --epochs 5 --patience 2 --name distil-context

.venv/bin/python src/fill.py           # asks you for lines
```

## Data

Lyrics come from [`theelderemo/genius-lyrics-cleaned`](https://huggingface.co/datasets/theelderemo/genius-lyrics-cleaned) on Hugging Face: 1,909 songs, or 55,322 lines after cleaning. Verses by guests are removed. Songs are split about 80/10/10, with different versions of a song kept in the same split so the test stays fair.

This is a personal, non-commercial project and isn't affiliated with any of the artists.
