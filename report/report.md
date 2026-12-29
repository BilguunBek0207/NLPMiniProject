# Can a language model fix Mongolian speech-to-text errors?

## Summary

- **Yes, by a lot.** Wrong words fall from **30.9% to 11.2%** on 2,909 test clips.
- **Almost all of the gain comes from simple n-gram models inside the search** (30.8% to 11.8%). The GPT adds 0.6 points more.
- **When the language model acts matters more than which one it is.** Used only after the search, the letter n-gram, the word n-gram and the GPT all stop at about 24%.
- **Earlier sentences did not help.** This differs from the Stanford report that we followed.

## 1. Question

MMS, a speech model from Meta, writes down the letters it hears. It does not know which words exist, so it writes *төлөвлгөөч бус* for *төлөвлөгөө ч бус* ("not a plan").
A language model knows which text is likely. We ask three things: does it help, which kind helps most, and why?

The Stanford report did this for brain signals: a neural network, then an n-gram model, then a large language model that chooses among candidates. With context, their error rate went from 16.7% to 14.0%. We do the same with Mongolian speech.

## 2. Data

| Part | Clips | Talks | Hours | Use |
|---|---|---|---|---|
| Dev | 1,317 | 276 | 1.6 | Choosing all weights |
| Test | 2,909 | 608 | 3.6 | Results |

- **Speech:** WorldSpeech-mn, with church conference talks and debates of the Mongolian parliament. A conference or parliament day is never in both parts.
- **Text for the n-grams:** 120 million letters of Mongolian web pages (FineWeb2). We removed 1,723 of 62,269 pages because they share six words in a row with our speech data. Otherwise the model could have read the answers.

**Two problems in the data that we found and handled:**

1. **Cut clips.** Many transcripts end in the middle of a word. On dev, the last word is missing from what MMS heard in 95% of the longer clips, the second-last in 49% and the third-last in 17%. We therefore do not score the first word and the last three words, for any method.
2. **Two letters that look the same.** MMS writes "ѳ" where the transcripts have "ө". They look identical but are different characters. Without a repair, the dev error rate of MMS looks 3 to 4 points worse than it is. All methods get the repair.

## 3. Methods

| Method | Idea |
|---|---|
| Greedy | Take the best letter in every 20 ms step |
| Spelling dictionary | Replace an unknown word by the most frequent known word that is one letter away |
| Beam search | Keep the 50 best beginnings of the sentence instead of one |
| + letter n-gram | Also ask: how likely is this letter after the last 7? |
| + word n-gram | Also ask: how likely is this word after the last 2? |
| + GPT | Let a neural model (125M parameters) score the 50 finished candidates |
| + earlier sentences | The GPT also sees up to 5 earlier clips of the same talk |

The search looks for the sentence with the highest

`log P(sentence | sound) + α · log P(sentence | language model) + β · number of words`

α says how much we trust the language model. β is needed because every extra word lowers the probability, so the model would prefer short sentences. Both were chosen on dev.

The n-gram models and the beam search are written from scratch. Tests check that probabilities add up to 1, and that the search finds the same values as trying every possible path.

## 4. Results on the test set

WER is the share of wrong words, CER the share of wrong letters. Lower is better.

| Method | WER % | 95% range | CER % | Church WER | Parliament WER |
|---|---|---|---|---|---|
| Greedy | 30.9 | 29.5 to 32.3 | 8.3 | 27.7 | 41.4 |
| Greedy + spelling dictionary | 24.7 | 23.6 to 25.8 | 7.8 | 22.1 | 33.3 |
| Beam search, no language model | 30.8 | 29.4 to 32.2 | 8.3 | 27.6 | 41.3 |
| Beam + letter n-gram | 12.5 | 11.8 to 13.1 | 4.5 | 11.4 | 15.9 |
| Beam + word n-gram | 19.0 | 18.2 to 19.8 | 6.3 | 17.5 | 23.9 |
| Beam + both n-grams | 11.8 | 11.2 to 12.4 | 4.4 | 11.0 | 14.6 |
| Beam + GPT, no n-gram | 24.2 | 23.0 to 25.4 | 7.1 | 21.6 | 32.8 |
| **Both n-grams + GPT** | **11.2** | 10.6 to 11.8 | 4.4 | 10.4 | 14.0 |
| Both n-grams + GPT + earlier sentences | 11.2 | 10.6 to 11.8 | 4.4 | 10.3 | 14.2 |

![WER of every method](figure_methods.png)

Are the differences real? We compare two methods on the same 1,000 random re-draws of the talks.

| Question | Change in WER | 95% range | Answer |
|---|---|---|---|
| Does a spelling dictionary help? | -6.2 | -6.6 to -5.7 | Yes |
| Does beam search alone help? | -0.1 | -0.3 to 0.0 | Not clear |
| Does the letter n-gram help the beam search? | -18.3 | -19.4 to -17.2 | Yes |
| Does the word n-gram help the beam search? | -11.8 | -12.7 to -10.9 | Yes |
| Is the word n-gram better than the letter n-gram? | +6.6 | +6.1 to +7.0 | No, worse |
| Does the GPT help after both n-grams? | -0.6 | -0.8 to -0.5 | Yes, a little |
| Do earlier sentences help the GPT? | 0.0 | -0.1 to +0.1 | Not clear |

## 5. Why?

### Why does beam search alone not help?
It searches better, but for the same thing: the most likely letters for the sound. The correct words are often not even among its 50 best sentences: a perfect judge would still leave 22.5% wrong words. A better search needs new knowledge, and only the language model brings it.

### Why do n-grams help so much?
Most mistakes of MMS are small: one or two wrong letters that make a word that does not exist. For an n-gram such a word is very unlikely. Both n-grams together repair 4,453 of the 6,852 wrong words (65%) and break only 145 words that were right.

| Kind of mistake | Greedy | Both n-grams | Change |
|---|---|---|---|
| Wrong vowel | 1,533 | 284 | -81% |
| Wrong consonant | 2,820 | 859 | -70% |
| Very different word | 1,718 | 916 | -47% |
| Word missing, split or joined | 781 | 485 | -38% |

Vowels improve most. In Mongolian, the other vowels of the word largely decide which vowel can follow (vowel harmony), so a model that sees the last 7 letters can predict them well. This reason is our interpretation; we did not test it separately.

![Words fixed and broken](figure_fixed_and_broken.png)

### Why does the letter n-gram beat the word n-gram?
Not because it knows more Mongolian. By itself, the word n-gram predicts the correct text slightly *better*:

| Language model | Bits per letter (lower is better) | Prefers the correct sentence to the greedy mistake |
|---|---|---|
| Letter n-gram | 1.65 | 94.7% |
| Word n-gram | 1.59 | 92.2% |
| GPT | 1.58 | 95.9% |

We found two reasons.

**1. Timing.** The letter model speaks after every letter. The word model must wait until the word is complete, and by then the right beginning may already be thrown away. We tested this by giving the models only the finished candidates:

| Language model | Only after the search | Inside the search |
|---|---|---|
| Letter n-gram | 24.2% | 12.5% |
| Word n-gram | 24.6% | 19.0% |
| Both n-grams | 24.1% | 11.8% |
| GPT | 24.2% | not tested, too slow |

After the search all models are equally good. The big difference appears only inside it. A wider search does not solve this: with 250 instead of 50 beginnings, the word n-gram improves only from 19.7% to 19.0% (500 test clips).

**2. Rare words.** Mongolian builds words by adding endings, so many correct word forms are rare. The word model has a fixed list. The letter model can build a new word from known pieces.

| How often the word is in the training text | Words | Letter n-gram, wrong | Word n-gram, wrong |
|---|---|---|---|
| More than 10,000 times | 8,118 | 6.7% | 8.1% |
| 101 to 10,000 times | 12,316 | 10.6% | 16.9% |
| 3 to 100 times | 2,079 | 25.5% | 40.3% |
| 0 to 2 times | 465 | 60.4% | 74.6% |

The spelling dictionary shows the same weakness more strongly. It "corrects" rare but right words, and its errors on the rarest words rise from 69% to 85%.

### Why does the GPT add so little?
- **It can only choose, not write.** Even a perfect judge would leave 22.5% wrong words with the candidates of a search without language model, which is worse than the letter n-gram alone.
- **The n-grams have already done most of the work.** With their candidates, a perfect judge would reach 8.2%. The GPT goes from 11.8% to 11.2%, about one sixth of that way.
- **It is hardly a better judge here.** 1.58 against 1.59 bits per letter is a small advantage. It is a small GPT, and it learned from text with capitals and punctuation, which our candidates do not have.

It helps where grammar or meaning over several words decides: *зуугаар ажил өнгөрсөн* ("work passed") becomes *зуугаар жил өнгөрсөн* ("years passed"). It hurts with names: it changes *нифайд* to *непал*.

### Why do earlier sentences not help, although they did at Stanford?
We did not test the reasons. Likely ones are: many clips between ours are missing, so the earlier clip ended typically 53 seconds before (median), and 21% of the test clips have no earlier clip at all; the earlier text contains mistakes itself, because we use what was heard and not the correct text; and our GPT is about 50 times smaller than the best Stanford model (6.7B parameters).

### Would more text help?
Yes, mainly for the word n-gram. Ten times more text lowers its dev WER from 22.9% to 20.2%, but that of the letter n-gram only from 13.8% to 13.1%. With just 1% of the text, the letter n-gram (16.3%) already beats the word n-gram with all of it.

![Effect of the amount of text](figure_text_size.png)

## 6. Limits

- **The clips are easier than real life.** The publisher removed noisy clips and clips where another speech model disagreed too much with the transcript. Real error rates will be higher. The comparison between methods is safer than the absolute numbers.
- **We score only the middle of each clip**, because the edges are unreliable.
- **Voices may repeat.** The data has no speaker names, so the same speaker or interpreter can be in dev and test.
- **The GPT may have read some of the talks.** It learned from web text that we cannot check. Its gain is the same for church and parliament (0.6 points), so we see no sign of a large effect.
- **Dev and test are the same two kinds of speech.** We do not know how well the weights work for everyday conversation.
- **The experiments in section 5 use the test set** (except the amount of text). They explain results; no setting was chosen with them.

## 7. Conclusion and next steps

For Mongolian speech-to-text, a letter n-gram inside the beam search is the best value: it is simple, it needs no GPU, and it removes most of the mistakes. A GPT is a small extra.

1. **Let a neural model act inside the search**, for example a small letter-level network. Section 5 suggests that this is where the gain is.
2. **Record a new test set of complete sentences**, to check the numbers without cut clips.
3. **Test names separately.** In our examples, language models sometimes replace a correct name with a common word.
