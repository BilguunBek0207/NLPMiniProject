# Can a language model fix Mongolian speech-to-text errors?

## Summary

- **Yes, by a lot.** Wrong words fall from **30.9% to 11.2%** on 2,909 test clips.
- **Almost all of the gain comes from simple n-gram models inside the search** (30.8% to 11.8%). The GPT adds 0.6 points more.
- **When the language model acts matters more than which one it is.** Used only after the search, the letter n-gram, the word n-gram and the GPT all stop at about 24%.
- **Earlier sentences did not help.** This differs from the Stanford report that we followed.
- **Five more days made it better and tested it more honestly.** A small neural letter model inside the search and a list of names lower wrong words to **10.7%** on the old test clips. On complete sentences read by 5 new people, the error rate is higher: **17.7%**, against 19.4% for the old best method.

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

## 6. Five more days: complete sentences, names and a neural model in the search

Sections 4 and 5 pointed to three weaknesses: the test clips are cut, names are not measured, and a neural model only chooses at the end. We worked on each for five days. All settings were again chosen on the old dev clips. The weights were committed to Git before the first test run, and each test part was used once.

### New recordings of complete sentences
We wrote 400 new sentences (everyday, news-style, and with names of people and places) and checked that none shares six words in a row with the text of the n-grams. Five people read 40 sentences each on one laptop, half in a quiet room and half with background noise. We listened to every clip and corrected the text where the reader said something else; 7 of 200 clips could not be used. Every word of a sentence is scored. With only five readers, all are test, and the 95% ranges come from drawing readers again.

### Names
We made a list of 15,667 name forms from the web text: words that, in the middle of a sentence, are written with a capital at least 90% of the time. A word on the list gets a bonus in the search. On dev the best bonus was 6. A second idea, keeping a word that MMS was very sure of, did not help: when MMS was at least 95% sure of a word that the system changed, MMS was right only 5% of the time.

### A small neural model inside the search
We trained a letter-level LSTM (5.1M parameters) on the same 120 million letters as the n-grams, in 26 minutes on the laptop's graphics card. It predicts the correct test text at 1.58 bits per letter, against 1.65 for the letter n-gram. Inside the beam search it keeps one memory for each of the 50 beginnings, and all new ones of a 20 ms step are computed together. On dev, letter n-gram + LSTM was the best search (10.23% against 10.69% for both n-grams), at about 0.2 s per clip instead of 0.06 s.

### Results

| Method | Old test WER % (95% range) | New sentences WER % (95% range) | Names wrong % |
|---|---|---|---|
| Greedy | 30.9 (29.5 to 32.3) | 44.3 (37.2 to 57.0) | 57 |
| Beam + both n-grams | 11.8 (11.2 to 12.4) | 20.2 (13.1 to 33.9) | 34 |
| Both n-grams + GPT (old best) | 11.2 (10.6 to 11.8) | 19.4 (12.6 to 32.3) | 33 |
| Beam + letter n-gram + LSTM | 11.4 (10.8 to 12.0) | 19.9 (13.2 to 32.7) | 30 |
| Letter n-gram + LSTM + GPT | 10.9 (10.3 to 11.4) | 18.3 (11.7 to 30.6) | 33 |
| **+ name list (final)** | **10.7** (10.1 to 11.3) | **17.7** (11.4 to 29.9) | **26** |

The old test is scored as before (middle of each clip); the new sentences are scored whole. Names: 100 marked name words in the new sentences.

| Question | Old test: change (95% range) | New sentences: change (95% range) |
|---|---|---|
| Does the LSTM make the search better? | -0.45 (-0.67 to -0.24): yes | -0.29 (-1.18 to +0.36): not clear |
| Does the GPT still help after the LSTM? | -0.53 (-0.70 to -0.35): yes | -1.61 (-2.24 to -1.12): yes |
| Does the name list help? | -0.13 (-0.25 to 0.00): not clear | -0.59 (-1.02 to +0.07): not clear; for name sentences -2.75 (-4.35 to -0.86): yes |
| Is the final system better than the old best? | -0.47 (-0.68 to -0.26): yes | -1.68 (-2.69 to -0.77): yes |

### What the new results show
- **Complete sentences of new people are much harder.** The old best method gets 19.4% of the words wrong, not 11.2%. Part of this is the scoring: every word counts now, including the first and last ones. The quiet part (17.6%) is easier than the noisy part (21.2%). One reader had 46% wrong words, the others 12 to 15%; we found no reason in the sound and kept the reader.
- **The neural model inside the search helps, as section 5 expected**, but by less than the GPT step after it on the new sentences. Together they make the final system better on both test parts.
- **The name list helps names and costs little elsewhere.** Wrong names fall from 33% to 26% on the new sentences. On everyday sentences it is slightly worse (+0.4, not clear). The dev names were nearly all church names, so the list was chosen without seeing everyday names.

The final system fixed 23 new sentences and broke 8 of 193, compared with the old best:

| Correct | Old best | Final |
|---|---|---|
| анхбаяр москвагаас ирэхдээ шоколад авчирчээ | анх хоёр москвагаас ирэхдээ шаглаад авч иржээ | анхбаяр москвагаас ирэхдээ шаглаад авч иржээ |
| зүүнхараа орох замд цас их хунгарлажээ | зүүн хараа орох замд … | зүүнхараа орох замд … (right) |
| амарсанаа өчигдөр зайсан толгой руу гүйж гарсан | амар санаа өчигдөр … | амарсанаа өчигдөр … (right) |
| өнгөрсөн намар нямдорж гуай ховдоос тарвас авчирсан | … нямдорж ховдоос харуусавчирсан | … нямдорж гуа ховдоос харуус авчирсан |
| австралид байгаа соёлмаа руу шөнө залгалаа | даралт байгаа соёлмаар оршин залгалаа | асралт байгаа соёлмаа оршин залгалаа |
| төмөр дархан содномд шинэ хутга хийж өгөв | (right) | … содомд … (broken name) |
| маргааш бороо орвол бид гэртээ л байцгаая | (right) | … гэртээ л байцаа |
| нүдний шил маань хагарчихсан тул самбар харагдахгүй байна | нүдний шил нь … | нүдний шилэн … |
| хүүхдүүд гадаа тоглож байгаад хувцсаа норгочихсон | … хувцаанорохчихсон | … хувцаа нь орхичихсон |
| өвлийн амралтаар мөсөн гулгууртай газар их хүнтэй байдаг | … гулгуур байгаа тэр их хүнтэй … | … гулгуур байгаа цаг их үнэтэй … |

The first five have fewer wrong words with the final system, the last five more (random examples). The fixes are mostly names and words that are written together. The breaks include a name (*содномд*) and a common word in place of the right one (*үнэтэй*, "expensive", for *хүнтэй*, "crowded").

## 7. Limits

- **The clips are easier than real life.** The publisher removed noisy clips and clips where another speech model disagreed too much with the transcript. Real error rates will be higher. The comparison between methods is safer than the absolute numbers.
- **We score only the middle of each clip**, because the edges are unreliable.
- **Voices may repeat.** The data has no speaker names, so the same speaker or interpreter can be in dev and test.
- **The GPT may have read some of the talks.** It learned from web text that we cannot check. Its gain is the same for church and parliament (0.6 points), so we see no sign of a large effect.
- **Dev and test are the same two kinds of speech.** The weights were chosen on church and parliament speech only. The new sentences show they still help everyday speech, but they may not be the best weights for it.
- **The new test is small.** 5 readers, 193 sentences, one laptop, all read aloud rather than spoken freely, so the 95% ranges are wide (about 11% to 30% for the final system).
- **The microphone removed the pauses.** The readers used a virtual microphone (SteelSeries Sonar) that set the sound between words to exact silence: 45% of all samples are zero. The noisy part is therefore probably easier than a really noisy room.
- **The experiments in section 5 use the test set** (except the amount of text). They explain results; no setting was chosen with them.

## 8. Conclusion and next steps

For Mongolian speech-to-text, a letter n-gram inside the beam search is the best value: it is simple, it needs no GPU, and it removes most of the mistakes. A GPT is a small extra.

The five extra days confirmed this and added a little: a small neural letter model inside the search, a GPT after it and a list of names give 10.7% on the old test and 17.7% on complete sentences of new people.

1. **Record more people, on phones and in really noisy places**, and speech that is not read aloud. With 5 readers the ranges are too wide to compare small ideas.
2. **Choose the weights on everyday speech**, with a dev part of new readers.
3. **A larger neural model inside the search.** The LSTM was 4 times slower than the n-gram search but still much faster than real time, so there is room.
